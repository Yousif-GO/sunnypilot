"""On-Screen 3D Map-Turn Trajectory & Status Pill Renderer (Map-Based Turns v2).

Reads the lock-free 10 Hz RAM HUD snapshot (`/dev/shm/map_turn_hud.json`) published by
`controlsd_ext` and renders:
  1. True path-normal 3D projected intersection trajectory ribbon + bright centerline
     (stays full uniform width even around 90 deg perpendicular turns, unlike pure +/-y strips).
  2. Compact top-center status pill showing turn side, distance to entry, and OSM vs. CAL(n).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pyray as rl

from openpilot.sunnypilot.selfdrive.controls.lib.map_turn_trajectory import (
  MAP_TURN_HUD_PATH,
  write_map_turn_hud_snapshot,
)
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.shader_polygon import draw_polygon
from openpilot.system.ui.lib.text_measure import measure_text_cached

HUD_STALE_S = 0.65

# Visual color palette (RGB)
COL_APPROACH_RIBBON = (0, 205, 255)      # Electric Cyan: upcoming mapped turn preview
COL_APPROACH_CORE = (210, 250, 255)
COL_TRACK_OSM_RIBBON = (255, 185, 0)     # Amber Gold: active fresh OSM turn
COL_TRACK_OSM_CORE = (255, 245, 185)
COL_TRACK_CAL_RIBBON = (155, 85, 255)    # Violet: active route-calibrated turn
COL_TRACK_CAL_CORE = (75, 255, 165)      # Emerald core
COL_DONE_BADGE = (40, 220, 120)


def _project_ribbon_polygon(
  pts_xy: list[list[float]] | list[tuple[float, float]],
  half_width_m: float,
  z_offset: float,
  camera_offset: float,
  car_space_transform: np.ndarray,
  clip_region: rl.Rectangle,
  model_path_raw: np.ndarray,
) -> np.ndarray:
  """Project a 2D ego-frame trajectory (x_fwd, y_right) into a screen-space quad strip.

  Uses true 2D path normals (-ty, tx) so the ribbon stays full width around 90 deg turns.
  """
  if len(pts_xy) < 2 or clip_region is None:
    return np.empty((0, 2), dtype=np.float32)

  # Filter points strictly in front of camera plane (x >= 1.0 m)
  valid_pts = [(float(p[0]), float(p[1])) for p in pts_xy if float(p[0]) >= 1.0]
  if len(valid_pts) < 2:
    return np.empty((0, 2), dtype=np.float32)

  arr = np.asarray(valid_pts, dtype=np.float32)
  n = arr.shape[0]

  # Ground-plane z interpolated from modelV2.position (follows road slope cleanly)
  if model_path_raw.shape[0] >= 2:
    z_ground = np.interp(arr[:, 0], model_path_raw[:, 0], model_path_raw[:, 2]).astype(np.float32) + z_offset
  else:
    z_ground = np.full((n,), z_offset, dtype=np.float32)

  # Compute 2D path tangents and left/right normal offsets in ego (x_fwd, y_right) plane
  tangents = np.zeros((n, 2), dtype=np.float32)
  tangents[0] = arr[1] - arr[0]
  tangents[-1] = arr[-1] - arr[-2]
  if n > 2:
    tangents[1:-1] = arr[2:] - arr[:-2]
  norms = np.hypot(tangents[:, 0], tangents[:, 1])
  norms = np.where(norms < 1e-4, 1.0, norms)
  tx = tangents[:, 0] / norms
  ty = tangents[:, 1] / norms

  # In (x_fwd, y_right): rightward normal to tangent (tx, ty) is (-ty, tx)
  nx = -ty * half_width_m
  ny = tx * half_width_m

  left_3d = np.stack([arr[:, 0] - nx, arr[:, 1] - ny + camera_offset, z_ground], axis=1)
  right_3d = np.stack([arr[:, 0] + nx, arr[:, 1] + ny + camera_offset, z_ground], axis=1)

  # Reject points whose shifted edges fall behind camera plane
  keep_x = (left_3d[:, 0] >= 0.8) & (right_3d[:, 0] >= 0.8)
  if np.count_nonzero(keep_x) < 2:
    return np.empty((0, 2), dtype=np.float32)
  left_3d = left_3d[keep_x]
  right_3d = right_3d[keep_x]

  m = left_3d.shape[0]
  pts_3d = np.concatenate([left_3d, right_3d], axis=0)  # (2m, 3)
  proj = car_space_transform @ pts_3d.T                # (3, 2m)
  left_p = proj[:, :m]
  right_p = proj[:, m:]

  valid_z = (left_p[2] > 1e-3) & (right_p[2] > 1e-3)
  if np.count_nonzero(valid_z) < 2:
    return np.empty((0, 2), dtype=np.float32)

  left_scr = left_p[:2, valid_z] / left_p[2, valid_z][None, :]
  right_scr = right_p[:2, valid_z] / right_p[2, valid_z][None, :]

  x_min, x_max = clip_region.x, clip_region.x + clip_region.width
  y_min, y_max = clip_region.y, clip_region.y + clip_region.height
  in_clip = (
    (left_scr[0] >= x_min) & (left_scr[0] <= x_max) &
    (left_scr[1] >= y_min) & (left_scr[1] <= y_max) &
    (right_scr[0] >= x_min) & (right_scr[0] <= x_max) &
    (right_scr[1] >= y_min) & (right_scr[1] <= y_max)
  )
  if np.count_nonzero(in_clip) < 2:
    return np.empty((0, 2), dtype=np.float32)

  left_scr = left_scr[:, in_clip]
  right_scr = right_scr[:, in_clip]
  return np.vstack((left_scr.T, right_scr[:, ::-1].T)).astype(np.float32)


class MapTurnRenderer:
  """Projects the active map-based intersection trajectory and status pill onto the road view."""

  def __init__(self, hud_path: Path = MAP_TURN_HUD_PATH) -> None:
    self._hud_path = Path(hud_path)
    self._last_mtime = -1.0
    self._data: dict | None = None
    self._ribbon_poly = np.empty((0, 2), dtype=np.float32)
    self._core_poly = np.empty((0, 2), dtype=np.float32)
    self._font = None

  def _poll_snapshot(self) -> dict | None:
    try:
      st = self._hud_path.stat()
      if st.st_mtime != self._last_mtime:
        self._last_mtime = st.st_mtime
        self._data = json.loads(self._hud_path.read_text(encoding="utf-8"))
    except Exception:
      self._data = None
      return None

    data = self._data
    if not isinstance(data, dict):
      return None
    t_pub = float(data.get("t", 0.0))
    if not math.isfinite(t_pub) or (time.monotonic() - t_pub) > HUD_STALE_S:
      return None
    phase = str(data.get("phase", "IDLE"))
    if phase not in ("APPROACH", "TRACKING", "DONE"):
      return None
    return data

  def update(self, renderer) -> None:
    data = self._poll_snapshot()
    if data is None:
      self._ribbon_poly = np.empty((0, 2), dtype=np.float32)
      self._core_poly = np.empty((0, 2), dtype=np.float32)
      return

    pts = data.get("pts", ())
    if not pts or len(pts) < 2:
      self._ribbon_poly = np.empty((0, 2), dtype=np.float32)
      self._core_poly = np.empty((0, 2), dtype=np.float32)
      return

    self._ribbon_poly = _project_ribbon_polygon(
      pts, 0.72, renderer._path_offset_z, renderer._camera_offset,
      renderer._car_space_transform, renderer._clip_region, renderer._path.raw_points,
    )
    self._core_poly = _project_ribbon_polygon(
      pts, 0.11, renderer._path_offset_z, renderer._camera_offset,
      renderer._car_space_transform, renderer._clip_region, renderer._path.raw_points,
    )

  def draw(self, rect: rl.Rectangle) -> None:
    data = self._poll_snapshot()
    if data is None:
      return

    phase = str(data.get("phase", "IDLE"))
    side = str(data.get("side", ""))
    cal = bool(data.get("cal", False))
    cal_n = int(data.get("cal_n", 0))
    dist_m = float(data.get("dist_m", 0.0))

    if phase == "APPROACH":
      r_rgb, c_rgb = COL_APPROACH_RIBBON, COL_APPROACH_CORE
      r_alpha, c_alpha = 115, 220
    elif phase == "TRACKING":
      if cal:
        r_rgb, c_rgb = COL_TRACK_CAL_RIBBON, COL_TRACK_CAL_CORE
      else:
        r_rgb, c_rgb = COL_TRACK_OSM_RIBBON, COL_TRACK_OSM_CORE
      r_alpha, c_alpha = 150, 240
    else:
      r_rgb, c_rgb = COL_DONE_BADGE, COL_DONE_BADGE
      r_alpha, c_alpha = 0, 0

    if self._ribbon_poly.size and r_alpha > 0:
      draw_polygon(rect, self._ribbon_poly, rl.Color(*r_rgb, r_alpha))
    if self._core_poly.size and c_alpha > 0:
      draw_polygon(rect, self._core_poly, rl.Color(*c_rgb, c_alpha))

    # Draw compact top-center status pill
    if self._font is None:
      try:
        self._font = gui_app.font(FontWeight.BOLD)
      except Exception:
        return

    src = f"CAL({cal_n})" if cal else "OSM"
    if phase == "APPROACH":
      label = f"MAP {side}  {dist_m:.0f}m  {src}"
      accent = COL_APPROACH_RIBBON
    elif phase == "TRACKING":
      label = f"TURN {side}  ACTIVE  {src}"
      accent = COL_TRACK_CAL_CORE if cal else COL_TRACK_OSM_RIBBON
    else:
      label = f"TURN {side}  DONE"
      accent = COL_DONE_BADGE

    font_sz = 34
    tw = measure_text_cached(self._font, label, font_sz, 0).x
    pw = tw + 52
    ph = 58
    px = rect.x + (rect.width - pw) * 0.5
    py = rect.y + 18
    pill = rl.Rectangle(px, py, pw, ph)
    rl.draw_rectangle_rounded(pill, 0.5, 12, rl.Color(12, 16, 24, 195))
    rl.draw_rectangle_rounded_lines_ex(pill, 0.5, 12, 3.0, rl.Color(*accent, 235))
    rl.draw_text_ex(self._font, label, rl.Vector2(px + 26, py + 12), font_sz, 0, rl.Color(245, 250, 255, 255))
