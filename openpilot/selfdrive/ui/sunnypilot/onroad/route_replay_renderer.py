"""On-Screen 3D Route Replay Trajectory Ribbon & Compact Status Pill Renderer."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pyray as rl

from openpilot.selfdrive.ui.sunnypilot.onroad.map_turn_renderer import _project_ribbon_polygon
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import ROUTE_REPLAY_HUD_PATH
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.shader_polygon import draw_polygon
from openpilot.system.ui.lib.text_measure import measure_text_cached

HUD_STALE_S = 0.75

COL_REC = (240, 65, 65)
COL_SHADOW = (85, 195, 255)
COL_FOLLOW = (70, 215, 140)
COL_APPROACH = (0, 210, 255)
COL_APPROACH_CORE = (210, 250, 255)
COL_TRACK = (165, 90, 255)
COL_TRACK_CORE = (75, 255, 165)
COL_WARN = (245, 175, 50)


class RouteReplayRenderer:
  """Projects the recorded Route Replay turn ribbon and status pill onto road view."""

  def __init__(self, hud_path: Path = ROUTE_REPLAY_HUD_PATH) -> None:
    self._hud_path = Path(hud_path)
    self._last_mtime = -1.0
    self._data: dict[str, Any] | None = None
    self._ribbon_poly = np.empty((0, 2), dtype=np.float32)
    self._core_poly = np.empty((0, 2), dtype=np.float32)
    self._font = None

  def _poll_snapshot(self) -> dict[str, Any] | None:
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
    t_pub = float(data.get("t", -math.inf))
    if not math.isfinite(t_pub) or (time.monotonic() - t_pub) > HUD_STALE_S:
      return None
    if str(data.get("phase", "OFF")) == "OFF":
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

  def _pill_style(self, data: dict[str, Any]) -> tuple[str, tuple[int, int, int], bool]:
    phase = str(data.get("phase", "OFF"))
    mode = str(data.get("mode", "off"))
    side_s = str(data.get("side", "NONE"))
    s_ch = "R" if side_s == "RIGHT" else ("L" if side_s == "LEFT" else "?")
    dist_m = float(data.get("dist_m", 0.0))
    cte_m = float(data.get("cte_m", 0.0))
    bias_m = float(data.get("bias_m", 0.0))
    lon_bias_m = float(data.get("lon_bias_m", 0.0))

    if phase == "RECORDING":
      km = float(data.get("rec_dist_m", 0.0)) / 1000.0
      turns = int(data.get("rec_turns", 0))
      return f"REC  {km:.2f}km  {turns}T", COL_REC, True
    if phase == "APPROACH":
      if mode == "shadow":
        return f"SHADOW {s_ch}  {dist_m:.0f}m  b{bias_m:+.1f} s{lon_bias_m:+.1f}", COL_SHADOW, False
      prefix = "BLINK" if mode == "blinker" else "REPLAY"
      return f"{prefix} {s_ch}  {dist_m:.0f}m", COL_APPROACH, False
    if phase == "TRACKING":
      if mode == "shadow":
        return f"SHADOW {s_ch}  c{cte_m:+.1f}m", COL_SHADOW, False
      return f"TRACK {s_ch}  {cte_m:+.1f}m", COL_TRACK_CORE, False
    if phase == "FOLLOWING_ROUTE":
      tag = "SHADOW" if mode == "shadow" else "REPLAY"
      return f"{tag}  ON ROUTE", COL_FOLLOW, False
    if phase == "DONE":
      return f"REPLAY {s_ch}  DONE", COL_FOLLOW, False
    if phase == "YIELDED":
      return f"REPLAY {s_ch}  MANUAL", COL_WARN, False
    tag = "SHADOW" if mode == "shadow" else "REPLAY"
    return f"{tag}  OFF ROUTE", COL_WARN, False

  def draw(self, rect: rl.Rectangle) -> None:
    data = self._poll_snapshot()
    if data is None or rect is None:
      return

    phase = str(data.get("phase", "OFF"))
    mode = str(data.get("mode", "off"))

    if phase in ("APPROACH", "TRACKING"):
      if mode == "shadow":
        r_rgb, c_rgb, r_a, c_a = COL_SHADOW, COL_APPROACH_CORE, 95, 190
      elif phase == "TRACKING":
        r_rgb, c_rgb, r_a, c_a = COL_TRACK, COL_TRACK_CORE, 150, 240
      else:
        r_rgb, c_rgb, r_a, c_a = COL_APPROACH, COL_APPROACH_CORE, 115, 220

      if self._ribbon_poly.size:
        draw_polygon(rect, self._ribbon_poly, rl.Color(*r_rgb, r_a))
      if self._core_poly.size:
        draw_polygon(rect, self._core_poly, rl.Color(*c_rgb, c_a))

    if self._font is None:
      try:
        self._font = gui_app.font(FontWeight.BOLD)
      except Exception:
        return

    label, accent, rec_dot = self._pill_style(data)
    compact = rect.width < 800
    font_sz = 22 if compact else 32
    pad_x = 18 if compact else 26
    pad_y = 7 if compact else 11
    ph = 36 if compact else 54
    dot_space = (16 if compact else 22) if rec_dot else 0

    tw = measure_text_cached(self._font, label, font_sz, 0).x
    pw = tw + pad_x * 2 + dot_space
    px = rect.x + (rect.width - pw) * 0.5
    py = rect.y + (8 if compact else 18)

    pill = rl.Rectangle(px, py, pw, ph)
    rl.draw_rectangle_rounded(pill, 0.5, 12, rl.Color(12, 16, 24, 200))
    rl.draw_rectangle_rounded_lines_ex(pill, 0.5, 12, 2.5 if compact else 3.0, rl.Color(*accent, 235))
    tx = px + pad_x
    if rec_dot:
      rl.draw_circle(int(tx + (5 if compact else 7)), int(py + ph * 0.5), 5.0 if compact else 7.0, rl.Color(*COL_REC, 255))
      tx += dot_space
    rl.draw_text_ex(self._font, label, rl.Vector2(tx, py + pad_y), font_sz, 0, rl.Color(245, 250, 255, 255))
