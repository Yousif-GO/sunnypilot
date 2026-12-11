"""Always-On Global Street-Indexed Turn Bank, SE(2) Curve Averaging & Passive Harvester.

Implements a map-free, spatial-grid local turn submap bank inspired by UTIAS VT&R3
(anchor-referenced local SE(2) submaps + K=4 multi-experience vision bank), Mobileye REM
(always-on lightweight geometric harvesting), agricultural SE(2) multi-pass curve averaging,
and HG-DAgger / NR-RFT mid-turn driver-interruption learning.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any

from openpilot.sunnypilot.selfdrive.controls.lib.map_road_graph import (
  GRID_CELL_DEG,
  bearing_rad_enu,
  enu_to_latlon,
  latlon_to_enu,
  wrap_deg,
  wrap_rad,
)
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay_vision import (
  average_vision_fps,
  cosine_similarity_int8,
)

DEFAULT_TURN_BANK_DIR = Path("/data/media/0/route_replay/turn_bank")
MAX_VISION_EXPERIENCES = 4
MAX_CACHED_CELLS = 25


def _clamp(v: float, lo: float, hi: float) -> float:
  return max(lo, min(hi, v))


def _now_wall_ts() -> float:
  return datetime.now().timestamp()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
  os.replace(tmp, path)


def _circular_weighted_mean_deg(a_deg: float, b_deg: float, weight_b: float) -> float:
  """Exact SO(2) geodesic weighted mean between two compass bearings in degrees."""
  ar = math.radians(a_deg)
  br = math.radians(b_deg)
  diff = wrap_rad(br - ar)
  return math.degrees((ar + weight_b * diff) % (2.0 * math.pi)) % 360.0


def cell_coords_for_latlon(lat: float, lon: float) -> tuple[int, int]:
  return (int(math.floor(lat / GRID_CELL_DEG)), int(math.floor(lon / GRID_CELL_DEG)))


def cell_key_for_latlon(lat: float, lon: float) -> str:
  cx, cy = cell_coords_for_latlon(lat, lon)
  return f"cell_{cx}_{cy}"


def hour_bucket_from_ts(ts: float | None = None) -> str:
  dt = datetime.fromtimestamp(ts) if ts is not None else datetime.now()
  hr = dt.hour
  if 7 <= hr <= 16:
    return "day"
  if hr in (5, 6, 17, 18, 19):
    return "dusk"
  return "night"


def _smooth_enu(pts: list[tuple[float, float]], passes: int = 2) -> list[tuple[float, float]]:
  if len(pts) < 5:
    return list(pts)
  cur = list(pts)
  for _ in range(passes):
    nxt = [cur[0]]
    for i in range(1, len(cur) - 1):
      nxt.append((
        0.25 * cur[i - 1][0] + 0.50 * cur[i][0] + 0.25 * cur[i + 1][0],
        0.25 * cur[i - 1][1] + 0.50 * cur[i][1] + 0.25 * cur[i + 1][1],
      ))
    nxt.append(cur[-1])
    cur = nxt
  return cur


def _resample_enu(pts_xy: list[tuple[float, float]], aux_vals: list[float],
                  step_m: float = 0.25) -> tuple[list[tuple[float, float]], list[float], list[float]]:
  clean_xy: list[tuple[float, float]] = [pts_xy[0]]
  clean_aux: list[float] = [aux_vals[0]]
  for xy, a in zip(pts_xy[1:], aux_vals[1:], strict=True):
    if math.hypot(xy[0] - clean_xy[-1][0], xy[1] - clean_xy[-1][1]) >= 0.05:
      clean_xy.append(xy)
      clean_aux.append(a)
  if len(clean_xy) < 2:
    return list(clean_xy), list(clean_aux), [0.0]

  s_raw = [0.0]
  for i in range(1, len(clean_xy)):
    s_raw.append(s_raw[-1] + math.hypot(clean_xy[i][0] - clean_xy[i - 1][0], clean_xy[i][1] - clean_xy[i - 1][1]))
  total = s_raw[-1]
  if total < max(step_m, 0.2):
    return list(clean_xy), list(clean_aux), s_raw

  n_out = max(4, int(round(total / step_m)) + 1)
  out_xy: list[tuple[float, float]] = []
  out_aux: list[float] = []
  out_s: list[float] = []
  j = 0
  for k in range(n_out):
    ts = min(total, k * (total / (n_out - 1)))
    while j + 1 < len(s_raw) - 1 and s_raw[j + 1] < ts:
      j += 1
    ds = s_raw[j + 1] - s_raw[j]
    f = 0.0 if ds < 1e-6 else _clamp((ts - s_raw[j]) / ds, 0.0, 1.0)
    out_xy.append((
      clean_xy[j][0] + f * (clean_xy[j + 1][0] - clean_xy[j][0]),
      clean_xy[j][1] + f * (clean_xy[j + 1][1] - clean_xy[j][1]),
    ))
    out_aux.append(clean_aux[j] + f * (clean_aux[j + 1] - clean_aux[j]))
    out_s.append(ts)
  return out_xy, out_aux, out_s


def _headings_and_kappa(pts_xy: list[tuple[float, float]], pts_s: list[float],
                        span: int = 4) -> tuple[list[float], list[float]]:
  n = len(pts_xy)
  thetas: list[float] = []
  for i in range(n):
    i0 = max(0, i - 1)
    i1 = min(n - 1, i + 1)
    thetas.append(bearing_rad_enu(pts_xy[i1][0] - pts_xy[i0][0], pts_xy[i1][1] - pts_xy[i0][1]))

  k_raw: list[float] = []
  for i in range(n):
    i0 = max(0, i - span)
    i1 = min(n - 1, i + span)
    ds = pts_s[i1] - pts_s[i0]
    k_raw.append(0.0 if ds < 1e-3 else wrap_rad(thetas[i1] - thetas[i0]) / ds)

  kappas = list(k_raw)
  for _ in range(2):
    nxt = [kappas[0]]
    for i in range(1, n - 1):
      nxt.append(0.25 * kappas[i - 1] + 0.50 * kappas[i] + 0.25 * kappas[i + 1])
    nxt.append(kappas[-1])
    kappas = nxt
  return thetas, kappas


def _exit_chord_indices_local(pts_s: Sequence[float], ex_i: int) -> tuple[int, int]:
  n = len(pts_s)
  tail_len = pts_s[-1] - pts_s[ex_i]
  lo_off, hi_off = (5.0, min(13.0, tail_len)) if tail_len >= 8.0 else (1.0, 6.0)
  o_a = min(range(ex_i, n), key=lambda k: abs(pts_s[k] - (pts_s[ex_i] + lo_off)))
  o_b = min(range(o_a, n), key=lambda k: abs(pts_s[k] - (pts_s[ex_i] + hi_off)))
  return o_a, o_b


def _close_se2_curve(
  pts_xy: list[tuple[float, float]],
  gps_anchor_xy: tuple[float, float],
  gps_in_hdg_rad: float,
  gps_exit_xy: tuple[float, float],
  entry_idx: int,
  exit_idx: int,
  gps_out_hdg_rad: float | None = None,
) -> list[tuple[float, float]]:
  """Exact 3-step SE(2) closure matching Part 0 / Part 0.5."""
  n = len(pts_xy)
  if n < 2:
    return list(pts_xy)

  e_i = max(0, min(n - 1, entry_idx))
  x_i = max(e_i, min(n - 1, exit_idx))

  seg_s = [0.0]
  for k in range(1, n):
    seg_s.append(seg_s[-1] + math.hypot(pts_xy[k][0] - pts_xy[k - 1][0], pts_xy[k][1] - pts_xy[k - 1][1]))

  # Step A: Incoming tangent alignment onto anchor
  oe0, on0 = pts_xy[e_i]
  i_b = min(range(e_i + 1), key=lambda k: abs(seg_s[k] - (seg_s[e_i] - 1.0)))
  i_a = min(range(i_b + 1), key=lambda k: abs(seg_s[k] - (seg_s[e_i] - 5.0)))
  if math.hypot(pts_xy[i_b][0] - pts_xy[i_a][0], pts_xy[i_b][1] - pts_xy[i_a][1]) < 1.0:
    i_b = e_i
    i_a = max(0, e_i - 4)

  in_de = pts_xy[i_b][0] - pts_xy[i_a][0]
  in_dn = pts_xy[i_b][1] - pts_xy[i_a][1]
  if math.hypot(in_de, in_dn) >= 0.5:
    rot_in = wrap_rad(gps_in_hdg_rad - bearing_rad_enu(in_de, in_dn))
  elif e_i + 1 < n and math.hypot(pts_xy[e_i + 1][0] - oe0, pts_xy[e_i + 1][1] - on0) >= 0.2:
    rot_in = wrap_rad(gps_in_hdg_rad - bearing_rad_enu(pts_xy[e_i + 1][0] - oe0, pts_xy[e_i + 1][1] - on0))
  else:
    rot_in = 0.0

  cr, sr = math.cos(rot_in), math.sin(rot_in)
  rot_pts: list[tuple[float, float]] = []
  for oe, on in pts_xy:
    de = oe - oe0
    dn = on - on0
    rot_pts.append((gps_anchor_xy[0] + (de * cr + dn * sr), gps_anchor_xy[1] + (-de * sr + dn * cr)))

  # Step B: Curvature-weighted angular sweep closure onto outgoing heading
  if gps_out_hdg_rad is not None and math.isfinite(gps_out_hdg_rad) and x_i > e_i + 2:
    o_a, o_b = _exit_chord_indices_local(seg_s, x_i)
    if math.hypot(rot_pts[o_b][0] - rot_pts[o_a][0], rot_pts[o_b][1] - rot_pts[o_a][1]) < 1.0:
      o_a = x_i
      o_b = min(n - 1, x_i + 4)
    ode = rot_pts[o_b][0] - rot_pts[o_a][0]
    odn = rot_pts[o_b][1] - rot_pts[o_a][1]
    if math.hypot(ode, odn) >= 0.8:
      sweep_err = wrap_rad(gps_out_hdg_rad - bearing_rad_enu(ode, odn))
      if abs(sweep_err) <= math.radians(18.0):
        th_k: list[float] = []
        ds_k: list[float] = []
        last_th = gps_in_hdg_rad
        for k in range(n - 1):
          dx = rot_pts[k + 1][0] - rot_pts[k][0]
          dy = rot_pts[k + 1][1] - rot_pts[k][1]
          ds = math.hypot(dx, dy)
          ds_k.append(ds)
          if ds >= 1e-6:
            last_th = bearing_rad_enu(dx, dy)
          th_k.append(last_th)

        weights = [abs(wrap_rad(th_k[k] - th_k[k - 1])) + 1e-4 if k > 0 else 1e-4 for k in range(e_i, x_i)]
        w_sum = sum(weights)
        if w_sum > 0.0:
          acc = 0.0
          cur = rot_pts[e_i]
          for k in range(e_i, n - 1):
            if k < x_i:
              d_add = sweep_err * (weights[k - e_i] / w_sum)
              acc_mid = acc + 0.5 * d_add
              acc += d_add
            else:
              acc_mid = sweep_err
            th_new = th_k[k] + acc_mid
            cur = (cur[0] + ds_k[k] * math.sin(th_new), cur[1] + ds_k[k] * math.cos(th_new))
            rot_pts[k + 1] = cur

  # Step C: C2 quintic endpoint translation onto exit XY
  s_b = [0.0]
  for k in range(1, n):
    s_b.append(s_b[-1] + math.hypot(rot_pts[k][0] - rot_pts[k - 1][0], rot_pts[k][1] - rot_pts[k - 1][1]))
  turn_span = s_b[x_i] - s_b[e_i]
  err_e = gps_exit_xy[0] - rot_pts[x_i][0]
  err_n = gps_exit_xy[1] - rot_pts[x_i][1]
  if x_i > e_i and turn_span > 1.0 and math.hypot(err_e, err_n) <= 4.5:
    for k in range(e_i + 1, n):
      if k >= x_i:
        w = 1.0
      else:
        u = (s_b[k] - s_b[e_i]) / turn_span
        w = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
      rot_pts[k] = (rot_pts[k][0] + w * err_e, rot_pts[k][1] + w * err_n)

  return rot_pts


@dataclass(frozen=True)
class VisionExperience:
  """One appearance experience (VT&R3-style) along a turn approach."""
  ts: float
  hour_bucket: str
  vis_s: tuple[float, ...]
  vis_fps: tuple[tuple[int, ...], ...]

  def to_dict(self) -> dict[str, Any]:
    return {
      "ts": round(float(self.ts), 1),
      "hour_bucket": str(self.hour_bucket),
      "vis_s": [round(float(x), 2) for x in self.vis_s],
      "vis_fps": [list(fp) for fp in self.vis_fps],
    }

  @classmethod
  def from_dict(cls, d: dict[str, Any]) -> VisionExperience | None:
    try:
      raw_s = d.get("vis_s", ()) or ()
      raw_f = d.get("vis_fps", ()) or ()
      n = min(len(raw_s), len(raw_f))
      if n == 0:
        return None
      return cls(
        ts=float(d.get("ts", 0.0)),
        hour_bucket=str(d.get("hour_bucket", "day")),
        vis_s=tuple(float(raw_s[i]) for i in range(n)),
        vis_fps=tuple(tuple(int(v) for v in raw_f[i]) for i in range(n)),
      )
    except Exception:
      return None


def _experience_cross_similarity(exp_a: VisionExperience, exp_b: VisionExperience) -> float:
  sims: list[float] = []
  for sb, fpb in zip(exp_b.vis_s, exp_b.vis_fps, strict=True):
    best_k = -1
    best_d = 0.65
    for k, sa in enumerate(exp_a.vis_s):
      d = abs(sa - sb)
      if d < best_d:
        best_d = d
        best_k = k
    if best_k >= 0:
      sims.append(cosine_similarity_int8(exp_a.vis_fps[best_k], fpb))
  if not sims:
    return 0.0
  sims.sort()
  return sims[len(sims) // 2]


def _blend_vision_experiences(
  existing_exps: tuple[VisionExperience, ...],
  incoming_exps: tuple[VisionExperience, ...],
  weight_b: float,
  max_k: int = MAX_VISION_EXPERIENCES,
) -> tuple[VisionExperience, ...]:
  exps = list(existing_exps)
  for inc in incoming_exps:
    if not inc.vis_s or not inc.vis_fps:
      continue
    matched_idx = -1
    best_sim = -1.0
    for idx, ex in enumerate(exps):
      if ex.hour_bucket == inc.hour_bucket:
        sim = _experience_cross_similarity(ex, inc)
        if sim >= 0.78 and sim > best_sim:
          best_sim = sim
          matched_idx = idx
    if matched_idx >= 0:
      ex = exps[matched_idx]
      new_fps = list(ex.vis_fps)
      for bi, ts_val in enumerate(ex.vis_s):
        best_fp = None
        best_d = 0.75
        for is_val, ifp in zip(inc.vis_s, inc.vis_fps, strict=True):
          if abs(is_val - ts_val) < best_d:
            best_d = abs(is_val - ts_val)
            best_fp = ifp
        if best_fp is not None:
          new_fps[bi] = average_vision_fps(new_fps[bi], best_fp, weight_b)
      exps[matched_idx] = VisionExperience(
        ts=max(ex.ts, inc.ts),
        hour_bucket=ex.hour_bucket,
        vis_s=ex.vis_s,
        vis_fps=tuple(tuple(int(v) for v in fp) for fp in new_fps),
      )
    else:
      exps.append(inc)
      while len(exps) > max_k:
        # Prefer evicting oldest experience from a bucket that appears more than once
        bucket_counts: dict[str, int] = {}
        for e in exps:
          bucket_counts[e.hour_bucket] = bucket_counts.get(e.hour_bucket, 0) + 1
        dup_indices = [i for i, e in enumerate(exps) if bucket_counts[e.hour_bucket] > 1]
        cand_indices = dup_indices if dup_indices else list(range(len(exps)))
        evict_i = min(cand_indices, key=lambda i: exps[i].ts)
        exps.pop(evict_i)
  return tuple(exps)


@dataclass(frozen=True)
class BankTurn:
  """Standalone anchor-referenced SE(2) turn submap stored in TurnBankStore."""
  turn_uid: str
  cell_key: str
  side: int                                   # +1 RIGHT, -1 LEFT
  desire: str                                 # "turnRight" | "turnLeft"
  anchor_lat: float
  anchor_lon: float
  in_heading_deg: float
  out_heading_deg: float
  delta_heading_deg: float
  s_entry_local: float
  s_exit_local: float
  pts_e: tuple[float, ...]
  pts_n: tuple[float, ...]
  pts_s: tuple[float, ...]
  pts_theta_rad: tuple[float, ...]
  pts_kappa: tuple[float, ...]
  pts_v_ms: tuple[float, ...]
  approach_lane_y0_m: float | None = None
  approach_edge_side_y5_m: float | None = None
  approach_edge_s: tuple[float, ...] = ()
  approach_edge_delta: tuple[float, ...] = ()
  vis_experiences: tuple[VisionExperience, ...] = ()
  clean_passes: int = 1
  manual_passes: int = 1
  override_updates: int = 0
  consecutive_overrides: int = 0
  trust_state: str = "ready"                  # "ready" | "shadow_only"
  created_ts: float = 0.0
  last_updated_ts: float = 0.0
  last_driven_ts: float = 0.0
  prev_backup: dict[str, Any] | None = None
  version: int = 1

  # Compatibility shims with RecordedTurn so RouteReplayController tracking is 100% shared
  @property
  def turn_id(self) -> int:
    return abs(hash(self.turn_uid)) % 100_000

  @property
  def cal_passes(self) -> int:
    return self.clean_passes

  @property
  def approach_vis_s(self) -> tuple[float, ...]:
    return self.vis_experiences[-1].vis_s if self.vis_experiences else ()

  @property
  def approach_vis_fps(self) -> tuple[tuple[int, ...], ...]:
    return self.vis_experiences[-1].vis_fps if self.vis_experiences else ()

  def closest_index(self, e: float, n: float, start_idx: int = 0, window: int = 90) -> int:
    num = len(self.pts_e)
    lo = max(0, start_idx - 10)
    hi = min(num - 1, start_idx + window)
    best_i = lo
    best_d2 = math.inf
    for i in range(lo, hi + 1):
      de = e - self.pts_e[i]
      dn = n - self.pts_n[i]
      d2 = de * de + dn * dn
      if d2 < best_d2:
        best_d2 = d2
        best_i = i
    return best_i

  def point_at_s(self, s: float) -> tuple[float, float, float, float, float]:
    n = len(self.pts_s)
    if s <= self.pts_s[0]:
      return self.pts_e[0], self.pts_n[0], self.pts_theta_rad[0], self.pts_kappa[0], self.pts_v_ms[0]
    if s >= self.pts_s[-1]:
      ext = s - self.pts_s[-1]
      th = self.pts_theta_rad[-1]
      return (
        self.pts_e[-1] + ext * math.sin(th),
        self.pts_n[-1] + ext * math.cos(th),
        th,
        0.0,
        self.pts_v_ms[-1],
      )
    lo, hi = 0, n - 1
    while lo + 1 < hi:
      mid = (lo + hi) // 2
      if self.pts_s[mid] <= s:
        lo = mid
      else:
        hi = mid
    ds = self.pts_s[hi] - self.pts_s[lo]
    f = 0.0 if ds < 1e-6 else _clamp((s - self.pts_s[lo]) / ds, 0.0, 1.0)
    th = (self.pts_theta_rad[lo] + f * wrap_rad(self.pts_theta_rad[hi] - self.pts_theta_rad[lo])) % (2.0 * math.pi)
    return (
      self.pts_e[lo] + f * (self.pts_e[hi] - self.pts_e[lo]),
      self.pts_n[lo] + f * (self.pts_n[hi] - self.pts_n[lo]),
      th,
      self.pts_kappa[lo] + f * (self.pts_kappa[hi] - self.pts_kappa[lo]),
      self.pts_v_ms[lo] + f * (self.pts_v_ms[hi] - self.pts_v_ms[lo]),
    )

  def to_ego_points(self, ego_e: float, ego_n: float, ego_hdg_rad: float,
                    start_idx: int = 0, step_pts: int = 2, max_ahead_m: float = 34.0,
                    camera_fwd_offset_m: float = 1.85,
                    shift_e: float = 0.0, shift_n: float = 0.0) -> list[tuple[float, float]]:
    if not self.pts_e:
      return []
    sh, ch = math.sin(ego_hdg_rad), math.cos(ego_hdg_rad)
    cam_e = ego_e + camera_fwd_offset_m * sh
    cam_n = ego_n + camera_fwd_offset_m * ch
    idx = max(0, min(start_idx, len(self.pts_e) - 1))
    s0 = self.pts_s[idx]
    out: list[tuple[float, float]] = []
    n = len(self.pts_e)
    while idx < n:
      if self.pts_s[idx] - s0 > max_ahead_m:
        break
      de = (self.pts_e[idx] + shift_e) - cam_e
      dn = (self.pts_n[idx] + shift_n) - cam_n
      x_fwd = de * sh + dn * ch
      y_right = de * ch - dn * sh
      if x_fwd >= 0.5:
        out.append((round(x_fwd, 2), round(y_right, 2)))
      idx += step_pts
    return out

  def geometry_snapshot(self) -> dict[str, Any]:
    return {
      "anchor_lat": round(self.anchor_lat, 7),
      "anchor_lon": round(self.anchor_lon, 7),
      "in_heading_deg": round(self.in_heading_deg, 2),
      "out_heading_deg": round(self.out_heading_deg, 2),
      "delta_heading_deg": round(self.delta_heading_deg, 2),
      "s_entry_local": round(self.s_entry_local, 2),
      "s_exit_local": round(self.s_exit_local, 2),
      "pts_e": [round(x, 3) for x in self.pts_e],
      "pts_n": [round(x, 3) for x in self.pts_n],
      "pts_s": [round(x, 3) for x in self.pts_s],
      "pts_theta_rad": [round(x, 4) for x in self.pts_theta_rad],
      "pts_kappa": [round(x, 4) for x in self.pts_kappa],
      "pts_v_ms": [round(x, 2) for x in self.pts_v_ms],
      "approach_lane_y0_m": round(self.approach_lane_y0_m, 3) if self.approach_lane_y0_m is not None else None,
      "approach_edge_side_y5_m": round(self.approach_edge_side_y5_m, 3) if self.approach_edge_side_y5_m is not None else None,
      "clean_passes": int(self.clean_passes),
      "trust_state": str(self.trust_state),
    }

  def restore_from_backup(self) -> BankTurn | None:
    snap = self.prev_backup
    if not isinstance(snap, dict):
      return None
    try:
      n = len(snap["pts_e"])
      if n < 8:
        return None
      new_lat = float(snap["anchor_lat"])
      new_lon = float(snap["anchor_lon"])
      return replace(
        self,
        cell_key=cell_key_for_latlon(new_lat, new_lon),
        anchor_lat=new_lat,
        anchor_lon=new_lon,
        in_heading_deg=float(snap["in_heading_deg"]),
        out_heading_deg=float(snap["out_heading_deg"]),
        delta_heading_deg=float(snap["delta_heading_deg"]),
        s_entry_local=float(snap["s_entry_local"]),
        s_exit_local=float(snap["s_exit_local"]),
        pts_e=tuple(float(x) for x in snap["pts_e"]),
        pts_n=tuple(float(x) for x in snap["pts_n"]),
        pts_s=tuple(float(x) for x in snap["pts_s"]),
        pts_theta_rad=tuple(float(x) for x in snap["pts_theta_rad"]),
        pts_kappa=tuple(float(x) for x in snap["pts_kappa"]),
        pts_v_ms=tuple(float(x) for x in snap["pts_v_ms"]),
        approach_lane_y0_m=float(snap["approach_lane_y0_m"]) if snap.get("approach_lane_y0_m") is not None else None,
        approach_edge_side_y5_m=float(snap["approach_edge_side_y5_m"]) if snap.get("approach_edge_side_y5_m") is not None else None,
        clean_passes=max(1, int(snap.get("clean_passes", self.clean_passes))),
        trust_state=str(snap.get("trust_state", "ready")),
        last_updated_ts=_now_wall_ts(),
        prev_backup=None,
      )
    except Exception:
      return None

  def to_dict(self) -> dict[str, Any]:
    return {
      "version": int(self.version),
      "turn_uid": str(self.turn_uid),
      "cell_key": str(self.cell_key),
      "side": int(self.side),
      "desire": str(self.desire),
      "anchor_lat": round(self.anchor_lat, 7),
      "anchor_lon": round(self.anchor_lon, 7),
      "in_heading_deg": round(self.in_heading_deg, 2),
      "out_heading_deg": round(self.out_heading_deg, 2),
      "delta_heading_deg": round(self.delta_heading_deg, 2),
      "s_entry_local": round(self.s_entry_local, 2),
      "s_exit_local": round(self.s_exit_local, 2),
      "pts_e": [round(x, 3) for x in self.pts_e],
      "pts_n": [round(x, 3) for x in self.pts_n],
      "pts_s": [round(x, 3) for x in self.pts_s],
      "pts_theta_rad": [round(x, 4) for x in self.pts_theta_rad],
      "pts_kappa": [round(x, 4) for x in self.pts_kappa],
      "pts_v_ms": [round(x, 2) for x in self.pts_v_ms],
      "approach_lane_y0_m": round(self.approach_lane_y0_m, 3) if self.approach_lane_y0_m is not None else None,
      "approach_edge_side_y5_m": round(self.approach_edge_side_y5_m, 3) if self.approach_edge_side_y5_m is not None else None,
      "approach_edge_s": [round(x, 2) for x in self.approach_edge_s],
      "approach_edge_delta": [round(x, 3) for x in self.approach_edge_delta],
      "vis_experiences": [e.to_dict() for e in self.vis_experiences],
      "clean_passes": int(self.clean_passes),
      "manual_passes": int(self.manual_passes),
      "override_updates": int(self.override_updates),
      "consecutive_overrides": int(self.consecutive_overrides),
      "trust_state": str(self.trust_state),
      "created_ts": round(float(self.created_ts), 1),
      "last_updated_ts": round(float(self.last_updated_ts), 1),
      "last_driven_ts": round(float(self.last_driven_ts), 1),
      "prev_backup": self.prev_backup,
    }

  @classmethod
  def from_dict(cls, d: dict[str, Any]) -> BankTurn | None:
    try:
      pts_e = tuple(float(x) for x in d["pts_e"])
      pts_n = tuple(float(x) for x in d["pts_n"])
      pts_s = tuple(float(x) for x in d["pts_s"])
      pts_th = tuple(float(x) for x in d["pts_theta_rad"])
      pts_k = tuple(float(x) for x in d["pts_kappa"])
      pts_v = tuple(float(x) for x in d["pts_v_ms"])
      n = len(pts_e)
      if n < 8 or not (len(pts_n) == len(pts_s) == len(pts_th) == len(pts_k) == len(pts_v) == n):
        return None
      if not all(math.isfinite(x) for seq in (pts_e, pts_n, pts_s, pts_th, pts_k, pts_v) for x in seq):
        return None
      side = int(d["side"])
      if side not in (-1, 1):
        return None
      exps: list[VisionExperience] = []
      for ed in d.get("vis_experiences", ()) or ():
        e = VisionExperience.from_dict(ed)
        if e is not None:
          exps.append(e)
      raw_es = d.get("approach_edge_s", ()) or ()
      raw_ed = d.get("approach_edge_delta", ()) or ()
      ne = min(len(raw_es), len(raw_ed))
      lat = float(d["anchor_lat"])
      lon = float(d["anchor_lon"])
      if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
      return cls(
        version=int(d.get("version", 1)),
        turn_uid=str(d["turn_uid"]),
        cell_key=str(d.get("cell_key") or cell_key_for_latlon(lat, lon)),
        side=side,
        desire=str(d["desire"]),
        anchor_lat=lat,
        anchor_lon=lon,
        in_heading_deg=float(d["in_heading_deg"]),
        out_heading_deg=float(d["out_heading_deg"]),
        delta_heading_deg=float(d["delta_heading_deg"]),
        s_entry_local=float(d["s_entry_local"]),
        s_exit_local=float(d["s_exit_local"]),
        pts_e=pts_e,
        pts_n=pts_n,
        pts_s=pts_s,
        pts_theta_rad=pts_th,
        pts_kappa=pts_k,
        pts_v_ms=pts_v,
        approach_lane_y0_m=float(d["approach_lane_y0_m"]) if d.get("approach_lane_y0_m") is not None else None,
        approach_edge_side_y5_m=float(d["approach_edge_side_y5_m"]) if d.get("approach_edge_side_y5_m") is not None else None,
        approach_edge_s=tuple(float(raw_es[i]) for i in range(ne)),
        approach_edge_delta=tuple(float(raw_ed[i]) for i in range(ne)),
        vis_experiences=tuple(exps),
        clean_passes=max(1, int(d.get("clean_passes", 1))),
        manual_passes=max(0, int(d.get("manual_passes", 1))),
        override_updates=max(0, int(d.get("override_updates", 0))),
        consecutive_overrides=max(0, int(d.get("consecutive_overrides", 0))),
        trust_state=str(d.get("trust_state", "ready")),
        created_ts=float(d.get("created_ts", 0.0)),
        last_updated_ts=float(d.get("last_updated_ts", 0.0)),
        last_driven_ts=float(d.get("last_driven_ts", 0.0)),
        prev_backup=d.get("prev_backup") if isinstance(d.get("prev_backup"), dict) else None,
      )
    except Exception:
      return None

  @classmethod
  def from_recorded_turn(cls, turn: Any, *, hour_bucket: str | None = None,
                         ts: float | None = None, turn_uid: str = "") -> BankTurn:
    now = _now_wall_ts() if ts is None else float(ts)
    hb = hour_bucket_from_ts(now) if hour_bucket is None else str(hour_bucket)
    ck = cell_key_for_latlon(turn.anchor_lat, turn.anchor_lon)
    exps: tuple[VisionExperience, ...] = ()
    if getattr(turn, "approach_vis_s", ()) and getattr(turn, "approach_vis_fps", ()):
      exps = (VisionExperience(
        ts=now,
        hour_bucket=hb,
        vis_s=tuple(float(x) for x in turn.approach_vis_s),
        vis_fps=tuple(tuple(int(v) for v in fp) for fp in turn.approach_vis_fps),
      ),)
    passes = max(1, int(getattr(turn, "cal_passes", 1)))
    side_tag = "r" if int(turn.side) == 1 else "l"
    hdg_b = (int(round((float(turn.in_heading_deg) % 360.0) / 15.0)) * 15) % 360
    uid = turn_uid or f"tb_{ck}_{side_tag}_{hdg_b:03d}_{int(now * 1000) % 1_000_000:06d}"
    return cls(
      turn_uid=uid,
      cell_key=ck,
      side=int(turn.side),
      desire=str(turn.desire),
      anchor_lat=float(turn.anchor_lat),
      anchor_lon=float(turn.anchor_lon),
      in_heading_deg=float(turn.in_heading_deg),
      out_heading_deg=float(turn.out_heading_deg),
      delta_heading_deg=float(turn.delta_heading_deg),
      s_entry_local=float(turn.s_entry_local),
      s_exit_local=float(turn.s_exit_local),
      pts_e=tuple(float(x) for x in turn.pts_e),
      pts_n=tuple(float(x) for x in turn.pts_n),
      pts_s=tuple(float(x) for x in turn.pts_s),
      pts_theta_rad=tuple(float(x) for x in turn.pts_theta_rad),
      pts_kappa=tuple(float(x) for x in turn.pts_kappa),
      pts_v_ms=tuple(float(x) for x in turn.pts_v_ms),
      approach_lane_y0_m=turn.approach_lane_y0_m,
      approach_edge_side_y5_m=turn.approach_edge_side_y5_m,
      approach_edge_s=tuple(float(x) for x in getattr(turn, "approach_edge_s", ())),
      approach_edge_delta=tuple(float(x) for x in getattr(turn, "approach_edge_delta", ())),
      vis_experiences=exps,
      clean_passes=passes,
      manual_passes=passes,
      override_updates=0,
      consecutive_overrides=0,
      trust_state="ready",
      created_ts=now,
      last_updated_ts=now,
      last_driven_ts=now,
      prev_backup=None,
    )

  def to_meta(self) -> BankTurnMeta:
    return BankTurnMeta(
      turn_uid=self.turn_uid,
      cell_key=self.cell_key,
      side=self.side,
      anchor_lat=self.anchor_lat,
      anchor_lon=self.anchor_lon,
      in_heading_deg=self.in_heading_deg,
      out_heading_deg=self.out_heading_deg,
      clean_passes=self.clean_passes,
      override_updates=self.override_updates,
      trust_state=self.trust_state,
      has_backup=self.prev_backup is not None,
      last_updated_ts=self.last_updated_ts,
    )


@dataclass(frozen=True)
class BankTurnMeta:
  turn_uid: str
  cell_key: str
  side: int
  anchor_lat: float
  anchor_lon: float
  in_heading_deg: float
  out_heading_deg: float
  clean_passes: int
  override_updates: int
  trust_state: str
  has_backup: bool
  last_updated_ts: float

  def to_dict(self) -> dict[str, Any]:
    return {
      "turn_uid": self.turn_uid,
      "cell_key": self.cell_key,
      "side": int(self.side),
      "anchor_lat": round(self.anchor_lat, 7),
      "anchor_lon": round(self.anchor_lon, 7),
      "in_heading_deg": round(self.in_heading_deg, 2),
      "out_heading_deg": round(self.out_heading_deg, 2),
      "clean_passes": int(self.clean_passes),
      "override_updates": int(self.override_updates),
      "trust_state": str(self.trust_state),
      "has_backup": bool(self.has_backup),
      "last_updated_ts": round(float(self.last_updated_ts), 1),
    }

  @classmethod
  def from_dict(cls, d: dict[str, Any]) -> BankTurnMeta | None:
    try:
      return cls(
        turn_uid=str(d["turn_uid"]),
        cell_key=str(d["cell_key"]),
        side=int(d["side"]),
        anchor_lat=float(d["anchor_lat"]),
        anchor_lon=float(d["anchor_lon"]),
        in_heading_deg=float(d["in_heading_deg"]),
        out_heading_deg=float(d["out_heading_deg"]),
        clean_passes=max(1, int(d.get("clean_passes", 1))),
        override_updates=max(0, int(d.get("override_updates", 0))),
        trust_state=str(d.get("trust_state", "ready")),
        has_backup=bool(d.get("has_backup", False)),
        last_updated_ts=float(d.get("last_updated_ts", 0.0)),
      )
    except Exception:
      return None


def merge_bank_turns(
  existing: BankTurn,
  incoming: BankTurn,
  *,
  weight: float,
  is_override: bool = False,
  is_shadow_recovery: bool = False,
  median_hacc_m: float = 1.0,
) -> BankTurn | None:
  """Manifold-safe SE(2) curve averaging + K=4 vision experience fusion."""
  if existing.side != incoming.side:
    return None
  if not math.isfinite(median_hacc_m) or median_hacc_m > 3.5:
    return None
  if abs(wrap_deg(existing.in_heading_deg - incoming.in_heading_deg)) > 25.0:
    return None
  if abs(wrap_deg(existing.out_heading_deg - incoming.out_heading_deg)) > 25.0:
    return None

  w = _clamp(float(weight), 0.05, 0.95)
  de_inc, dn_inc = latlon_to_enu(incoming.anchor_lat, incoming.anchor_lon, existing.anchor_lat, existing.anchor_lon)
  new_lat, new_lon = enu_to_latlon(w * de_inc, w * dn_inc, existing.anchor_lat, existing.anchor_lon)
  new_in_deg = _circular_weighted_mean_deg(existing.in_heading_deg, incoming.in_heading_deg, w)
  new_out_deg = _circular_weighted_mean_deg(existing.out_heading_deg, incoming.out_heading_deg, w)
  new_delta = (1.0 - w) * existing.delta_heading_deg + w * incoming.delta_heading_deg

  ex_off_e, ex_off_n = latlon_to_enu(existing.anchor_lat, existing.anchor_lon, new_lat, new_lon)
  in_off_e, in_off_n = latlon_to_enu(incoming.anchor_lat, incoming.anchor_lon, new_lat, new_lon)

  arc_ex = max(3.0, existing.s_exit_local - existing.s_entry_local)
  arc_in = max(3.0, incoming.s_exit_local - incoming.s_entry_local)
  avg_arc = (1.0 - w) * arc_ex + w * arc_in
  n_arc = max(24, int(round(avg_arc / 0.25)))

  # Lateral cross-track outlier check against existing curve for normal non-override merges
  if not is_override and not is_shadow_recovery:
    max_lat_diff = 0.0
    for k in range(n_arc + 1):
      u = k / float(n_arc)
      e1, n1, _, _, _ = incoming.point_at_s(incoming.s_entry_local + u * arc_in)
      e1_ex = e1 + in_off_e - ex_off_e
      n1_ex = n1 + in_off_n - ex_off_n
      ci = existing.closest_index(e1_ex, n1_ex, start_idx=0, window=len(existing.pts_e))
      th0 = existing.pts_theta_rad[ci]
      lat_d = abs((e1_ex - existing.pts_e[ci]) * math.cos(th0) - (n1_ex - existing.pts_n[ci]) * math.sin(th0))
      if lat_d > max_lat_diff:
        max_lat_diff = lat_d
    if max_lat_diff > 3.5:
      return None

  # Sample aligned 3-segment parameterization: approach (24m), arc (n_arc), exit tail (16m)
  pts_blend: list[tuple[float, float]] = []
  vs_blend: list[float] = []

  app_steps = 48
  for k in range(app_steps):
    off = -24.0 + 0.5 * k
    e0, n0, _, _, v0 = existing.point_at_s(existing.s_entry_local + off)
    e1, n1, _, _, v1 = incoming.point_at_s(incoming.s_entry_local + off)
    pts_blend.append(((1.0 - w) * (e0 + ex_off_e) + w * (e1 + in_off_e),
                      (1.0 - w) * (n0 + ex_off_n) + w * (n1 + in_off_n)))
    vs_blend.append((1.0 - w) * v0 + w * v1)

  en_idx = len(pts_blend)
  for k in range(n_arc + 1):
    u = k / float(n_arc)
    e0, n0, _, _, v0 = existing.point_at_s(existing.s_entry_local + u * arc_ex)
    e1, n1, _, _, v1 = incoming.point_at_s(incoming.s_entry_local + u * arc_in)
    pts_blend.append(((1.0 - w) * (e0 + ex_off_e) + w * (e1 + in_off_e),
                      (1.0 - w) * (n0 + ex_off_n) + w * (n1 + in_off_n)))
    vs_blend.append((1.0 - w) * v0 + w * v1)
  ex_idx = len(pts_blend) - 1
  exit_xy = pts_blend[ex_idx]

  tail_steps = 32
  for k in range(1, tail_steps + 1):
    off = 0.5 * k
    e0, n0, _, _, v0 = existing.point_at_s(existing.s_exit_local + off)
    e1, n1, _, _, v1 = incoming.point_at_s(incoming.s_exit_local + off)
    pts_blend.append(((1.0 - w) * (e0 + ex_off_e) + w * (e1 + in_off_e),
                      (1.0 - w) * (n0 + ex_off_n) + w * (n1 + in_off_n)))
    vs_blend.append((1.0 - w) * v0 + w * v1)

  closed = _close_se2_curve(
    pts_blend,
    gps_anchor_xy=(0.0, 0.0),
    gps_in_hdg_rad=math.radians(new_in_deg),
    gps_exit_xy=exit_xy,
    entry_idx=en_idx,
    exit_idx=ex_idx,
    gps_out_hdg_rad=math.radians(new_out_deg),
  )
  t_xy, t_v, t_s = _resample_enu(closed, vs_blend, step_m=0.25)
  if len(t_xy) < 12:
    return None
  t_xy = _smooth_enu(t_xy, passes=2)
  t_th, t_k = _headings_and_kappa(t_xy, t_s, span=4)

  new_en_i = min(range(len(t_xy)), key=lambda i: math.hypot(t_xy[i][0], t_xy[i][1]))
  new_ex_i = min(range(new_en_i, len(t_xy)), key=lambda i: math.hypot(t_xy[i][0] - exit_xy[0], t_xy[i][1] - exit_xy[1]))
  new_s_entry = t_s[new_en_i]
  new_s_exit = max(new_s_entry + 3.0, t_s[new_ex_i])

  new_lane = existing.approach_lane_y0_m
  if incoming.approach_lane_y0_m is not None:
    new_lane = incoming.approach_lane_y0_m if new_lane is None else ((1.0 - w) * new_lane + w * incoming.approach_lane_y0_m)

  new_edge = existing.approach_edge_side_y5_m
  if incoming.approach_edge_side_y5_m is not None:
    new_edge = incoming.approach_edge_side_y5_m if new_edge is None else ((1.0 - w) * new_edge + w * incoming.approach_edge_side_y5_m)

  new_edge_s = existing.approach_edge_s if existing.approach_edge_s else incoming.approach_edge_s
  new_edge_d = existing.approach_edge_delta if existing.approach_edge_delta else incoming.approach_edge_delta
  if existing.approach_edge_s and incoming.approach_edge_s:
    blended_ed: list[float] = []
    for es, ed in zip(existing.approach_edge_s, existing.approach_edge_delta, strict=True):
      best_d = 0.75
      best_v = None
      for ies, ied in zip(incoming.approach_edge_s, incoming.approach_edge_delta, strict=True):
        if abs(ies - es) < best_d:
          best_d = abs(ies - es)
          best_v = ied
      blended_ed.append(((1.0 - w) * ed + w * best_v) if best_v is not None else ed)
    new_edge_d = tuple(blended_ed)

  new_exps = _blend_vision_experiences(existing.vis_experiences, incoming.vis_experiences, weight_b=w)
  now = max(_now_wall_ts(), incoming.last_updated_ts)
  backup = existing.geometry_snapshot() if (is_override or is_shadow_recovery) else existing.prev_backup

  if is_shadow_recovery:
    new_clean = 1
  elif is_override:
    new_clean = max(1, existing.clean_passes)
  else:
    new_clean = min(existing.clean_passes + 1, 999)

  return replace(
    existing,
    cell_key=cell_key_for_latlon(new_lat, new_lon),
    anchor_lat=new_lat,
    anchor_lon=new_lon,
    in_heading_deg=new_in_deg,
    out_heading_deg=new_out_deg,
    delta_heading_deg=new_delta,
    s_entry_local=new_s_entry,
    s_exit_local=new_s_exit,
    pts_e=tuple(p[0] for p in t_xy),
    pts_n=tuple(p[1] for p in t_xy),
    pts_s=tuple(t_s),
    pts_theta_rad=tuple(t_th),
    pts_kappa=tuple(t_k),
    pts_v_ms=tuple(t_v),
    approach_lane_y0_m=new_lane,
    approach_edge_side_y5_m=new_edge,
    approach_edge_s=new_edge_s,
    approach_edge_delta=new_edge_d,
    vis_experiences=new_exps,
    clean_passes=new_clean,
    manual_passes=min(existing.manual_passes + 1, 999),
    override_updates=existing.override_updates + (1 if is_override else 0),
    consecutive_overrides=0,
    trust_state="ready",
    last_updated_ts=now,
    last_driven_ts=now,
    prev_backup=backup,
  )


class TurnBankStore:
  """Spatial-grid sharded local turn submap bank with cross-process flock & lock-free main-thread reads."""

  def __init__(self, bank_dir: Path = DEFAULT_TURN_BANK_DIR, routes_dir: Path | None = None) -> None:
    self.bank_dir = Path(bank_dir)
    self.index_path = self.bank_dir / "index.json"
    self.lock_path = self.bank_dir / ".bank.lock"
    self._routes_dir = Path(routes_dir) if routes_dir is not None else None
    self._lock = threading.RLock()
    self._index_sig: tuple[int, int, int] | None = None
    self._generation: int = 0
    self._last_updated_uid: str = ""
    self._meta_by_uid: dict[str, BankTurnMeta] = {}
    self._cell_cache: OrderedDict[str, dict[str, BankTurn]] = OrderedDict()
    # Immutable snapshots published atomically for zero-I/O, lock-free 100 Hz main-thread reads
    self._stats_snapshot: dict[str, Any] = {
      "turns": 0,
      "cells": 0,
      "generation": 0,
      "last_updated_turn_uid": "",
      "can_rollback": False,
    }
    self._cell_snapshots: dict[str, tuple[BankTurn, ...]] = {}

    if self._routes_dir is not None and not self.index_path.exists() and self._routes_dir.exists():
      self._auto_migrate_routes(self._routes_dir)
    self.sync_from_disk(force=True)

  def _publish_snapshots_unlocked(self) -> None:
    cells = {m.cell_key for m in self._meta_by_uid.values()}
    has_rollback = False
    if self._last_updated_uid and self._last_updated_uid in self._meta_by_uid:
      has_rollback = self._meta_by_uid[self._last_updated_uid].has_backup
    self._stats_snapshot = {
      "turns": len(self._meta_by_uid),
      "cells": len(cells),
      "generation": self._generation,
      "last_updated_turn_uid": self._last_updated_uid,
      "can_rollback": has_rollback,
    }
    self._cell_snapshots = {ck: tuple(td.values()) for ck, td in self._cell_cache.items()}

  @contextmanager
  def _file_lock(self):
    self.bank_dir.mkdir(parents=True, exist_ok=True)
    with self.lock_path.open("a+", encoding="utf-8") as lf:
      fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
      try:
        yield
      finally:
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

  def _load_index_unlocked(self) -> None:
    self._meta_by_uid.clear()
    self._generation = 0
    self._last_updated_uid = ""
    if not self.index_path.exists():
      self._publish_snapshots_unlocked()
      return
    try:
      raw = json.loads(self.index_path.read_text(encoding="utf-8"))
      if not isinstance(raw, dict):
        self._publish_snapshots_unlocked()
        return
      self._generation = int(raw.get("generation", 0))
      self._last_updated_uid = str(raw.get("last_updated_turn_uid", ""))
      for td in raw.get("turns", ()):
        meta = BankTurnMeta.from_dict(td)
        if meta is not None:
          self._meta_by_uid[meta.turn_uid] = meta
    except Exception:
      self._meta_by_uid.clear()
    self._publish_snapshots_unlocked()

  def _save_index_unlocked(self) -> None:
    self._generation += 1
    payload = {
      "version": 1,
      "generation": self._generation,
      "last_updated_turn_uid": self._last_updated_uid,
      "turns": [m.to_dict() for m in self._meta_by_uid.values()],
    }
    _atomic_write_json(self.index_path, payload)
    try:
      st = self.index_path.stat()
      self._index_sig = (st.st_mtime_ns, st.st_ino, st.st_size)
    except Exception:
      self._index_sig = None
    self._publish_snapshots_unlocked()

  def sync_from_disk(self, *, force: bool = False) -> bool:
    """Reload index & invalidate LRU cache if another process mutated index.json."""
    with self._lock:
      try:
        if not self.index_path.exists():
          if force or self._index_sig is not None:
            self._index_sig = None
            self._meta_by_uid.clear()
            self._cell_cache.clear()
            self._last_updated_uid = ""
            self._generation = 0
            self._publish_snapshots_unlocked()
            return True
          return False
        st = self.index_path.stat()
        sig = (st.st_mtime_ns, st.st_ino, st.st_size)
        if not force and sig == self._index_sig:
          return False
        self._index_sig = sig
        self._cell_cache.clear()
        self._load_index_unlocked()
        return True
      except Exception:
        return False

  def _load_cell_unlocked(self, cell_key: str) -> dict[str, BankTurn]:
    if cell_key in self._cell_cache:
      self._cell_cache.move_to_end(cell_key)
      return self._cell_cache[cell_key]
    p = self.bank_dir / f"{cell_key}.json"
    turns: dict[str, BankTurn] = {}
    if p.exists():
      try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
          for td in raw.get("turns", ()):
            t = BankTurn.from_dict(td)
            if t is not None:
              turns[t.turn_uid] = t
      except Exception:
        turns = {}
    self._cell_cache[cell_key] = turns
    while len(self._cell_cache) > MAX_CACHED_CELLS:
      self._cell_cache.popitem(last=False)
    self._publish_snapshots_unlocked()
    return turns

  def _save_cell_unlocked(self, cell_key: str, turns: dict[str, BankTurn]) -> None:
    p = self.bank_dir / f"{cell_key}.json"
    if not turns:
      if p.exists():
        p.unlink()
      self._cell_cache.pop(cell_key, None)
      self._publish_snapshots_unlocked()
      return
    _atomic_write_json(p, {"version": 1, "cell_key": cell_key, "turns": [t.to_dict() for t in turns.values()]})
    self._cell_cache[cell_key] = dict(turns)
    self._cell_cache.move_to_end(cell_key)
    self._publish_snapshots_unlocked()

  def _neighbor_cell_keys(self, lat: float, lon: float) -> list[str]:
    cx, cy = cell_coords_for_latlon(lat, lon)
    return [f"cell_{cx + dx}_{cy + dy}" for dx in (-1, 0, 1) for dy in (-1, 0, 1)]

  def cached_stats(self) -> dict[str, Any]:
    """O(1) lock-free, zero-I/O stats snapshot safe for 100 Hz controlsd main thread."""
    return dict(self._stats_snapshot)

  def prefetch_cells(self, cell_keys: list[str] | set[str]) -> None:
    """Load missing grid cells into RAM cache (call from background I/O thread)."""
    with self._lock:
      for ck in cell_keys:
        if ck not in self._cell_cache:
          self._load_cell_unlocked(ck)

  def stats(self) -> dict[str, Any]:
    with self._lock:
      self.sync_from_disk()
      return dict(self._stats_snapshot)

  def get_turn(self, turn_uid: str) -> BankTurn | None:
    with self._lock:
      self.sync_from_disk()
      meta = self._meta_by_uid.get(turn_uid)
      if meta is None:
        return None
      cell_turns = self._load_cell_unlocked(meta.cell_key)
      return cell_turns.get(turn_uid)

  def _find_matching_unlocked(self, cand: BankTurn) -> BankTurn | None:
    best: BankTurn | None = None
    best_score = math.inf
    for ck in self._neighbor_cell_keys(cand.anchor_lat, cand.anchor_lon):
      cell_turns = self._load_cell_unlocked(ck)
      for ex in cell_turns.values():
        if ex.side != cand.side:
          continue
        if abs(wrap_deg(ex.in_heading_deg - cand.in_heading_deg)) > 25.0:
          continue
        if abs(wrap_deg(ex.out_heading_deg - cand.out_heading_deg)) > 25.0:
          continue
        de, dn = latlon_to_enu(cand.anchor_lat, cand.anchor_lon, ex.anchor_lat, ex.anchor_lon)
        in_rad = math.radians(ex.in_heading_deg)
        lon_sep = de * math.sin(in_rad) + dn * math.cos(in_rad)
        lat_sep = de * math.cos(in_rad) - dn * math.sin(in_rad)
        if abs(lat_sep) <= 6.0 and abs(lon_sep) <= 12.0:
          score = math.hypot(lat_sep, 0.5 * lon_sep)
          if score < best_score:
            best_score = score
            best = ex
    return best

  def find_matching_turn(self, cand: BankTurn) -> BankTurn | None:
    with self._lock:
      self.sync_from_disk()
      return self._find_matching_unlocked(cand)

  def upsert_turn(
    self,
    cand: BankTurn,
    *,
    target_uid: str | None = None,
    weight_override: float | None = None,
    is_override: bool = False,
    median_hacc_m: float = 1.0,
  ) -> tuple[BankTurn | None, str]:
    """Insert a brand-new BankTurn or merge into matching existing BankTurn."""
    with self._file_lock(), self._lock:
      self._load_index_unlocked()
      self._cell_cache.clear()

      existing: BankTurn | None = None
      if target_uid:
        meta = self._meta_by_uid.get(target_uid)
        if meta is not None:
          existing = self._load_cell_unlocked(meta.cell_key).get(target_uid)
      if existing is None:
        existing = self._find_matching_unlocked(cand)

      if existing is None:
        if median_hacc_m > 4.5:
          self._publish_snapshots_unlocked()
          return None, "rejected_hacc"
        ck = cell_key_for_latlon(cand.anchor_lat, cand.anchor_lon)
        uid = cand.turn_uid
        suffix = len(self._meta_by_uid)
        while uid in self._meta_by_uid:
          uid = f"{cand.turn_uid}_{suffix}"
          suffix += 1
        stored = replace(cand, turn_uid=uid, cell_key=ck)
        cell_turns = self._load_cell_unlocked(ck)
        cell_turns[uid] = stored
        self._save_cell_unlocked(ck, cell_turns)
        self._meta_by_uid[uid] = stored.to_meta()
        self._last_updated_uid = uid
        self._save_index_unlocked()
        return stored, "saved_new"

      is_shadow_recovery = (existing.trust_state == "shadow_only" and not is_override)
      if weight_override is not None:
        w = float(weight_override)
      elif is_override or is_shadow_recovery:
        w = 0.65
      else:
        w = 1.0 / float(min(existing.clean_passes + 1, 8))

      merged = merge_bank_turns(
        existing, cand,
        weight=w,
        is_override=is_override,
        is_shadow_recovery=is_shadow_recovery,
        median_hacc_m=median_hacc_m,
      )
      if merged is None:
        return None, "rejected_merge"

      old_ck = existing.cell_key
      new_ck = merged.cell_key
      if old_ck != new_ck:
        old_turns = self._load_cell_unlocked(old_ck)
        old_turns.pop(existing.turn_uid, None)
        self._save_cell_unlocked(old_ck, old_turns)

      new_turns = self._load_cell_unlocked(new_ck)
      new_turns[merged.turn_uid] = merged
      self._save_cell_unlocked(new_ck, new_turns)
      self._meta_by_uid[merged.turn_uid] = merged.to_meta()
      self._last_updated_uid = merged.turn_uid
      self._save_index_unlocked()

      if is_override:
        action = "updated_override"
      elif is_shadow_recovery:
        action = "recovered_ready"
      else:
        action = "updated_manual"
      return merged, action

  def record_unresolved_override(self, turn_uid: str) -> BankTurn | None:
    """Increment consecutive_overrides; downgrade to shadow_only at >= 3."""
    with self._file_lock(), self._lock:
      self._load_index_unlocked()
      self._cell_cache.clear()
      meta = self._meta_by_uid.get(turn_uid)
      if meta is None:
        return None
      cell_turns = self._load_cell_unlocked(meta.cell_key)
      turn = cell_turns.get(turn_uid)
      if turn is None:
        return None
      consec = turn.consecutive_overrides + 1
      trust = "shadow_only" if consec >= 3 else turn.trust_state
      updated = replace(
        turn,
        consecutive_overrides=consec,
        trust_state=trust,
        last_updated_ts=_now_wall_ts(),
      )
      cell_turns[turn_uid] = updated
      self._save_cell_unlocked(meta.cell_key, cell_turns)
      self._meta_by_uid[turn_uid] = updated.to_meta()
      self._save_index_unlocked()
      return updated

  def refine_from_clean_replay(
    self,
    turn_uid: str,
    pass_samples: list[dict[str, Any]],
    *,
    auto_calibrate: bool = True,
    max_anchor_shift_m: float = 2.5,
    max_med_hacc_m: float = 2.5,
  ) -> BankTurn | None:
    """Clean autonomous DONE hook: refines anchor, approach baselines, and vision experience ONLY (never curve shape)."""
    with self._file_lock(), self._lock:
      self._load_index_unlocked()
      self._cell_cache.clear()
      meta = self._meta_by_uid.get(turn_uid)
      if meta is None:
        return None
      cell_turns = self._load_cell_unlocked(meta.cell_key)
      turn = cell_turns.get(turn_uid)
      if turn is None:
        return None

      now = _now_wall_ts()
      new_passes = min(turn.clean_passes + 1, 999)
      new_lat, new_lon = turn.anchor_lat, turn.anchor_lon
      new_lane = turn.approach_lane_y0_m
      new_edge = turn.approach_edge_side_y5_m
      new_exps = turn.vis_experiences

      if auto_calibrate and len(pass_samples) >= 8:
        haccs = sorted(float(s["hacc_m"]) for s in pass_samples
                       if s.get("hacc_m") is not None and math.isfinite(float(s["hacc_m"])))
        if haccs and haccs[len(haccs) // 2] <= max_med_hacc_m:
          w = 1.0 / float(min(new_passes, 8))
          app_se = [float(s["shift_e"]) for s in pass_samples if s.get("phase") == "APPROACH" and s.get("shift_e") is not None]
          app_sn = [float(s["shift_n"]) for s in pass_samples if s.get("phase") == "APPROACH" and s.get("shift_n") is not None]
          if app_se and app_sn:
            de_raw = sorted(app_se)[len(app_se) // 2]
            dn_raw = sorted(app_sn)[len(app_sn) // 2]
            if math.isfinite(de_raw) and math.isfinite(dn_raw) and math.hypot(de_raw, dn_raw) <= max_anchor_shift_m:
              new_lat, new_lon = enu_to_latlon(w * de_raw, w * dn_raw, turn.anchor_lat, turn.anchor_lon)

          app_lanes = [float(s["lane_y0_m"]) for s in pass_samples
                       if s.get("phase") == "APPROACH" and s.get("lane_y0_m") is not None and abs(float(s["lane_y0_m"])) <= 1.2]
          if app_lanes:
            med_lane = sorted(app_lanes)[len(app_lanes) // 2]
            new_lane = med_lane if new_lane is None else ((1.0 - w) * new_lane + w * med_lane)

          app_edges = [float(s["edge_side_y5_m"]) for s in pass_samples
                       if s.get("phase") == "APPROACH"
                       and s.get("edge_side_y5_m") is not None
                       and float(s.get("edge_std", 99.0)) < 1.5
                       and float(s.get("s_rel_cal", -99.0)) <= -8.0]
          if app_edges:
            med_edge = sorted(app_edges)[len(app_edges) // 2]
            new_edge = med_edge if new_edge is None else ((1.0 - w) * new_edge + w * med_edge)

          vis_cands = [(float(s["s_rel_cal"]), tuple(int(v) for v in s["vis_fp"]))
                       for s in pass_samples if s.get("vis_fp") is not None and s.get("s_rel_cal") is not None]
          if len(vis_cands) >= 5:
            vis_cands.sort(key=lambda item: item[0])
            inc_exp = VisionExperience(
              ts=now,
              hour_bucket=hour_bucket_from_ts(now),
              vis_s=tuple(c[0] for c in vis_cands),
              vis_fps=tuple(c[1] for c in vis_cands),
            )
            new_exps = _blend_vision_experiences(turn.vis_experiences, (inc_exp,), weight_b=w)

      new_ck = cell_key_for_latlon(new_lat, new_lon)
      updated = replace(
        turn,
        cell_key=new_ck,
        anchor_lat=new_lat,
        anchor_lon=new_lon,
        approach_lane_y0_m=new_lane,
        approach_edge_side_y5_m=new_edge,
        vis_experiences=new_exps,
        clean_passes=new_passes,
        consecutive_overrides=0,
        last_driven_ts=now,
        last_updated_ts=now,
      )
      if new_ck != meta.cell_key:
        cell_turns.pop(turn_uid, None)
        self._save_cell_unlocked(meta.cell_key, cell_turns)
        dst_turns = self._load_cell_unlocked(new_ck)
        dst_turns[turn_uid] = updated
        self._save_cell_unlocked(new_ck, dst_turns)
      else:
        cell_turns[turn_uid] = updated
        self._save_cell_unlocked(new_ck, cell_turns)
      self._meta_by_uid[turn_uid] = updated.to_meta()
      self._save_index_unlocked()
      return updated

  def rollback_last_update(self) -> BankTurn | None:
    """Restore prev_backup on index.json's last_updated_turn_uid."""
    with self._file_lock(), self._lock:
      self._load_index_unlocked()
      self._cell_cache.clear()
      uid = self._last_updated_uid
      if not uid or uid not in self._meta_by_uid:
        return None
      meta = self._meta_by_uid[uid]
      cell_turns = self._load_cell_unlocked(meta.cell_key)
      turn = cell_turns.get(uid)
      if turn is None:
        return None
      restored = turn.restore_from_backup()
      if restored is None:
        return None
      if restored.cell_key != meta.cell_key:
        cell_turns.pop(uid, None)
        self._save_cell_unlocked(meta.cell_key, cell_turns)
        dst = self._load_cell_unlocked(restored.cell_key)
        dst[uid] = restored
        self._save_cell_unlocked(restored.cell_key, dst)
      else:
        cell_turns[uid] = restored
        self._save_cell_unlocked(meta.cell_key, cell_turns)
      self._meta_by_uid[uid] = restored.to_meta()
      self._save_index_unlocked()
      return restored

  def clear_bank(self) -> int:
    """Remove all cell files and reset index.json."""
    with self._file_lock(), self._lock:
      self._load_index_unlocked()
      removed = len(self._meta_by_uid)
      if self.bank_dir.exists():
        for p in self.bank_dir.glob("cell_*.json"):
          try:
            p.unlink()
          except Exception:
            pass
      self._meta_by_uid.clear()
      self._cell_cache.clear()
      self._last_updated_uid = ""
      self._save_index_unlocked()
      return removed

  @staticmethod
  def _select_upcoming_from_turns(
    turns_iter: Any,
    lat: float,
    lon: float,
    heading_deg: float,
    *,
    max_lookahead_m: float = 45.0,
    min_lookahead_m: float = -4.5,
    max_lat_corridor_m: float = 6.5,
    max_hdg_err_deg: float = 30.0,
    exclude_uids: set[str] | None = None,
  ) -> tuple[tuple[BankTurn, float, float] | None, tuple[BankTurn, float, float] | None]:
    excl = exclude_uids or set()
    best_r_ready: tuple[BankTurn, float, float] | None = None
    best_l_ready: tuple[BankTurn, float, float] | None = None
    best_r_shadow: tuple[BankTurn, float, float] | None = None
    best_l_shadow: tuple[BankTurn, float, float] | None = None

    for turn in turns_iter:
      if turn.turn_uid in excl:
        continue
      if abs(wrap_deg(heading_deg - turn.in_heading_deg)) > max_hdg_err_deg:
        continue
      ego_e, ego_n = latlon_to_enu(lat, lon, turn.anchor_lat, turn.anchor_lon)
      in_rad = math.radians(turn.in_heading_deg)
      fwd_rel = ego_e * math.sin(in_rad) + ego_n * math.cos(in_rad)
      lat_rel = ego_e * math.cos(in_rad) - ego_n * math.sin(in_rad)
      dist_to_entry = -fwd_rel
      if not (min_lookahead_m <= dist_to_entry <= max_lookahead_m):
        continue
      if abs(lat_rel) > max_lat_corridor_m:
        continue
      cand_tuple = (turn, dist_to_entry, lat_rel)
      is_ready = (turn.trust_state == "ready")
      if turn.side == 1:
        if is_ready:
          if best_r_ready is None or dist_to_entry < best_r_ready[1]:
            best_r_ready = cand_tuple
        elif best_r_shadow is None or dist_to_entry < best_r_shadow[1]:
          best_r_shadow = cand_tuple
      elif turn.side == -1:
        if is_ready:
          if best_l_ready is None or dist_to_entry < best_l_ready[1]:
            best_l_ready = cand_tuple
        elif best_l_shadow is None or dist_to_entry < best_l_shadow[1]:
          best_l_shadow = cand_tuple

    return (best_r_ready if best_r_ready is not None else best_r_shadow,
            best_l_ready if best_l_ready is not None else best_l_shadow)

  def query_upcoming_turns_cached(
    self,
    lat: float,
    lon: float,
    heading_deg: float,
    *,
    max_lookahead_m: float = 45.0,
    min_lookahead_m: float = -4.5,
    max_lat_corridor_m: float = 6.5,
    max_hdg_err_deg: float = 30.0,
    exclude_uids: set[str] | None = None,
  ) -> tuple[tuple[BankTurn, float, float] | None, tuple[BankTurn, float, float] | None, list[str]]:
    """Lock-free, zero-I/O 3x3 cell query against RAM snapshots; also returns uncached neighbor cell keys."""
    snaps = self._cell_snapshots
    missing: list[str] = []
    loaded_turns: list[BankTurn] = []
    for ck in self._neighbor_cell_keys(lat, lon):
      tup = snaps.get(ck)
      if tup is None:
        missing.append(ck)
      else:
        loaded_turns.extend(tup)
    slot_r, slot_l = self._select_upcoming_from_turns(
      loaded_turns, lat, lon, heading_deg,
      max_lookahead_m=max_lookahead_m,
      min_lookahead_m=min_lookahead_m,
      max_lat_corridor_m=max_lat_corridor_m,
      max_hdg_err_deg=max_hdg_err_deg,
      exclude_uids=exclude_uids,
    )
    return slot_r, slot_l, missing

  def query_upcoming_turns(
    self,
    lat: float,
    lon: float,
    heading_deg: float,
    *,
    max_lookahead_m: float = 45.0,
    min_lookahead_m: float = -4.5,
    max_lat_corridor_m: float = 6.5,
    max_hdg_err_deg: float = 30.0,
    exclude_uids: set[str] | None = None,
  ) -> tuple[tuple[BankTurn, float, float] | None, tuple[BankTurn, float, float] | None]:
    """Query 3x3 cells around ego (synchronous disk reload if needed; use query_upcoming_turns_cached in 100 Hz loops)."""
    with self._lock:
      self.sync_from_disk()
      loaded_turns: list[BankTurn] = []
      for ck in self._neighbor_cell_keys(lat, lon):
        loaded_turns.extend(self._load_cell_unlocked(ck).values())
    return self._select_upcoming_from_turns(
      loaded_turns, lat, lon, heading_deg,
      max_lookahead_m=max_lookahead_m,
      min_lookahead_m=min_lookahead_m,
      max_lat_corridor_m=max_lat_corridor_m,
      max_hdg_err_deg=max_hdg_err_deg,
      exclude_uids=exclude_uids,
    )

  def import_recorded_route(self, route: Any) -> int:
    """Import all turns from a RecordedRoute into the Turn Bank."""
    if route is None or not getattr(route, "turns", ()):
      return 0
    from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import repair_recorded_route_turns
    repaired, _ = repair_recorded_route_turns(route)
    ts = float(getattr(repaired, "created_at", 0.0)) or _now_wall_ts()
    hb = hour_bucket_from_ts(ts)
    count = 0
    for rt in repaired.turns:
      bt = BankTurn.from_recorded_turn(rt, hour_bucket=hb, ts=ts)
      saved, _ = self.upsert_turn(bt, median_hacc_m=1.0)
      if saved is not None:
        count += 1
    return count

  def _auto_migrate_routes(self, routes_dir: Path) -> int:
    from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import load_saved_route
    total = 0
    for p in sorted(routes_dir.glob("*.json")):
      route = load_saved_route(p.stem, routes_dir)
      if route is not None:
        total += self.import_recorded_route(route)
    return total


def _median_or_none_local(vals: list[float | None]) -> float | None:
  clean = sorted(float(v) for v in vals if v is not None and math.isfinite(v))
  if not clean:
    return None
  return clean[len(clean) // 2]


@dataclass(frozen=True)
class InterruptionContext:
  turn_uid: str
  side: int
  out_heading_deg: float
  override_s: float
  start_s_cum: float
  ts: float


@dataclass(frozen=True)
class HarvesterEvent:
  kind: str          # "saved_new" | "updated_manual" | "updated_override" | "downgraded_shadow" | "recovered_ready"
  side: int          # +1 RIGHT, -1 LEFT
  turn_uid: str
  ts: float


def _build_bank_turn_from_slice(
  samples: list[dict[str, Any]],
  *,
  s_entry_hint: float,
  s_exit_hint: float,
  ts: float | None = None,
) -> tuple[BankTurn | None, float]:
  """Build a Part 0.5 closed BankTurn directly from a ring-buffer sample slice."""
  if len(samples) < 16:
    return None, 99.0

  # Reject reverse gear anywhere in [s_entry - 20 m, s_exit + 10 m]
  for s in samples:
    sc = float(s.get("s_cum", 0.0))
    if (s_entry_hint - 20.0) <= sc <= (s_exit_hint + 10.0) and float(s.get("v_ego", 0.0)) < -0.2:
      return None, 99.0

  haccs = sorted(float(s["hacc_m"]) for s in samples if math.isfinite(float(s.get("hacc_m", 99.0))))
  if not haccs:
    return None, 99.0
  med_hacc = haccs[len(haccs) // 2]
  if med_hacc > 4.5:
    return None, med_hacc

  origin_lat = float(samples[0]["lat"])
  origin_lon = float(samples[0]["lon"])
  raw_xy: list[tuple[float, float]] = []
  raw_v: list[float] = []
  s_filt: list[float] = [0.0]
  for k, s in enumerate(samples):
    pe, pn = latlon_to_enu(float(s["lat"]), float(s["lon"]), origin_lat, origin_lon)
    raw_xy.append((pe, pn))
    raw_v.append(max(0.0, float(s.get("v_ego", 5.0))))
    if k > 0:
      s_filt.append(s_filt[-1] + math.hypot(pe - raw_xy[k - 1][0], pn - raw_xy[k - 1][1]))

  xy_1m, v_1m, s_1m = _resample_enu(raw_xy, raw_v, step_m=1.0)
  if len(xy_1m) < 20 or s_1m[-1] < 25.0:
    return None, med_hacc
  xy_1m = _smooth_enu(xy_1m, passes=3)
  th_1m, kappa_1m = _headings_and_kappa(xy_1m, s_1m, span=2)
  hdg_1m = [math.degrees(th) % 360.0 for th in th_1m]

  # Map hint arc positions into s_1m
  s_base = float(samples[0].get("s_cum", 0.0))
  est_en = max(0.0, s_entry_hint - s_base)
  est_ex = max(est_en + 3.0, s_exit_hint - s_base)

  n_1m = len(xy_1m)
  # Locate dominant curvature segment nearest to [est_en, est_ex]
  best_seg: tuple[int, int, int] | None = None
  best_overlap = -1.0
  i = 0
  while i < n_1m:
    if abs(kappa_1m[i]) >= 0.025:
      sign = 1 if kappa_1m[i] > 0 else -1
      j = i
      while j + 1 < n_1m and abs(kappa_1m[j + 1]) >= 0.010 and (kappa_1m[j + 1] * sign) >= 0:
        j += 1
      ls = i
      while ls - 1 >= 0 and abs(kappa_1m[ls - 1]) >= 0.022 and (kappa_1m[ls - 1] * sign) >= 0:
        ls -= 1
      ov = min(s_1m[j], est_ex + 6.0) - max(s_1m[ls], est_en - 6.0)
      if ov > best_overlap:
        best_overlap = ov
        best_seg = (ls, j, sign)
      i = j + 1
    else:
      i += 1

  if best_seg is None:
    return None, med_hacc

  ls, rs, _ = best_seg
  s_entry = s_1m[ls]
  s_exit = s_1m[rs]
  arc_len = s_exit - s_entry
  if arc_len < 5.0 or arc_len > 90.0 or s_entry < 14.0 or (s_1m[-1] - s_exit) < 5.0:
    return None, med_hacc

  h_lo = max(0, ls - 2)
  h_hi = min(n_1m - 1, rs + 2)
  delta_deg = sum(wrap_deg(hdg_1m[k + 1] - hdg_1m[k]) for k in range(h_lo, h_hi))
  if abs(delta_deg) < 35.0 or abs(delta_deg) > 155.0:
    return None, med_hacc

  side = 1 if delta_deg > 0 else -1
  desire = "turnRight" if side == 1 else "turnLeft"

  in_b = max(1, ls - 2) if ls >= 3 else min(n_1m - 1, ls + 1)
  in_a = in_b
  while in_a > max(0, ls - 14) and abs(kappa_1m[in_a - 1]) < 0.020:
    in_a -= 1
  if in_b - in_a < 2:
    in_a = max(0, in_b - 4)
  in_hdg_rad = bearing_rad_enu(xy_1m[in_b][0] - xy_1m[in_a][0], xy_1m[in_b][1] - xy_1m[in_a][1])
  in_hdg_deg = math.degrees(in_hdg_rad) % 360.0

  if rs + 8 < n_1m:
    out_a = rs + 5
  elif rs + 3 < n_1m:
    out_a = min(n_1m - 2, rs + 2)
  else:
    out_a = rs
  out_b = min(n_1m - 1, rs + 15)
  out_hdg_rad = bearing_rad_enu(xy_1m[out_b][0] - xy_1m[out_a][0], xy_1m[out_b][1] - xy_1m[out_a][1])
  out_hdg_deg = math.degrees(out_hdg_rad) % 360.0

  ax0, ay0 = xy_1m[ls]
  ex0, ey0 = xy_1m[rs]
  anchor_lat, anchor_lon = enu_to_latlon(ax0, ay0, origin_lat, origin_lon)

  s_win_start = max(0.0, s_entry - 28.0)
  s_win_end = min(s_1m[-1], s_exit + 18.0)

  lane_vals: list[float | None] = []
  edge_vals: list[float | None] = []
  for k, sf in enumerate(s_filt):
    if (s_entry - 24.0) <= sf <= (s_entry - 6.0):
      ly = samples[k].get("lane_y0_m")
      if ly is not None and math.isfinite(float(ly)) and abs(float(ly)) <= 1.2:
        lane_vals.append(float(ly))
      if sf <= (s_entry - 8.0):
        ey = samples[k].get("right_edge_y5" if side == 1 else "left_edge_y5")
        estd = samples[k].get("right_edge_std" if side == 1 else "left_edge_std")
        if ey is not None and estd is not None and math.isfinite(float(ey)) and math.isfinite(float(estd)) and float(estd) < 1.5:
          edge_vals.append(float(ey))
  app_lane_y0 = _median_or_none_local(lane_vals)
  app_edge_y5 = _median_or_none_local(edge_vals)

  vis_s_list: list[float] = []
  vis_fps_list: list[tuple[int, ...]] = []
  for target_m in range(-24, -1):
    best_k = -1
    best_dt = 0.65
    for k, sf in enumerate(s_filt):
      s_rel = sf - s_entry
      if abs(s_rel - target_m) < best_dt and samples[k].get("vis_fp") is not None:
        best_dt = abs(s_rel - target_m)
        best_k = k
    if best_k >= 0:
      vis_s_list.append(round(s_filt[best_k] - s_entry, 2))
      vis_fps_list.append(tuple(int(v) for v in samples[best_k]["vis_fp"]))

  edge_s_list: list[float] = []
  edge_d_list: list[float] = []
  e_key = "edge_open_r" if side == 1 else "edge_open_l"
  estd_key = "right_edge_std" if side == 1 else "left_edge_std"
  for target_m in range(-16, 2):
    best_k = -1
    best_dt = 0.65
    for k, sf in enumerate(s_filt):
      s_rel = sf - s_entry
      ev = samples[k].get(e_key)
      estd = samples[k].get(estd_key, 99.0)
      if abs(s_rel - target_m) < best_dt and ev is not None and estd is not None and float(estd) <= 1.8:
        best_dt = abs(s_rel - target_m)
        best_k = k
    if best_k >= 0:
      edge_s_list.append(round(s_filt[best_k] - s_entry, 2))
      edge_d_list.append(round(float(samples[best_k][e_key]), 3))

  idx_lo = max(0, next((k for k, sf in enumerate(s_filt) if sf >= s_win_start), 0))
  idx_hi = min(len(samples) - 1, next((k for k in range(len(s_filt) - 1, -1, -1) if s_filt[k] <= s_win_end), len(samples) - 1))
  idx_en = min(idx_hi, max(idx_lo, min(range(idx_lo, idx_hi + 1), key=lambda k: abs(s_filt[k] - s_entry))))
  idx_ex = min(idx_hi, max(idx_en, min(range(idx_en, idx_hi + 1), key=lambda k: abs(s_filt[k] - s_exit))))

  turn_pts_anchor: list[tuple[float, float]] = []
  turn_vs: list[float] = []
  if (idx_hi - idx_lo) >= 6 and (idx_ex - idx_en) >= 2:
    odom_seg = [(float(samples[k]["odom_e"]), float(samples[k]["odom_n"])) for k in range(idx_lo, idx_hi + 1)]
    aligned_global = _close_se2_curve(
      odom_seg,
      gps_anchor_xy=(ax0, ay0),
      gps_in_hdg_rad=in_hdg_rad,
      gps_exit_xy=(ex0, ey0),
      entry_idx=idx_en - idx_lo,
      exit_idx=idx_ex - idx_lo,
      gps_out_hdg_rad=out_hdg_rad,
    )
    turn_pts_anchor = [(e - ax0, n - ay0) for e, n in aligned_global]
    turn_vs = [max(0.0, float(samples[k].get("v_ego", 5.0))) for k in range(idx_lo, idx_hi + 1)]
  else:
    k_lo = max(0, int(round(s_win_start)))
    k_hi = min(n_1m - 1, int(round(s_win_end)))
    turn_pts_anchor = [(xy_1m[k][0] - ax0, xy_1m[k][1] - ay0) for k in range(k_lo, k_hi + 1)]
    turn_vs = [v_1m[k] for k in range(k_lo, k_hi + 1)]

  t_xy, t_v, t_s = _resample_enu(turn_pts_anchor, turn_vs, step_m=0.25)
  if len(t_xy) < 12:
    return None, med_hacc
  t_xy = _smooth_enu(t_xy, passes=4)
  t_th, t_k = _headings_and_kappa(t_xy, t_s, span=4)

  en_i = min(range(len(t_xy)), key=lambda idx_: math.hypot(t_xy[idx_][0], t_xy[idx_][1]))
  ex_dx, ex_dy = ex0 - ax0, ey0 - ay0
  ex_i = min(range(en_i, len(t_xy)), key=lambda idx_: math.hypot(t_xy[idx_][0] - ex_dx, t_xy[idx_][1] - ex_dy))
  s_entry_local = t_s[en_i]
  s_exit_local = max(s_entry_local + 3.0, t_s[ex_i])

  now_ts = _now_wall_ts() if ts is None else float(ts)
  hb = hour_bucket_from_ts(now_ts)
  ck = cell_key_for_latlon(anchor_lat, anchor_lon)
  side_tag = "r" if side == 1 else "l"
  hdg_b = (int(round((in_hdg_deg % 360.0) / 15.0)) * 15) % 360
  uid = f"tb_{ck}_{side_tag}_{hdg_b:03d}_{int(now_ts * 1000) % 1_000_000:06d}"

  exps: tuple[VisionExperience, ...] = ()
  if vis_s_list and vis_fps_list:
    exps = (VisionExperience(ts=now_ts, hour_bucket=hb, vis_s=tuple(vis_s_list), vis_fps=tuple(vis_fps_list)),)

  return BankTurn(
    turn_uid=uid,
    cell_key=ck,
    side=side,
    desire=desire,
    anchor_lat=anchor_lat,
    anchor_lon=anchor_lon,
    in_heading_deg=in_hdg_deg,
    out_heading_deg=out_hdg_deg,
    delta_heading_deg=delta_deg,
    s_entry_local=s_entry_local,
    s_exit_local=s_exit_local,
    pts_e=tuple(p[0] for p in t_xy),
    pts_n=tuple(p[1] for p in t_xy),
    pts_s=tuple(t_s),
    pts_theta_rad=tuple(t_th),
    pts_kappa=tuple(t_k),
    pts_v_ms=tuple(t_v),
    approach_lane_y0_m=app_lane_y0,
    approach_edge_side_y5_m=app_edge_y5,
    approach_edge_s=tuple(edge_s_list),
    approach_edge_delta=tuple(edge_d_list),
    vis_experiences=exps,
    clean_passes=1,
    manual_passes=1,
    override_updates=0,
    consecutive_overrides=0,
    trust_state="ready",
    created_ts=now_ts,
    last_updated_ts=now_ts,
    last_driven_ts=now_ts,
    prev_backup=None,
  ), med_hacc


class PassiveTurnHarvester:
  """Always-on 100 Hz RAM ring buffer that captures clean human & post-override turns."""

  def __init__(self, store: TurnBankStore, *, async_io: bool = True) -> None:
    self.store = store
    self.async_io = bool(async_io)
    self._samples: list[dict[str, Any]] = []
    self._origin_lat = 0.0
    self._origin_lon = 0.0
    self._has_origin = False
    self._last_stored_xy: tuple[float, float] | None = None
    self._odom_e = 0.0
    self._odom_n = 0.0
    self._odom_hdg_rad = 0.0
    self._imu_ref_hdg = 0.0
    self._prev_imu_yaw_rad: float | None = None
    self._imu_yaw_reject_ticks = 0
    self._s_cum = 0.0

    # Corner detection state: "IDLE" | "IN_CORNER" | "EXITING"
    self._state = "IDLE"
    self._corner_start_s = 0.0
    self._corner_exit_s = 0.0
    self._corner_sign = 0
    self._yaw_accum_deg = 0.0
    self._arc_ticks = 0
    self._arc_lat_active_ticks = 0
    self._arc_had_replay_actuating = False
    self._arc_had_override = False
    self._exit_dist_m = 0.0
    self._exit_stop_s = 0.0
    self._interruption: InterruptionContext | None = None

    self._events: list[HarvesterEvent] = []
    self._events_lock = threading.Lock()
    self._sync_pending = False
    self._prefetch_pending: set[str] = set()
    self._job_q: queue.Queue[Any] | None = None
    if self.async_io:
      self._job_q = queue.Queue(maxsize=32)
      threading.Thread(target=self._worker_loop, daemon=True, name="RouteReplayBankIO").start()

  def request_sync(self) -> None:
    """Coalesced background index.json sync (synchronous when async_io=False)."""
    if not self.async_io:
      self.store.sync_from_disk()
      return
    with self._events_lock:
      if self._sync_pending:
        return
      self._sync_pending = True

    def _job() -> None:
      try:
        self.store.sync_from_disk()
      finally:
        with self._events_lock:
          self._sync_pending = False

    self._submit(_job)

  def request_prefetch(self, cell_keys: list[str]) -> None:
    """Coalesced background cell prefetch (synchronous when async_io=False)."""
    if not cell_keys:
      return
    if not self.async_io:
      self.store.prefetch_cells(cell_keys)
      return
    with self._events_lock:
      new_keys = [ck for ck in cell_keys if ck not in self._prefetch_pending]
      if not new_keys:
        return
      self._prefetch_pending.update(new_keys)

    def _job() -> None:
      try:
        self.store.prefetch_cells(new_keys)
      finally:
        with self._events_lock:
          for ck in new_keys:
            self._prefetch_pending.discard(ck)

    self._submit(_job)

  def request_import_route(self, route: Any) -> None:
    """Import a saved RecordedRoute on the serialized bank I/O worker."""
    self._submit(lambda: self.store.import_recorded_route(route))

  def _worker_loop(self) -> None:
    assert self._job_q is not None
    while True:
      job = self._job_q.get()
      try:
        job()
      except Exception:
        pass
      finally:
        self._job_q.task_done()

  def _submit(self, fn: Any) -> None:
    if self.async_io and self._job_q is not None:
      try:
        self._job_q.put_nowait(fn)
      except queue.Full:
        pass
    else:
      fn()

  def _emit_event(self, ev: HarvesterEvent) -> None:
    with self._events_lock:
      self._events.append(ev)
      if len(self._events) > 16:
        self._events.pop(0)

  def pop_recent_event(self) -> HarvesterEvent | None:
    with self._events_lock:
      return self._events.pop(0) if self._events else None

  def reset(self) -> None:
    self._samples.clear()
    self._has_origin = False
    self._last_stored_xy = None
    self._odom_e = 0.0
    self._odom_n = 0.0
    self._odom_hdg_rad = 0.0
    self._imu_ref_hdg = 0.0
    self._prev_imu_yaw_rad = None
    self._imu_yaw_reject_ticks = 0
    self._s_cum = 0.0
    self._state = "IDLE"
    self._interruption = None
    self._reset_corner()

  def _reset_corner(self) -> None:
    self._corner_start_s = 0.0
    self._corner_exit_s = 0.0
    self._corner_sign = 0
    self._yaw_accum_deg = 0.0
    self._arc_ticks = 0
    self._arc_lat_active_ticks = 0
    self._arc_had_replay_actuating = False
    self._arc_had_override = False
    self._exit_dist_m = 0.0
    self._exit_stop_s = 0.0

  def mark_interrupted_turn(self, turn_uid: str, side: int, out_heading_deg: float,
                            override_s: float = 0.0, now: float | None = None) -> None:
    self._interruption = InterruptionContext(
      turn_uid=str(turn_uid),
      side=int(side),
      out_heading_deg=float(out_heading_deg),
      override_s=float(override_s),
      start_s_cum=self._s_cum,
      ts=time.monotonic() if now is None else float(now),
    )
    self._arc_had_override = True

  def _flush_corner(self, now: float) -> None:
    s_en = self._corner_start_s
    s_ex = self._corner_exit_s
    lat_ratio = self._arc_lat_active_ticks / float(max(self._arc_ticks, 1))
    had_replay = self._arc_had_replay_actuating
    had_override = self._arc_had_override
    interruption = self._interruption

    # Extract window slice [s_en - 34 m, s_ex + 22 m]
    window = [dict(s) for s in self._samples if (s_en - 34.0) <= float(s["s_cum"]) <= (s_ex + 22.0)]
    self._state = "IDLE"
    self._interruption = None
    self._reset_corner()

    # Pure autonomous replay pass without override -> skip curve merge (DONE handles anchor/vision only)
    if had_replay and not had_override and interruption is None:
      return
    # MADS-steered sweeping bend -> reject (single-tick steering flicker without replay interruption cannot bypass!)
    if interruption is None and lat_ratio > 0.50:
      return

    def _job() -> None:
      cand, med_hacc = _build_bank_turn_from_slice(window, s_entry_hint=s_en, s_exit_hint=s_ex)
      if cand is None:
        if interruption is not None:
          upd = self.store.record_unresolved_override(interruption.turn_uid)
          if upd is not None and upd.trust_state == "shadow_only":
            self._emit_event(HarvesterEvent("downgraded_shadow", interruption.side, interruption.turn_uid, now))
        return

      if interruption is not None:
        same_turn = (
          cand.side == interruption.side
          and abs(wrap_deg(cand.out_heading_deg - interruption.out_heading_deg)) <= 25.0
        )
        if same_turn:
          saved, action = self.store.upsert_turn(
            cand,
            target_uid=interruption.turn_uid,
            weight_override=0.65,
            is_override=True,
            median_hacc_m=med_hacc,
          )
          if saved is not None:
            self._emit_event(HarvesterEvent(action, saved.side, saved.turn_uid, now))
          return
        # Different turn (e.g., driver took Left instead of interrupted Right)
        upd = self.store.record_unresolved_override(interruption.turn_uid)
        if upd is not None and upd.trust_state == "shadow_only":
          self._emit_event(HarvesterEvent("downgraded_shadow", interruption.side, interruption.turn_uid, now))
        saved_other, action_other = self.store.upsert_turn(cand, median_hacc_m=med_hacc)
        if saved_other is not None:
          self._emit_event(HarvesterEvent(action_other, saved_other.side, saved_other.turn_uid, now))
        return

      saved, action = self.store.upsert_turn(cand, median_hacc_m=med_hacc)
      if saved is not None:
        self._emit_event(HarvesterEvent(action, saved.side, saved.turn_uid, now))

    self._submit(_job)

  def _handle_straight_abort_interruption(self, now: float) -> None:
    ctx = self._interruption
    if ctx is None:
      return
    self._interruption = None

    def _job() -> None:
      upd = self.store.record_unresolved_override(ctx.turn_uid)
      if upd is not None and upd.trust_state == "shadow_only":
        self._emit_event(HarvesterEvent("downgraded_shadow", ctx.side, ctx.turn_uid, now))

    self._submit(_job)

  def step(
    self,
    *,
    dt: float,
    rear_lat: float,
    rear_lon: float,
    heading_deg: float,
    pose_valid: bool,
    hacc_m: float,
    v_ego: float,
    yaw_rate_rad_s: float,
    current_curvature: float,
    lat_active: bool = False,
    replay_actuating: bool = False,
    driver_override: bool = False,
    lane_y0_m: float | None = None,
    left_edge_y5: float = -10.0,
    right_edge_y5: float = 10.0,
    left_edge_std: float = 10.0,
    right_edge_std: float = 10.0,
    left_edge_open_delta: float | None = None,
    right_edge_open_delta: float | None = None,
    vision_fp: tuple[int, ...] | None = None,
    imu_yaw_rad: float | None = None,
    now: float | None = None,
  ) -> None:
    if not pose_valid or hacc_m > 4.5:
      return
    if not (math.isfinite(rear_lat) and math.isfinite(rear_lon) and math.isfinite(heading_deg)):
      return
    t_now = time.monotonic() if now is None else float(now)

    if not self._has_origin:
      self._origin_lat = rear_lat
      self._origin_lon = rear_lon
      self._has_origin = True
      self._odom_hdg_rad = math.radians(heading_deg)
      self._imu_ref_hdg = self._odom_hdg_rad
      self._prev_imu_yaw_rad = imu_yaw_rad if (imu_yaw_rad is not None and math.isfinite(imu_yaw_rad)) else None
      self._imu_yaw_reject_ticks = 0

    # Continuous 100 Hz SE(2) + IMU odometry (same math as RouteRecorder)
    ds = 0.0
    if 0.0 < dt <= 0.25 and math.isfinite(v_ego) and math.isfinite(yaw_rate_rad_s):
      mid_hdg = self._odom_hdg_rad + 0.5 * yaw_rate_rad_s * dt
      self._odom_e += v_ego * dt * math.sin(mid_hdg)
      self._odom_n += v_ego * dt * math.cos(mid_hdg)
      self._odom_hdg_rad = (self._odom_hdg_rad + yaw_rate_rad_s * dt) % (2.0 * math.pi)
      if imu_yaw_rad is not None and math.isfinite(imu_yaw_rad):
        if self._prev_imu_yaw_rad is None:
          self._prev_imu_yaw_rad = imu_yaw_rad
          self._imu_ref_hdg = self._odom_hdg_rad
          self._imu_yaw_reject_ticks = 0
        else:
          dyaw = wrap_rad(imu_yaw_rad - self._prev_imu_yaw_rad)
          if abs(dyaw) <= math.radians(8.0):
            self._prev_imu_yaw_rad = imu_yaw_rad
            self._imu_yaw_reject_ticks = 0
            if abs(dyaw) > 1e-6:
              self._imu_ref_hdg = (self._imu_ref_hdg + dyaw) % (2.0 * math.pi)
              err = wrap_rad(self._imu_ref_hdg - self._odom_hdg_rad)
              if abs(err) <= math.radians(8.0):
                self._odom_hdg_rad = (self._odom_hdg_rad + 0.5 * err) % (2.0 * math.pi)
              else:
                self._imu_ref_hdg = self._odom_hdg_rad
          else:
            self._imu_yaw_reject_ticks += 1
            if self._imu_yaw_reject_ticks >= 5:
              self._prev_imu_yaw_rad = imu_yaw_rad
              self._imu_ref_hdg = self._odom_hdg_rad
              self._imu_yaw_reject_ticks = 0
      if abs(current_curvature) <= 0.015 and v_ego >= 2.0 and hacc_m <= 2.5:
        corr = 0.02 * wrap_rad(math.radians(heading_deg) - self._odom_hdg_rad)
        self._odom_hdg_rad = (self._odom_hdg_rad + corr) % (2.0 * math.pi)
        self._imu_ref_hdg = (self._imu_ref_hdg + corr) % (2.0 * math.pi)
      ds = max(0.0, v_ego) * dt
      self._s_cum += ds

    ge, gn = latlon_to_enu(rear_lat, rear_lon, self._origin_lat, self._origin_lon)
    if self._last_stored_xy is None or math.hypot(ge - self._last_stored_xy[0], gn - self._last_stored_xy[1]) >= 0.45 or v_ego < -0.2:
      if self._last_stored_xy is None or math.hypot(ge - self._last_stored_xy[0], gn - self._last_stored_xy[1]) >= 0.25:
        self._last_stored_xy = (ge, gn)
        self._samples.append({
          "s_cum": self._s_cum,
          "lat": rear_lat,
          "lon": rear_lon,
          "heading_deg": heading_deg,
          "v_ego": v_ego,
          "hacc_m": hacc_m,
          "odom_e": self._odom_e,
          "odom_n": self._odom_n,
          "odom_hdg_rad": self._odom_hdg_rad,
          "lane_y0_m": lane_y0_m,
          "left_edge_y5": left_edge_y5,
          "right_edge_y5": right_edge_y5,
          "left_edge_std": left_edge_std,
          "right_edge_std": right_edge_std,
          "edge_open_l": left_edge_open_delta,
          "edge_open_r": right_edge_open_delta,
          "vis_fp": list(vision_fp) if vision_fp is not None else None,
        })
        # Prune sliding ring buffer to 240 m
        min_s = self._s_cum - 240.0
        while len(self._samples) > 10 and float(self._samples[0]["s_cum"]) < min_s:
          self._samples.pop(0)

    # Corner state machine
    in_curve = abs(current_curvature) >= 0.022 and v_ego >= 0.5
    straight = abs(current_curvature) < 0.012

    if self._state == "IDLE":
      if in_curve:
        self._state = "IN_CORNER"
        self._corner_start_s = self._s_cum
        self._corner_sign = 1 if current_curvature > 0 else -1
        self._yaw_accum_deg = math.degrees(yaw_rate_rad_s) * dt
        self._arc_ticks = 1
        self._arc_lat_active_ticks = 1 if (lat_active and not driver_override) else 0
        self._arc_had_replay_actuating = bool(replay_actuating)
        self._arc_had_override = bool(driver_override or self._interruption is not None)
      elif self._interruption is not None and (self._s_cum - self._interruption.start_s_cum) >= 22.0:
        self._handle_straight_abort_interruption(t_now)

    elif self._state == "IN_CORNER":
      self._yaw_accum_deg += math.degrees(yaw_rate_rad_s) * dt
      self._arc_ticks += 1
      if lat_active and not driver_override:
        self._arc_lat_active_ticks += 1
      if replay_actuating:
        self._arc_had_replay_actuating = True
      if driver_override:
        self._arc_had_override = True

      if straight:
        if abs(self._yaw_accum_deg) >= 35.0:
          self._state = "EXITING"
          self._corner_exit_s = self._s_cum
          self._exit_dist_m = 0.0
          self._exit_stop_s = 0.0
        else:
          self._state = "IDLE"
          self._reset_corner()
      elif (self._s_cum - self._corner_start_s) > 120.0:
        self._state = "IDLE"
        self._reset_corner()

    elif self._state == "EXITING":
      self._exit_dist_m += ds
      if v_ego < 0.25:
        self._exit_stop_s += dt
      else:
        self._exit_stop_s = 0.0

      if self._exit_dist_m >= 15.0 or (self._exit_stop_s >= 2.0 and self._exit_dist_m >= 8.0):
        self._flush_corner(t_now)
      elif in_curve:
        # Rapid S-curve: flush first corner if >= 8 m tail is present, then begin second corner
        if self._exit_dist_m >= 8.0:
          self._flush_corner(t_now)
        else:
          if self._interruption is not None:
            self._handle_straight_abort_interruption(t_now)
          self._state = "IDLE"
          self._reset_corner()
        self._state = "IN_CORNER"
        self._corner_start_s = self._s_cum
        self._corner_sign = 1 if current_curvature > 0 else -1
        self._yaw_accum_deg = math.degrees(yaw_rate_rad_s) * dt
        self._arc_ticks = 1
        self._arc_lat_active_ticks = 1 if (lat_active and not driver_override) else 0
        self._arc_had_replay_actuating = bool(replay_actuating)
        self._arc_had_override = bool(driver_override or self._interruption is not None)


# =============================================================================
# On-Road HUD Pill Formatting (pure, headless-testable, zero pyray dependency)
# =============================================================================

HUD_STALE_S = 0.75

HUD_COL_REC = (240, 65, 65)
HUD_COL_SHADOW = (85, 195, 255)
HUD_COL_FOLLOW = (70, 215, 140)
HUD_COL_APPROACH = (0, 210, 255)
HUD_COL_APPROACH_CORE = (210, 250, 255)
HUD_COL_TRACK = (165, 90, 255)
HUD_COL_TRACK_CORE = (75, 255, 165)
HUD_COL_WARN = (245, 175, 50)


def is_replay_hud_visible(data: dict[str, Any] | None, now: float) -> bool:
  """Return True if a HUD snapshot JSON is fresh and should render a pill/ribbon."""
  if not isinstance(data, dict):
    return False
  t_pub = float(data.get("t", -math.inf))
  if not math.isfinite(t_pub) or (now - t_pub) > HUD_STALE_S:
    return False
  phase = str(data.get("phase", "OFF"))
  toast = str(data.get("toast", "")).strip()
  return phase != "OFF" or bool(toast)


def format_replay_pill(data: dict[str, Any]) -> tuple[str, tuple[int, int, int], bool]:
  """Format the compact on-road HUD status pill: `(label, rgb_color, show_rec_dot)`."""
  phase = str(data.get("phase", "OFF"))
  mode = str(data.get("mode", "off"))
  source_mode = str(data.get("source_mode", "route"))
  side_s = str(data.get("side", "NONE"))
  s_ch = "R" if side_s == "RIGHT" else ("L" if side_s == "LEFT" else "?")
  dist_m = float(data.get("dist_m", 0.0))
  cte_m = float(data.get("cte_m", 0.0))
  bias_m = float(data.get("bias_m", 0.0))
  lon_bias_m = float(data.get("lon_bias_m", 0.0))
  toast = str(data.get("toast", "")).strip()
  shadow_only = bool(data.get("shadow_only", False))
  avail_r_m = data.get("avail_r_m")
  avail_l_m = data.get("avail_l_m")
  pts = data.get("pts") or ()

  if phase == "RECORDING":
    km = float(data.get("rec_dist_m", 0.0)) / 1000.0
    turns = int(data.get("rec_turns", 0))
    return f"REC  {km:.2f}km  {turns}T", HUD_COL_REC, True

  if phase == "TRACKING":
    if mode == "shadow":
      return f"SHADOW {s_ch}  c{cte_m:+.1f}m", HUD_COL_SHADOW, False
    return f"TRACK {s_ch}  c{cte_m:+.1f}m", HUD_COL_TRACK_CORE, False

  if toast:
    col = HUD_COL_WARN if "SHADOW" in toast else HUD_COL_FOLLOW
    return toast, col, False

  if phase == "APPROACH":
    if mode == "shadow":
      return f"SHADOW {s_ch}  {dist_m:.0f}m  b{bias_m:+.1f} s{lon_bias_m:+.1f}", HUD_COL_SHADOW, False
    if source_mode == "bank" and shadow_only:
      return f"BANK SHADOW {s_ch}  {dist_m:.0f}m", HUD_COL_WARN, False
    if source_mode == "bank" and not pts:
      if avail_r_m is not None and avail_l_m is not None:
        return f"BANK R {float(avail_r_m):.0f}m · L {float(avail_l_m):.0f}m", HUD_COL_FOLLOW, False
      if avail_r_m is not None:
        return f"BANK R {float(avail_r_m):.0f}m", HUD_COL_FOLLOW, False
      if avail_l_m is not None:
        return f"BANK L {float(avail_l_m):.0f}m", HUD_COL_FOLLOW, False
    prefix = "BLINK" if mode == "blinker" else "REPLAY"
    return f"{prefix} {s_ch}  {dist_m:.0f}m", HUD_COL_APPROACH, False

  if phase == "FOLLOWING_ROUTE":
    if source_mode == "bank":
      bank_turns = int(data.get("bank_turns", 0))
      tag = "SHADOW" if mode == "shadow" else "BANK"
      if bank_turns > 0:
        return f"{tag}  {bank_turns}T READY", HUD_COL_FOLLOW, False
      return f"{tag}  LEARNING", HUD_COL_FOLLOW, False
    tag = "SHADOW" if mode == "shadow" else "REPLAY"
    return f"{tag}  ON ROUTE", HUD_COL_FOLLOW, False

  if phase == "DONE":
    return f"REPLAY {s_ch}  DONE", HUD_COL_FOLLOW, False
  if phase == "YIELDED":
    return f"REPLAY {s_ch}  MANUAL", HUD_COL_WARN, False

  tag = "SHADOW" if mode == "shadow" else "REPLAY"
  return f"{tag}  OFF ROUTE", HUD_COL_WARN, False


