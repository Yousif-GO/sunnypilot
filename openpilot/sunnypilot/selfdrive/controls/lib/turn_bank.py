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
      n = len(d["pts_e"])
      if n < 8:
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
      return cls(
        version=int(d.get("version", 1)),
        turn_uid=str(d["turn_uid"]),
        cell_key=str(d.get("cell_key") or cell_key_for_latlon(lat, lon)),
        side=int(d["side"]),
        desire=str(d["desire"]),
        anchor_lat=lat,
        anchor_lon=lon,
        in_heading_deg=float(d["in_heading_deg"]),
        out_heading_deg=float(d["out_heading_deg"]),
        delta_heading_deg=float(d["delta_heading_deg"]),
        s_entry_local=float(d["s_entry_local"]),
        s_exit_local=float(d["s_exit_local"]),
        pts_e=tuple(float(x) for x in d["pts_e"]),
        pts_n=tuple(float(x) for x in d["pts_n"]),
        pts_s=tuple(float(x) for x in d["pts_s"]),
        pts_theta_rad=tuple(float(x) for x in d["pts_theta_rad"]),
        pts_kappa=tuple(float(x) for x in d["pts_kappa"]),
        pts_v_ms=tuple(float(x) for x in d["pts_v_ms"]),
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
    hdg_b = int(round((float(turn.in_heading_deg) % 360.0) / 15.0)) * 15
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
  """Spatial-grid sharded local turn submap bank with cross-process flock safety."""

  def __init__(self, bank_dir: Path = DEFAULT_TURN_BANK_DIR, routes_dir: Path | None = None) -> None:
    self.bank_dir = Path(bank_dir)
    self.index_path = self.bank_dir / "index.json"
    self.lock_path = self.bank_dir / ".bank.lock"
    self._routes_dir = Path(routes_dir) if routes_dir is not None else None
    self._index_sig: tuple[int, int] | None = None
    self._generation: int = 0
    self._last_updated_uid: str = ""
    self._meta_by_uid: dict[str, BankTurnMeta] = {}
    self._cell_cache: OrderedDict[str, dict[str, BankTurn]] = OrderedDict()

    if self._routes_dir is not None and not self.index_path.exists() and self._routes_dir.exists():
      self._auto_migrate_routes(self._routes_dir)
    self.sync_from_disk(force=True)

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
      return
    try:
      raw = json.loads(self.index_path.read_text(encoding="utf-8"))
      if not isinstance(raw, dict):
        return
      self._generation = int(raw.get("generation", 0))
      self._last_updated_uid = str(raw.get("last_updated_turn_uid", ""))
      for td in raw.get("turns", ()):
        meta = BankTurnMeta.from_dict(td)
        if meta is not None:
          self._meta_by_uid[meta.turn_uid] = meta
    except Exception:
      self._meta_by_uid.clear()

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
      self._index_sig = (st.st_mtime_ns, st.st_size)
    except Exception:
      self._index_sig = None

  def sync_from_disk(self, *, force: bool = False) -> bool:
    """Reload index & invalidate LRU cache if another process mutated index.json."""
    try:
      if not self.index_path.exists():
        if force or self._index_sig is not None:
          self._index_sig = None
          self._meta_by_uid.clear()
          self._cell_cache.clear()
          self._last_updated_uid = ""
          self._generation = 0
          return True
        return False
      st = self.index_path.stat()
      sig = (st.st_mtime_ns, st.st_size)
      if not force and sig == self._index_sig:
        return False
      self._index_sig = sig
      self._load_index_unlocked()
      self._cell_cache.clear()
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
    return turns

  def _save_cell_unlocked(self, cell_key: str, turns: dict[str, BankTurn]) -> None:
    p = self.bank_dir / f"{cell_key}.json"
    if not turns:
      if p.exists():
        p.unlink()
      self._cell_cache.pop(cell_key, None)
      return
    _atomic_write_json(p, {"version": 1, "cell_key": cell_key, "turns": [t.to_dict() for t in turns.values()]})
    self._cell_cache[cell_key] = dict(turns)
    self._cell_cache.move_to_end(cell_key)

  def _neighbor_cell_keys(self, lat: float, lon: float) -> list[str]:
    cx, cy = cell_coords_for_latlon(lat, lon)
    return [f"cell_{cx + dx}_{cy + dy}" for dx in (-1, 0, 1) for dy in (-1, 0, 1)]

  def stats(self) -> dict[str, Any]:
    self.sync_from_disk()
    cells = {m.cell_key for m in self._meta_by_uid.values()}
    has_rollback = False
    if self._last_updated_uid and self._last_updated_uid in self._meta_by_uid:
      has_rollback = self._meta_by_uid[self._last_updated_uid].has_backup
    return {
      "turns": len(self._meta_by_uid),
      "cells": len(cells),
      "generation": self._generation,
      "last_updated_turn_uid": self._last_updated_uid,
      "can_rollback": has_rollback,
    }

  def get_turn(self, turn_uid: str) -> BankTurn | None:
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
    with self._file_lock():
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
          return None, "rejected_hacc"
        ck = cell_key_for_latlon(cand.anchor_lat, cand.anchor_lon)
        uid = cand.turn_uid
        if uid in self._meta_by_uid:
          uid = f"{uid}_{len(self._meta_by_uid)}"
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
    with self._file_lock():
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
    with self._file_lock():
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
    with self._file_lock():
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
    with self._file_lock():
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
    """Query 3x3 cells around ego; returns ((right_turn, dist_m, lat_m), (left_turn, dist_m, lat_m)).

    Strictly prefers `trust_state == "ready"` over `"shadow_only"` per side so a downgraded turn
    never masks a healthy ready turn further ahead.
    """
    self.sync_from_disk()
    excl = exclude_uids or set()
    best_r_ready: tuple[BankTurn, float, float] | None = None
    best_l_ready: tuple[BankTurn, float, float] | None = None
    best_r_shadow: tuple[BankTurn, float, float] | None = None
    best_l_shadow: tuple[BankTurn, float, float] | None = None

    for ck in self._neighbor_cell_keys(lat, lon):
      cell_turns = self._load_cell_unlocked(ck)
      for turn in cell_turns.values():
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
