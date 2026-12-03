"""World-Frame Map-Based Intersection Trajectory Generator & Zero-Confirmation Tracker (v2).

Replaces open-loop dead-reckoning and confirmation gestures with a direct, transparent
map-based architecture for lateral-only MADS driving (driver owns throttle & brake):
  1. Given a topological `IntersectionMatch` (incoming + outgoing OSM polylines) and
     optional `CalibratedIntersection` from repeated-route learning, draws a dense
     0.25 m world-ENU trajectory `(E, N, theta_ref, kappa_ref, s)`.
  2. Cancels OSM/GPS lateral digitization offsets online during straight approach
     (comparing vehicle pose to OSM incoming lane), or uses exact sub-30 cm calibrated
     ENU geometry on repeated routes.
  3. Zero confirmation required:
     - Blinker ON + real mapped intersection ahead (v <= 28 km/h) -> `APPROACH`:
       holds clean straight lane-keep (blocking early modelV2 dives) while displaying
       the exact drawn path on the comma four screen.
     - Automatically transitions to `TRACKING` as soon as rear axle reaches `s_entry`
       (v <= 25.5 km/h, blindspot clear, driver not overriding).
     - Tracks the world-ENU trajectory at 100 Hz via Feedforward curvature + Pure-Pursuit
       + Stanley heading/cross-track feedback (zero open-loop yaw drift, zero
       `vision_obstacle_evasion` self-aborts, smooth full-stop hold).
     - Blends smoothly back to `modelV2` on exit (`DONE`), stays 100% passive (`IDLE`)
       when no mapped intersection exists in the blinker direction (normal lane changes).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
import os
from pathlib import Path

MAP_TURN_HUD_PATH = Path("/dev/shm/map_turn_hud.json")


def write_map_turn_hud_snapshot(payload: dict, path: Path = MAP_TURN_HUD_PATH) -> None:
  """Atomic non-blocking RAM write (~0.04 ms on /dev/shm) with zero UI/GPU imports."""
  try:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)
  except Exception:
    pass

from openpilot.sunnypilot.selfdrive.controls.lib.intersection_calibrator import CalibratedIntersection
from openpilot.sunnypilot.selfdrive.controls.lib.map_road_graph import (
  IntersectionMatch,
  bearing_rad_enu,
  latlon_to_enu,
  wrap_deg,
  wrap_rad,
)


class MapTurnSide(Enum):
  NONE = 0
  RIGHT = 1    # +curvature, +yaw_rate, -steeringAngleDeg, opposite torque is + (left)
  LEFT = -1    # -curvature, -yaw_rate, +steeringAngleDeg, opposite torque is - (right)


class MapTurnPhase(Enum):
  IDLE = 0
  APPROACH = 1
  TRACKING = 2
  DONE = 3
  YIELDED = 4


def _clamp(v: float, lo: float, hi: float) -> float:
  return max(lo, min(hi, v))


@dataclass(frozen=True)
class MapTurnConfig:
  enabled: bool = True
  gps_to_rear_axle_m: float = 1.85       # comma four windshield GNSS sits 1.85 m ahead of Tesla rear axle

  # Activation & speed bounds (zero confirmation: blinker ON at mapped intersection)
  v_approach_max_ms: float = 8.0         # 28.8 km/h max speed to preview/arm APPROACH
  v_track_entry_max_ms: float = 7.1      # 25.5 km/h max speed to begin TRACKING into corner
  v_track_abort_ms: float = 9.0          # 32.4 km/h speed runaway yield
  v_standstill_ms: float = 0.40          # 1.4 km/h full-stop hold threshold
  max_approach_arm_curv: float = 0.025   # ~54 deg wheel; allow arming slightly into gentle curves

  # Fresh OSM intersection geometry (when not yet route-calibrated)
  osm_right_radius_m: float = 10.0       # Muscat swept near-side right turn clearing inner curb
  osm_left_radius_m: float = 8.4         # Residential far-side box-pivot left turn clearing oncoming lane
  osm_left_boulevard_radius_m: float = 13.0  # Wide boulevard/collector left turn (e.g. tertiary/divided roads)
  osm_min_setback_m: float = 4.2
  osm_right_entry_lead_m: float = 2.0    # begin TRACKING 2.0 m before Bezier tangent (smooth ramp-in)
  osm_left_entry_lead_m: float = 1.6     # compensate 0.30 s EPAS lag so box-pivot starts right at P0
  cal_entry_lead_m: float = 1.6          # calibrated path entry pre-lead (m)
  max_approach_lat_bias_m: float = 9.0   # cancels up to +/-9.0 m OSM/wide-boulevard offset (e.g. 334938205)
  max_cal_fine_trim_m: float = 0.75      # small live trim allowed on top of route-calibrated path
  approach_traj_rebuild_s: float = 0.50  # min interval (s) between APPROACH trajectory rebuilds (<= 2 Hz!)
  approach_bias_rebuild_m: float = 0.25  # rebuild cached APPROACH trajectory only if bias shifts >= 0.25 m
  hud_update_period_s: float = 0.10      # compute ego-projected HUD points at 10 Hz instead of 100 Hz

  # Straight approach lane-keep guard (prevents modelV2 diving early before s_entry)
  approach_max_opp_curv: float = 0.005
  approach_left_max_inward_curv: float = 0.006   # ~13 deg max inward before left box entry
  approach_right_max_inward_curv: float = 0.010  # ~22 deg max inward before right corner
  approach_hijack_curv: float = 0.028            # >60 deg early modelV2 dive -> hold 0.0 straight

  # Closed-loop Stanley + Pure-Pursuit + Feedforward tracker
  steer_gain_ff_comp: float = 1.10       # compensate empirical ~1.12x Tesla steering curvature gain on FF
  ff_weight: float = 0.50                # feedforward share vs geometric Pure-Pursuit
  ff_preview_m: float = 1.4              # feedforward curvature preview ahead of rear axle (m)
  pp_min_lookahead_m: float = 3.0        # Pure-Pursuit min lookahead (m)
  pp_max_lookahead_m: float = 5.4        # Pure-Pursuit max lookahead (m)
  pp_lookahead_gain_s: float = 0.22      # speed-proportional lookahead (s)
  stanley_k_theta: float = 0.065         # heading-error feedback gain (1/m per rad)
  stanley_k_cte: float = 0.022           # cross-track error feedback gain (1/m per m)
  max_kappa_right: float = 0.135         # 1/m (~293 deg cmd / ~330 deg actual)
  max_kappa_left: float = 0.142          # 1/m (~308 deg cmd / ~348 deg actual -> inside 360 deg rack)
  max_lat_accel_ms2: float = 3.0         # 0.305 g lateral accel cap (prevents wide overshoot at 18-22 km/h)
  entry_slew_rate: float = 0.22          # 1/m/s crisp turn-in (bounded below by Tesla 200 deg/s rate cap)
  unwind_slew_rate: float = 0.18         # 1/m/s smooth exit unwind

  # Exit vision handoff & completion
  exit_blend_start_deg: float = 20.0     # start blending trajectory -> modelV2 when <= 20 deg to exit heading
  exit_blend_end_deg: float = 4.0        # 100% modelV2 by <= 4 deg
  done_heading_deg: float = 8.0          # mark DONE when aligned <= 8 deg past s_exit - 1.5 m
  done_s_overshoot_m: float = 4.5        # or guaranteed DONE by s_exit + 4.5 m
  max_tracking_time_s: float = 30.0
  max_offpath_m: float = 6.5             # safety abort if car diverges > 6.5 m from drawn trajectory

  # Vision roadEdges inner curb clearance guard
  curb_guard_max_std_m: float = 1.30
  curb_guard_engage_m: float = 2.15
  curb_guard_margin_m: float = 1.15      # Model Y half-width (0.96 m) + 0.19 m margin

  # Human override (instant passive yield without dropping MADS)
  opp_yield_instant_nm: float = 2.50
  opp_yield_pressed_nm: float = 0.85
  opp_yield_pressed_s: float = 0.10
  opp_yield_torque_nm: float = 1.40
  opp_yield_s: float = 0.14
  same_yield_instant_nm: float = 2.80
  same_yield_pressed_nm: float = 1.90
  same_yield_pressed_s: float = 0.15
  approach_yield_pressed_nm: float = 1.20
  approach_yield_pressed_s: float = 0.18
  approach_recover_s: float = 0.35
  approach_recover_torque_nm: float = 0.40
  hazards_debounce_s: float = 0.25
  max_dt_s: float = 0.20


@dataclass(frozen=True)
class IntersectionTrajectory:
  key: str
  side: MapTurnSide
  j_lat: float
  j_lon: float
  in_heading_deg: float
  out_heading_deg: float
  turn_angle_deg: float
  calibrated: bool
  cal_count: int
  applied_lat_bias_m: float
  # Dense uniform 0.25 m ENU arrays anchored at (j_lat, j_lon)
  pts_e: tuple[float, ...]
  pts_n: tuple[float, ...]
  pts_s: tuple[float, ...]
  pts_theta_rad: tuple[float, ...]    # compass bearing rad (0=N, +pi/2=E)
  pts_kappa: tuple[float, ...]        # signed curvature 1/m (+right, -left)
  s_entry: float                      # arc-length where TRACKING begins
  s_exit: float                       # arc-length where corner fillet ends

  def closest_index(self, ego_e: float, ego_n: float, start_idx: int = 0, window: int = 80) -> int:
    n = len(self.pts_e)
    lo = max(0, start_idx - 6)
    hi = min(n, start_idx + window) if start_idx > 0 else n
    best_i = lo
    best_d2 = 1e18
    for i in range(lo, hi):
      de = self.pts_e[i] - ego_e
      dn = self.pts_n[i] - ego_n
      d2 = de * de + dn * dn
      if d2 < best_d2:
        best_d2 = d2
        best_i = i
    return best_i

  def point_at_s(self, target_s: float) -> tuple[float, float, float, float]:
    """Return interpolated (E, N, theta_rad, kappa) at arc-length `target_s`."""
    s_arr = self.pts_s
    n = len(s_arr)
    if target_s <= s_arr[0]:
      return self.pts_e[0], self.pts_n[0], self.pts_theta_rad[0], self.pts_kappa[0]
    if target_s >= s_arr[-1]:
      return self.pts_e[-1], self.pts_n[-1], self.pts_theta_rad[-1], self.pts_kappa[-1]
    lo, hi = 0, n - 1
    while lo + 1 < hi:
      mid = (lo + hi) // 2
      if s_arr[mid] <= target_s:
        lo = mid
      else:
        hi = mid
    ds = s_arr[hi] - s_arr[lo]
    f = 0.0 if ds < 1e-6 else _clamp((target_s - s_arr[lo]) / ds, 0.0, 1.0)
    e = self.pts_e[lo] + f * (self.pts_e[hi] - self.pts_e[lo])
    nn = self.pts_n[lo] + f * (self.pts_n[hi] - self.pts_n[lo])
    th = (self.pts_theta_rad[lo] + f * wrap_rad(self.pts_theta_rad[hi] - self.pts_theta_rad[lo])) % (2.0 * math.pi)
    k = self.pts_kappa[lo] + f * (self.pts_kappa[hi] - self.pts_kappa[lo])
    return e, nn, th, k

  def to_ego_points(
    self,
    ego_e: float,
    ego_n: float,
    ego_hdg_rad: float,
    *,
    start_idx: int = 0,
    max_ahead_m: float = 55.0,
    step_pts: int = 4,
    camera_fwd_offset_m: float = 1.85,
  ) -> list[tuple[float, float]]:
    """Project upcoming trajectory into ego camera frame (x_fwd, y_right) for on-screen HUD."""
    sh, ch = math.sin(ego_hdg_rad), math.cos(ego_hdg_rad)
    # Camera sits +camera_fwd_offset_m ahead of rear axle along ego heading
    cam_e = ego_e + camera_fwd_offset_m * sh
    cam_n = ego_n + camera_fwd_offset_m * ch
    s0 = self.pts_s[min(start_idx, len(self.pts_s) - 1)]
    out: list[tuple[float, float]] = []
    n = len(self.pts_e)
    idx = max(0, start_idx)
    while idx < n:
      if self.pts_s[idx] - s0 > max_ahead_m:
        break
      de = self.pts_e[idx] - cam_e
      dn = self.pts_n[idx] - cam_n
      x_fwd = de * sh + dn * ch
      y_right = de * ch - dn * sh
      if x_fwd >= 0.5:
        out.append((round(x_fwd, 2), round(y_right, 2)))
      idx += step_pts
    return out


def _offset_polyline_right(pts: list[tuple[float, float]], offset_m: float) -> list[tuple[float, float]]:
  """Shift a polyline laterally to its RIGHT by `offset_m` (Oman right-hand traffic)."""
  n = len(pts)
  if n < 2 or abs(offset_m) < 1e-4:
    return list(pts)
  out: list[tuple[float, float]] = []
  for i in range(n):
    if i == 0:
      de, dn = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
    elif i == n - 1:
      de, dn = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
    else:
      de, dn = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
    L = math.hypot(de, dn)
    if L < 1e-5:
      out.append(pts[i])
      continue
    # Forward unit (de/L, dn/L); rightward unit in ENU is (dn/L, -de/L)
    re, rn = dn / L, -de / L
    out.append((pts[i][0] + offset_m * re, pts[i][1] + offset_m * rn))
  return out


def _resample_uniform_enu(pts: list[tuple[float, float]], step_m: float = 0.25) -> tuple[
  tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]
]:
  """Resample ENU polyline at uniform `step_m`, returning (E, N, s, theta_rad, kappa)."""
  # Deduplicate tiny segments
  clean: list[tuple[float, float]] = [pts[0]]
  for p in pts[1:]:
    if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) >= 0.05:
      clean.append(p)
  if len(clean) < 2:
    clean.append((clean[0][0], clean[0][1] + 1.0))

  s_raw = [0.0]
  for i in range(1, len(clean)):
    s_raw.append(s_raw[-1] + math.hypot(clean[i][0] - clean[i - 1][0], clean[i][1] - clean[i - 1][1]))
  total = s_raw[-1]
  n_out = max(4, int(round(total / step_m)) + 1)

  es: list[float] = []
  ns: list[float] = []
  ss: list[float] = []
  j = 0
  for k in range(n_out):
    ts = min(total, k * (total / (n_out - 1)))
    while j + 1 < len(s_raw) - 1 and s_raw[j + 1] < ts:
      j += 1
    ds = s_raw[j + 1] - s_raw[j]
    f = 0.0 if ds < 1e-6 else _clamp((ts - s_raw[j]) / ds, 0.0, 1.0)
    es.append(clean[j][0] + f * (clean[j + 1][0] - clean[j][0]))
    ns.append(clean[j][1] + f * (clean[j + 1][1] - clean[j][1]))
    ss.append(ts)

  # Compute central-difference compass headings
  thetas: list[float] = []
  for i in range(n_out):
    i0 = max(0, i - 1)
    i1 = min(n_out - 1, i + 1)
    thetas.append(bearing_rad_enu(es[i1] - es[i0], ns[i1] - ns[i0]))

  # Compute smoothed signed curvature (+right, -left) over 1.0 m span (+/-2 samples @ 0.25m)
  kappas_raw: list[float] = []
  span = 2
  for i in range(n_out):
    i0 = max(0, i - span)
    i1 = min(n_out - 1, i + span)
    ds = ss[i1] - ss[i0]
    if ds < 1e-3:
      kappas_raw.append(0.0)
    else:
      kappas_raw.append(wrap_rad(thetas[i1] - thetas[i0]) / ds)

  # 3-tap binomial smooth on curvature for silky feedforward
  kappas = list(kappas_raw)
  for _ in range(2):
    nxt = [kappas[0]]
    for i in range(1, n_out - 1):
      nxt.append(0.25 * kappas[i - 1] + 0.50 * kappas[i] + 0.25 * kappas[i + 1])
    nxt.append(kappas[-1])
    kappas = nxt

  return tuple(es), tuple(ns), tuple(ss), tuple(thetas), tuple(kappas)


def _trim_polyline_after(pts: list[tuple[float, float]], target_e: float, target_n: float,
                         out_ue: float, out_un: float) -> list[tuple[float, float]]:
  """Keep only outgoing polyline points strictly ahead of `(target_e, target_n)` along `(out_ue, out_un)`."""
  kept: list[tuple[float, float]] = []
  for pe, pn in pts:
    proj = (pe - target_e) * out_ue + (pn - target_n) * out_un
    if proj > 1.5:
      kept.append((pe, pn))
  return kept


def _trim_polyline_before(pts: list[tuple[float, float]], target_e: float, target_n: float,
                          in_ue: float, in_un: float) -> list[tuple[float, float]]:
  """Keep only incoming polyline points strictly behind `(target_e, target_n)` along `(in_ue, in_un)`."""
  kept: list[tuple[float, float]] = []
  for pe, pn in pts:
    proj = (pe - target_e) * in_ue + (pn - target_n) * in_un
    if proj < -1.5:
      kept.append((pe, pn))
  return kept


def build_intersection_trajectory(
  match: IntersectionMatch,
  cal: CalibratedIntersection | None = None,
  *,
  approach_lat_bias_m: float = 0.0,
  cfg: MapTurnConfig | None = None,
) -> IntersectionTrajectory | None:
  """Draw the precise world-ENU trajectory for an intersection (calibrated or fresh OSM)."""
  c = cfg if cfg is not None else MapTurnConfig()
  side = MapTurnSide.RIGHT if match.side == 1 else (MapTurnSide.LEFT if match.side == -1 else MapTurnSide.NONE)
  if side == MapTurnSide.NONE:
    return None

  in_rad = math.radians(match.in_heading_deg)
  out_rad = math.radians(match.out_heading_deg)
  in_ue, in_un = math.sin(in_rad), math.cos(in_rad)
  out_ue, out_un = math.sin(out_rad), math.cos(out_rad)

  # Mode A: Route-Calibrated Intersection (sub-30 cm repeatable precision)
  if cal is not None and len(cal.path_enu) >= 20:
    # Allow a tiny bounded live lateral trim (+/-0.75 m) along incoming normal for day-to-day GPS drift
    trim = _clamp(approach_lat_bias_m, -c.max_cal_fine_trim_m, c.max_cal_fine_trim_m)
    in_re, in_rn = math.cos(in_rad), -math.sin(in_rad)
    core = [(e + trim * in_re, n + trim * in_rn) for e, n in cal.path_enu]

    # Extend incoming tail backward smoothly to 45 m before start so HUD draws continuously during approach
    e0, n0 = core[0]
    e1, n1 = core[min(4, len(core) - 1)]
    L_in = math.hypot(e1 - e0, n1 - n0)
    ue0, un0 = ((e1 - e0) / L_in, (n1 - n0) / L_in) if L_in > 0.5 else (in_ue, in_un)
    pre_tail = [(e0 - d * ue0, n0 - d * un0) for d in (45.0, 30.0, 15.0, 5.0)]

    # Extend outgoing tail smoothly to +30 m along calibrated exit tangent
    ea, na = core[max(0, len(core) - 5)]
    eb, nb = core[-1]
    L_out = math.hypot(eb - ea, nb - na)
    ue1, un1 = ((eb - ea) / L_out, (nb - na) / L_out) if L_out > 0.5 else (out_ue, out_un)
    post_tail = [(eb + d * ue1, nb + d * un1) for d in (5.0, 15.0, 30.0)]

    pts_e, pts_n, pts_s, pts_th, pts_k = _resample_uniform_enu(pre_tail + core + post_tail, 0.25)

    # Identify exact calibrated turn arc start/end where |kappa| >= 0.018 1/m
    s_val = float(side.value)
    arc_indices = [i for i, k in enumerate(pts_k) if s_val * k >= 0.018]
    if arc_indices:
      s_entry = max(0.0, pts_s[arc_indices[0]] - c.cal_entry_lead_m)
      s_exit = pts_s[arc_indices[-1]]
    else:
      mid_s = 0.5 * pts_s[-1]
      s_entry, s_exit = max(0.0, mid_s - 8.0), min(pts_s[-1], mid_s + 8.0)

    return IntersectionTrajectory(
      key=match.intersection_key,
      side=side,
      j_lat=match.j_lat,
      j_lon=match.j_lon,
      in_heading_deg=match.in_heading_deg,
      out_heading_deg=match.out_heading_deg,
      turn_angle_deg=match.turn_angle_deg,
      calibrated=True,
      cal_count=cal.count,
      applied_lat_bias_m=trim,
      pts_e=pts_e,
      pts_n=pts_n,
      pts_s=pts_s,
      pts_theta_rad=pts_th,
      pts_kappa=pts_k,
      s_entry=s_entry,
      s_exit=s_exit,
    )

  # Mode B: Fresh Unvisited OSM Intersection + Online Vision Lateral Bias Cancellation
  lat_bias = _clamp(approach_lat_bias_m, -c.max_approach_lat_bias_m, c.max_approach_lat_bias_m)
  in_off_eff = match.in_lane_offset_m + lat_bias
  out_off_eff = match.out_lane_offset_m

  in_lane = _offset_polyline_right(list(match.in_pts_enu), in_off_eff)
  out_lane = _offset_polyline_right(list(match.out_pts_enu), out_off_eff)

  # Solve exact ray-ray intersection apex A between shifted incoming right-lane & outgoing right-lane
  # Incoming ray passes through (in_re * in_off_eff, in_rn * in_off_eff) with dir (in_ue, in_un)
  # Outgoing ray passes through (out_re * out_off_eff, out_rn * out_off_eff) with dir (out_ue, out_un)
  in_re, in_rn = math.cos(in_rad), -math.sin(in_rad)
  out_re, out_rn = math.cos(out_rad), -math.sin(out_rad)
  p1e, p1n = in_off_eff * in_re, in_off_eff * in_rn
  p2e, p2n = out_off_eff * out_re, out_off_eff * out_rn

  det = in_ue * (-out_un) - in_un * (-out_ue)
  if abs(det) < 0.15:
    return None
  rhs_e, rhs_n = p2e - p1e, p2n - p1n
  t_in = (rhs_e * (-out_un) - rhs_n * (-out_ue)) / det
  apex_e = p1e + t_in * in_ue
  apex_n = p1n + t_in * in_un

  alpha = _clamp(abs(math.radians(match.turn_angle_deg)), math.radians(38.0), math.radians(135.0))
  wide_road_classes = ("tertiary", "secondary", "primary", "trunk", "tertiaryLink", "secondaryLink", "primaryLink")
  is_boulevard = (
    match.in_highway_class in wide_road_classes
    or match.out_highway_class in wide_road_classes
    or abs(lat_bias) >= 4.0
  )
  if side == MapTurnSide.RIGHT:
    r_nom = c.osm_right_radius_m
  else:
    r_nom = c.osm_left_boulevard_radius_m if is_boulevard else c.osm_left_radius_m
  d_nom = max(c.osm_min_setback_m, r_nom * math.tan(0.5 * alpha))

  p0e, p0n = apex_e - d_nom * in_ue, apex_n - d_nom * in_un
  p3e, p3n = apex_e + d_nom * out_ue, apex_n + d_nom * out_un
  k_bez = 0.5523
  p1_be, p1_bn = p0e + k_bez * (apex_e - p0e), p0n + k_bez * (apex_n - p0n)
  p2_be, p2_bn = p3e + k_bez * (apex_e - p3e), p3n + k_bez * (apex_n - p3n)

  # Build stitched ENU polyline: extended approach -> incoming lane -> C2 Bezier -> real outgoing OSM lane
  pre_pts = _trim_polyline_before(in_lane, p0e, p0n, in_ue, in_un)
  if not pre_pts:
    pre_pts = [(p0e - d * in_ue, p0n - d * in_un) for d in (50.0, 30.0, 15.0, 5.0)]
  else:
    # Ensure incoming tail reaches at least 45 m behind p0 for continuous HUD + early approach
    tail_dist = math.hypot(p0e - pre_pts[0][0], p0n - pre_pts[0][1])
    if tail_dist < 45.0:
      pre_pts = [(p0e - 50.0 * in_ue, p0n - 50.0 * in_un)] + pre_pts

  bez_pts: list[tuple[float, float]] = []
  n_bez = 40
  for i in range(n_bez + 1):
    t = i / n_bez
    u = 1.0 - t
    be = (u ** 3) * p0e + 3.0 * (u ** 2) * t * p1_be + 3.0 * u * (t ** 2) * p2_be + (t ** 3) * p3e
    bn = (u ** 3) * p0n + 3.0 * (u ** 2) * t * p1_bn + 3.0 * u * (t ** 2) * p2_bn + (t ** 3) * p3n
    bez_pts.append((be, bn))

  post_pts = _trim_polyline_after(out_lane, p3e, p3n, out_ue, out_un)
  if not post_pts:
    post_pts = [(p3e + d * out_ue, p3n + d * out_un) for d in (5.0, 15.0, 30.0)]
  else:
    last_e, last_n = post_pts[-1]
    if math.hypot(last_e - p3e, last_n - p3n) < 25.0:
      post_pts.append((last_e + 20.0 * out_ue, last_n + 20.0 * out_un))

  raw_full = pre_pts + bez_pts + post_pts
  pts_e, pts_n, pts_s, pts_th, pts_k = _resample_uniform_enu(raw_full, 0.25)

  # Exact s_entry and s_exit corresponding to Bezier P0 and P3
  idx_p0 = min(range(len(pts_e)), key=lambda i: (pts_e[i] - p0e) ** 2 + (pts_n[i] - p0n) ** 2)
  idx_p3 = min(range(len(pts_e)), key=lambda i: (pts_e[i] - p3e) ** 2 + (pts_n[i] - p3n) ** 2)
  entry_lead = c.osm_right_entry_lead_m if side == MapTurnSide.RIGHT else c.osm_left_entry_lead_m
  s_entry = max(0.0, pts_s[idx_p0] - entry_lead)
  s_exit = max(s_entry + 4.0, pts_s[idx_p3])

  return IntersectionTrajectory(
    key=match.intersection_key,
    side=side,
    j_lat=match.j_lat,
    j_lon=match.j_lon,
    in_heading_deg=match.in_heading_deg,
    out_heading_deg=match.out_heading_deg,
    turn_angle_deg=match.turn_angle_deg,
    calibrated=False,
    cal_count=0,
    applied_lat_bias_m=lat_bias,
    pts_e=pts_e,
    pts_n=pts_n,
    pts_s=pts_s,
    pts_theta_rad=pts_th,
    pts_kappa=pts_k,
    s_entry=s_entry,
    s_exit=s_exit,
  )


@dataclass(frozen=True)
class MapTurnObservation:
  dt: float
  enabled: bool
  lat_ready: bool
  v_ego: float
  yaw_rate_rad_s: float             # +right, -left
  current_curvature: float          # +right, -left
  left_blinker: bool
  right_blinker: bool
  left_blindspot: bool
  right_blindspot: bool
  steering_pressed: bool
  steering_torque: float            # Nm (+left, -right)
  model_curvature: float
  model_valid: bool
  # Live fused rear-axle world pose (20 Hz gpsLocationSP propagated at 100 Hz by IMU + vEgo)
  rear_lat: float
  rear_lon: float
  heading_deg: float
  pose_valid: bool
  # Map intersection match & optional route calibration for active blinker direction
  intersection_match: IntersectionMatch | None = None
  calibration: CalibratedIntersection | None = None
  # Vision curb clearance & lane-centering signals
  left_road_edge_y5: float = -10.0
  right_road_edge_y5: float = 10.0
  left_road_edge_std: float = 10.0
  right_road_edge_std: float = 10.0
  vision_lane_center_y0: float = 0.0   # modelV2 lane center offset (+right) at x=0 for bias sync


@dataclass(frozen=True)
class MapTurnCommand:
  override_active: bool
  hold_blinker_lat: bool
  desired_curvature: float
  phase: MapTurnPhase
  side: MapTurnSide
  reason: str
  dist_to_entry_m: float = 0.0
  cte_m: float = 0.0
  heading_err_deg: float = 0.0
  calibrated: bool = False
  cal_count: int = 0
  intersection_key: str = ""
  hud_ego_pts: tuple[tuple[float, float], ...] = ()
  # Backward-compatible logging fields matching TurnConfirmCommand
  total_yaw_deg: float = 0.0
  step_index: int = 0


class MapTurnController:
  """Zero-confirmation 4-state map-based intersection trajectory tracker."""

  def __init__(self, cfg: MapTurnConfig | None = None) -> None:
    self.cfg = cfg if cfg is not None else MapTurnConfig()
    self.reset()

  def reset(self) -> None:
    self.phase = MapTurnPhase.IDLE
    self.side = MapTurnSide.NONE
    self._reason = "idle"
    self._active_traj: IntersectionTrajectory | None = None
    self._path_idx = 0
    self._last_cmd_curv = 0.0
    self._tracking_time_s = 0.0
    self._total_yaw_deg = 0.0
    self._approach_bias_m = 0.0
    self._approach_bias_init = False
    self._approach_bias_key = ""
    self._approach_rebuild_s = 0.0
    self._hud_pts_s = 0.0
    self._hazards_s = 0.0
    self._opp_pressed_s = 0.0
    self._opp_torque_s = 0.0
    self._same_pressed_s = 0.0
    self._approach_pressed_s = 0.0
    self._approach_recover_s = 0.0
    self._yielded_in_approach = False
    self._last_hud_pts: tuple[tuple[float, float], ...] = ()

  def _cmd(
    self,
    obs: MapTurnObservation,
    *,
    override_active: bool,
    hold_blinker_lat: bool,
    desired_curvature: float,
    reason: str,
    dist_to_entry_m: float = 0.0,
    cte_m: float = 0.0,
    heading_err_deg: float = 0.0,
    hud_pts: tuple[tuple[float, float], ...] = (),
  ) -> MapTurnCommand:
    self._reason = reason
    if not math.isfinite(desired_curvature):
      desired_curvature = 0.0
      override_active = False
      hold_blinker_lat = False
    traj = self._active_traj
    return MapTurnCommand(
      override_active=override_active,
      hold_blinker_lat=hold_blinker_lat,
      desired_curvature=desired_curvature,
      phase=self.phase,
      side=self.side,
      reason=reason,
      dist_to_entry_m=dist_to_entry_m,
      cte_m=cte_m,
      heading_err_deg=heading_err_deg,
      calibrated=bool(traj.calibrated) if traj is not None else False,
      cal_count=int(traj.cal_count) if traj is not None else 0,
      intersection_key=traj.key if traj is not None else "",
      hud_ego_pts=hud_pts,
      total_yaw_deg=self._total_yaw_deg,
      step_index=1 if self.phase == MapTurnPhase.TRACKING else 0,
    )

  def _yield(self, obs: MapTurnObservation, reason: str, *, from_approach: bool = False) -> MapTurnCommand:
    self.phase = MapTurnPhase.YIELDED
    self._yielded_in_approach = from_approach
    self._opp_pressed_s = 0.0
    self._opp_torque_s = 0.0
    self._same_pressed_s = 0.0
    self._approach_pressed_s = 0.0
    self._approach_recover_s = 0.0
    mc = obs.model_curvature if math.isfinite(obs.model_curvature) else 0.0
    return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason=reason)

  def _blinker_side(self, obs: MapTurnObservation) -> tuple[MapTurnSide, bool]:
    if obs.left_blinker and obs.right_blinker:
      return MapTurnSide.NONE, True
    if obs.right_blinker:
      return MapTurnSide.RIGHT, False
    if obs.left_blinker:
      return MapTurnSide.LEFT, False
    return MapTurnSide.NONE, False

  def _target_blindspot(self, obs: MapTurnObservation, side: MapTurnSide) -> bool:
    if side == MapTurnSide.RIGHT:
      return obs.right_blindspot
    if side == MapTurnSide.LEFT:
      return obs.left_blindspot
    return False

  def _inputs_valid(self, obs: MapTurnObservation) -> bool:
    if not (math.isfinite(obs.dt) and 0.0 < obs.dt <= self.cfg.max_dt_s):
      return False
    return all(math.isfinite(v) for v in (
      obs.v_ego, obs.yaw_rate_rad_s, obs.current_curvature,
      obs.steering_torque, obs.model_curvature,
    ))

  def _check_tracking_override(self, obs: MapTurnObservation) -> str | None:
    cfg = self.cfg
    s = float(self.side.value)
    opp_torque = s * obs.steering_torque     # + = opposing the turn
    same_torque = -opp_torque

    if opp_torque >= cfg.opp_yield_instant_nm:
      return "opposite_touch_yield"
    if obs.steering_pressed and opp_torque >= cfg.opp_yield_pressed_nm:
      self._opp_pressed_s += obs.dt
    else:
      self._opp_pressed_s = 0.0
    if self._opp_pressed_s + 1e-9 >= cfg.opp_yield_pressed_s:
      return "opposite_touch_yield"

    if opp_torque >= cfg.opp_yield_torque_nm:
      self._opp_torque_s += obs.dt
    else:
      self._opp_torque_s = 0.0
    if self._opp_torque_s + 1e-9 >= cfg.opp_yield_s:
      return "opposite_touch_yield"

    if same_torque >= cfg.same_yield_instant_nm:
      return "same_dir_yield"
    if obs.steering_pressed and same_torque >= cfg.same_yield_pressed_nm:
      self._same_pressed_s += obs.dt
    else:
      self._same_pressed_s = 0.0
    if self._same_pressed_s + 1e-9 >= cfg.same_yield_pressed_s:
      return "same_dir_yield"

    return None

  def _check_approach_manual_steer(self, obs: MapTurnObservation) -> bool:
    cfg = self.cfg
    if abs(obs.steering_torque) >= cfg.opp_yield_instant_nm:
      return True
    if obs.steering_pressed and abs(obs.steering_torque) >= cfg.approach_yield_pressed_nm:
      self._approach_pressed_s += obs.dt
    else:
      self._approach_pressed_s = 0.0
    return self._approach_pressed_s + 1e-9 >= cfg.approach_yield_pressed_s

  def _apply_curb_guard(self, obs: MapTurnObservation, curv: float) -> float:
    cfg = self.cfg
    if self.side == MapTurnSide.RIGHT:
      if (math.isfinite(obs.right_road_edge_y5) and math.isfinite(obs.right_road_edge_std)
          and obs.right_road_edge_std <= cfg.curb_guard_max_std_m
          and obs.right_road_edge_y5 < cfg.curb_guard_engage_m):
        margin = max(0.0, obs.right_road_edge_y5 - cfg.curb_guard_margin_m)
        return min(curv, margin / 12.5)
    elif self.side == MapTurnSide.LEFT:
      if (math.isfinite(obs.left_road_edge_y5) and math.isfinite(obs.left_road_edge_std)
          and obs.left_road_edge_std <= cfg.curb_guard_max_std_m
          and (-obs.left_road_edge_y5) < cfg.curb_guard_engage_m):
        margin = max(0.0, (-obs.left_road_edge_y5) - cfg.curb_guard_margin_m)
        return max(curv, -(margin / 12.5))
    return curv

  def _update_approach_bias(self, obs: MapTurnObservation, match: IntersectionMatch) -> float:
    """Estimate local OSM-to-real-lane lateral offset while driving straight on approach."""
    if match.intersection_key != self._approach_bias_key:
      self._approach_bias_key = match.intersection_key
      self._approach_bias_init = False
      self._approach_bias_m = 0.0

    # Measured raw bias: where ego is relative to OSM incoming right lane, corrected by vision lane center
    vision_off = obs.vision_lane_center_y0 if math.isfinite(obs.vision_lane_center_y0) else 0.0
    if abs(vision_off) > 1.2:
      vision_off = 0.0
    # When ego is centered in its real lane (vision_off ~ 0), match.ego_lat_err_m IS the local map offset!
    sample = _clamp(match.ego_lat_err_m - vision_off, -self.cfg.max_approach_lat_bias_m, self.cfg.max_approach_lat_bias_m)

    if not self._approach_bias_init:
      self._approach_bias_m = sample
      self._approach_bias_init = True
    elif abs(obs.current_curvature) < 0.010 and obs.v_ego >= 1.0:
      alpha = min(1.0, obs.dt / 0.35)
      self._approach_bias_m += alpha * (sample - self._approach_bias_m)
    return self._approach_bias_m

  def step(self, obs: MapTurnObservation) -> MapTurnCommand:
    cfg = self.cfg
    mc = obs.model_curvature if math.isfinite(obs.model_curvature) else 0.0

    # 1. Disabled -> reset passive
    if not (cfg.enabled and obs.enabled):
      self.reset()
      return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="disabled")

    # 2. Invalid input -> fail passive
    if not self._inputs_valid(obs):
      return self._yield(obs, "invalid_input")

    # 3. Hazards (both blinkers simultaneously) -> debounce 0.25 s
    active_side, hazards = self._blinker_side(obs)
    if hazards:
      self._hazards_s += obs.dt
      if self._hazards_s + 1e-9 >= cfg.hazards_debounce_s:
        return self._yield(obs, "hazards")
      if self.phase == MapTurnPhase.TRACKING:
        return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                         desired_curvature=self._last_cmd_curv, reason="hazards_debounce_hold",
                         hud_pts=self._last_hud_pts)
      return self._cmd(obs, override_active=False, hold_blinker_lat=(self.phase in (MapTurnPhase.APPROACH, MapTurnPhase.DONE)),
                       desired_curvature=mc, reason="hazards_debounce")
    self._hazards_s = 0.0

    # 4. Blinker OFF -> clean reset to IDLE
    if active_side == MapTurnSide.NONE:
      self.reset()
      return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="blinker_off")

    # 5. Blinker direction flipped -> cleanly re-evaluate new side
    if self.side != MapTurnSide.NONE and active_side != self.side:
      self.reset()

    # 6. Safety prerequisites
    if not obs.lat_ready:
      if self.phase in (MapTurnPhase.IDLE, MapTurnPhase.APPROACH):
        self.reset()
        return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="lat_not_ready")
      return self._yield(obs, "lat_not_ready")
    if self._target_blindspot(obs, active_side):
      return self._yield(obs, "blindspot")
    if not obs.pose_valid:
      self.reset()
      return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="no_gps_pose")

    # 7. Latched DONE -> hold clean modelV2 lane-keep until blinker auto-cancels
    if self.phase == MapTurnPhase.DONE:
      if self._check_tracking_override(obs) is not None:
        return self._yield(obs, "done_human_override")
      return self._cmd(obs, override_active=False, hold_blinker_lat=True, desired_curvature=mc, reason="turn_done_vision")

    # 8. Latched YIELDED -> allow hands-off straight recovery ONLY if yielded during APPROACH
    if self.phase == MapTurnPhase.YIELDED:
      if self._yielded_in_approach:
        straight_free = (
          obs.v_ego <= cfg.v_approach_max_ms
          and abs(obs.current_curvature) <= cfg.max_approach_arm_curv
          and not obs.steering_pressed
          and abs(obs.steering_torque) < cfg.approach_recover_torque_nm
        )
        if straight_free:
          self._approach_recover_s += obs.dt
          if self._approach_recover_s + 1e-9 >= cfg.approach_recover_s:
            self.phase = MapTurnPhase.IDLE
            self._yielded_in_approach = False
            self._approach_recover_s = 0.0
        else:
          self._approach_recover_s = 0.0
      if self.phase == MapTurnPhase.YIELDED:
        return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason=self._reason)

    entered_tracking_now = False

    # 9. IDLE or APPROACH -> require a real topological mapped intersection in blinker direction
    if self.phase in (MapTurnPhase.IDLE, MapTurnPhase.APPROACH):
      if obs.v_ego > cfg.v_approach_max_ms:
        self.reset()
        return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="speed_above_approach")
      if self.phase == MapTurnPhase.IDLE and abs(obs.current_curvature) > cfg.max_approach_arm_curv:
        return self._yield(obs, "wheel_already_turned", from_approach=True)
      if self._check_approach_manual_steer(obs):
        return self._yield(obs, "approach_manual_steer", from_approach=True)

      match = obs.intersection_match
      if match is None or match.side != active_side.value:
        # No mapped turn ahead -> stay 100% passive (normal lane-change / lane-keep!)
        self.reset()
        return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="no_mapped_turn")

      bias_m = self._update_approach_bias(obs, match)
      self._approach_rebuild_s += obs.dt
      self._hud_pts_s += obs.dt

      cal_active = bool(obs.calibration is not None and len(obs.calibration.path_enu) >= 20)
      cal_count = int(obs.calibration.count) if cal_active else 0
      bias_limit = cfg.max_cal_fine_trim_m if cal_active else cfg.max_approach_lat_bias_m
      eff_bias_m = _clamp(bias_m, -bias_limit, bias_limit)

      cached = self._active_traj
      need_rebuild = (
        cached is None
        or cached.key != match.intersection_key
        or cached.side != active_side
        or cached.calibrated != cal_active
        or cached.cal_count != cal_count
        or (
          self._approach_rebuild_s + 1e-9 >= cfg.approach_traj_rebuild_s
          and abs(eff_bias_m - cached.applied_lat_bias_m) >= cfg.approach_bias_rebuild_m
        )
      )
      if need_rebuild:
        traj = build_intersection_trajectory(match, obs.calibration, approach_lat_bias_m=bias_m, cfg=cfg)
        if traj is None:
          self.reset()
          return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="invalid_trajectory")
        self._active_traj = traj
        self._approach_rebuild_s = 0.0
      else:
        traj = cached

      self.side = active_side
      ego_e, ego_n = latlon_to_enu(obs.rear_lat, obs.rear_lon, traj.j_lat, traj.j_lon)
      ego_hdg_rad = math.radians(obs.heading_deg)
      if need_rebuild:
        idx = traj.closest_index(ego_e, ego_n, start_idx=0)
      else:
        idx = traj.closest_index(ego_e, ego_n, start_idx=self._path_idx, window=60)
      self._path_idx = idx
      s_ego = traj.pts_s[idx]
      dist_to_entry = traj.s_entry - s_ego

      # Past intersection exit already -> ignore
      if s_ego >= traj.s_exit - 1.0:
        self.reset()
        return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="past_intersection")

      if (need_rebuild or self.phase == MapTurnPhase.IDLE or not self._last_hud_pts
          or self._hud_pts_s + 1e-9 >= cfg.hud_update_period_s):
        hud_pts = tuple(traj.to_ego_points(ego_e, ego_n, ego_hdg_rad, start_idx=idx,
                                           camera_fwd_offset_m=cfg.gps_to_rear_axle_m))
        self._last_hud_pts = hud_pts
        self._hud_pts_s = 0.0
      else:
        hud_pts = self._last_hud_pts

      # Check automatic transition into TRACKING as soon as rear axle reaches s_entry!
      if dist_to_entry <= 0.0 and obs.v_ego <= cfg.v_track_entry_max_ms:
        self.phase = MapTurnPhase.TRACKING
        self._tracking_time_s = 0.0
        self._total_yaw_deg = 0.0
        self._last_cmd_curv = obs.current_curvature
        entered_tracking_now = True
        # Fall through immediately into TRACKING on this tick!
      else:
        self.phase = MapTurnPhase.APPROACH
        s_val = float(self.side.value)
        opp_cap = cfg.approach_max_opp_curv
        inward_cap = cfg.approach_left_max_inward_curv if self.side == MapTurnSide.LEFT else cfg.approach_right_max_inward_curv
        if s_val * mc > cfg.approach_hijack_curv:
          cmd_c = 0.0
        elif s_val > 0.0:
          cmd_c = _clamp(mc, -opp_cap, inward_cap)
        else:
          cmd_c = _clamp(mc, -inward_cap, opp_cap)
        self._last_cmd_curv = obs.current_curvature
        side_tag = "r" if self.side == MapTurnSide.RIGHT else "l"
        return self._cmd(
          obs,
          override_active=abs(cmd_c - mc) > 1e-5,
          hold_blinker_lat=True,
          desired_curvature=cmd_c,
          reason=f"map_approach_{side_tag}",
          dist_to_entry_m=max(0.0, dist_to_entry),
          hud_pts=hud_pts,
        )

    # 10. TRACKING -> Closed-loop world-ENU trajectory tracking (Stanley + Pure-Pursuit + FF)
    traj = self._active_traj
    if traj is None:
      self.reset()
      return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="missing_traj")

    override_reason = self._check_tracking_override(obs)
    if override_reason is not None:
      return self._yield(obs, override_reason, from_approach=False)

    if obs.v_ego > cfg.v_track_abort_ms:
      return self._yield(obs, "speed_exceeded", from_approach=False)

    self._tracking_time_s += obs.dt
    if self._tracking_time_s > cfg.max_tracking_time_s:
      return self._yield(obs, "timeout", from_approach=False)

    self._total_yaw_deg += math.degrees(obs.yaw_rate_rad_s) * obs.dt

    ego_e, ego_n = latlon_to_enu(obs.rear_lat, obs.rear_lon, traj.j_lat, traj.j_lon)
    ego_hdg_rad = math.radians(obs.heading_deg)

    # Advance monotonic index along locked world trajectory
    idx = traj.closest_index(ego_e, ego_n, start_idx=self._path_idx, window=60)
    self._path_idx = idx
    s_ego = traj.pts_s[idx]

    # Signed cross-track error (+right of trajectory) and heading error (+traj right of ego)
    ref_e, ref_n = traj.pts_e[idx], traj.pts_n[idx]
    ref_th = traj.pts_theta_rad[idx]
    cte_m = (ego_e - ref_e) * math.cos(ref_th) - (ego_n - ref_n) * math.sin(ref_th)
    hdg_err_rad = wrap_rad(ref_th - ego_hdg_rad)
    hdg_err_deg = math.degrees(hdg_err_rad)

    if abs(cte_m) > cfg.max_offpath_m:
      return self._yield(obs, "off_path_abort", from_approach=False)

    if not entered_tracking_now:
      self._hud_pts_s += obs.dt
    if (not self._last_hud_pts or self._hud_pts_s + 1e-9 >= cfg.hud_update_period_s
        or (entered_tracking_now and self._hud_pts_s > 0.0)):
      hud_pts = tuple(traj.to_ego_points(ego_e, ego_n, ego_hdg_rad, start_idx=idx,
                                         camera_fwd_offset_m=cfg.gps_to_rear_axle_m))
      self._last_hud_pts = hud_pts
      self._hud_pts_s = 0.0
    else:
      hud_pts = self._last_hud_pts

    # Standstill hold (driver stopped for cross traffic): freeze steering gently until gas pressed
    if obs.v_ego < cfg.v_standstill_ms:
      hold_c = _clamp(self._last_cmd_curv, -cfg.max_kappa_left, cfg.max_kappa_right)
      return self._cmd(
        obs, override_active=True, hold_blinker_lat=True, desired_curvature=hold_c,
        reason="map_hold_stop", dist_to_entry_m=0.0, cte_m=cte_m, heading_err_deg=hdg_err_deg,
        hud_pts=hud_pts,
      )

    # Check exit completion into DONE
    exit_hdg_err = abs(wrap_deg(traj.out_heading_deg - obs.heading_deg))
    if (s_ego >= traj.s_exit - 1.5 and exit_hdg_err <= cfg.done_heading_deg) or (s_ego >= traj.s_exit + cfg.done_s_overshoot_m):
      self.phase = MapTurnPhase.DONE
      return self._cmd(
        obs, override_active=False, hold_blinker_lat=True, desired_curvature=mc,
        reason="map_turn_done", dist_to_entry_m=0.0, cte_m=cte_m, heading_err_deg=hdg_err_deg,
        hud_pts=(),
      )

    # Pure-Pursuit geometric target at speed-proportional lookahead
    ld = _clamp(cfg.pp_min_lookahead_m + cfg.pp_lookahead_gain_s * obs.v_ego,
                cfg.pp_min_lookahead_m, cfg.pp_max_lookahead_m)
    la_e, la_n, _, _ = traj.point_at_s(s_ego + ld)
    sh, ch = math.sin(ego_hdg_rad), math.cos(ego_hdg_rad)
    dx_fwd = (la_e - ego_e) * sh + (la_n - ego_n) * ch
    dy_right = (la_e - ego_e) * ch - (la_n - ego_n) * sh
    l2 = dx_fwd * dx_fwd + dy_right * dy_right
    kappa_pp = (2.0 * dy_right / l2) if l2 > 0.25 else 0.0

    # Feedforward curvature preview compensated for empirical Tesla steering gain (~1.10x)
    _, _, _, kappa_ff_raw = traj.point_at_s(s_ego + cfg.ff_preview_m)
    kappa_ff = kappa_ff_raw / max(cfg.steer_gain_ff_comp, 0.5)

    # Combined Feedforward + Pure-Pursuit + Stanley heading/CTE feedback
    kappa_raw = (
      cfg.ff_weight * kappa_ff
      + (1.0 - cfg.ff_weight) * kappa_pp
      + cfg.stanley_k_theta * math.sin(hdg_err_rad)
      - cfg.stanley_k_cte * cte_m
    )

    # Smooth exit vision blend once aligned within 20 deg of outgoing street near s_exit
    if s_ego >= traj.s_exit - 4.5 and exit_hdg_err <= cfg.exit_blend_start_deg and obs.model_valid:
      span = max(cfg.exit_blend_start_deg - cfg.exit_blend_end_deg, 1.0)
      blend = _clamp((cfg.exit_blend_start_deg - exit_hdg_err) / span, 0.0, 1.0)
      kappa_raw = (1.0 - blend) * kappa_raw + blend * mc

    # Kinematic rack, lateral-acceleration, and vision curb-clearance limits
    k_max = cfg.max_kappa_right if self.side == MapTurnSide.RIGHT else cfg.max_kappa_left
    v_eff = max(obs.v_ego, 1.5)
    k_lat = cfg.max_lat_accel_ms2 / (v_eff * v_eff)
    k_bound = min(k_max, k_lat)
    kappa_bounded = _clamp(kappa_raw, -k_bound, k_bound)
    kappa_bounded = self._apply_curb_guard(obs, kappa_bounded)

    # Smooth slew rate limiter (asymmetric entry vs unwind)
    s_val = float(self.side.value)
    unwinding = (s_val * kappa_bounded) < (s_val * self._last_cmd_curv)
    slew = cfg.unwind_slew_rate if unwinding else cfg.entry_slew_rate
    max_delta = max(slew, 1e-3) * obs.dt
    cmd_curv = self._last_cmd_curv + _clamp(kappa_bounded - self._last_cmd_curv, -max_delta, max_delta)
    self._last_cmd_curv = cmd_curv

    side_tag = "r" if self.side == MapTurnSide.RIGHT else "l"
    src_tag = "cal" if traj.calibrated else "osm"
    return self._cmd(
      obs,
      override_active=True,
      hold_blinker_lat=True,
      desired_curvature=cmd_curv,
      reason=f"map_track_{side_tag}_{src_tag}",
      dist_to_entry_m=0.0,
      cte_m=cte_m,
      heading_err_deg=hdg_err_deg,
      hud_pts=hud_pts,
    )
