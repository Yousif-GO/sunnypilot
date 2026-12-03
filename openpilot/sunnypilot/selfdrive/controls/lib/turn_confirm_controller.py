"""Symmetric Left & Right OSM-Guided Turn Controller (Stage 1.5, custom-c4).

Zero-retraining hybrid lateral-only turn controller for 2023 Tesla Model Y + comma four:
  1. 1st Blinker (L or R) at v <= 25 km/h (or braking straight into <= 25 km/h)
     -> INTENT_ARMED: holds uncontaminated Desire.none lane-keep (no premature turn).
  2. Confirmation (blinker stays continuously ON, OR fallback OFF->ON <= 1.5 s):
     - Primary (Tesla A harness, ON + pull): quick left-stalk pull back
       (0x311 UI_warning momentary high-beam flash bits: b6 & 0x0C == 0x04,
       b2 & 0x08 == 0, valid checksum) after >= 0.15 s armed -> TURN_CONFIRMED.
     - Fallback: quick OFF -> ON same-side blinker re-flick within <= 1.5 s.
  3. Execution (driver owns throttle/brake at all times):
     - Primary (OSM SD-Map Guided): Uses offline mapd OSM intersection center,
       exact exit street heading, and legal right-hand target lane (+1.75 m for
       two-way roads, 0.0 m one-way). Drives straight on modelV2 during approach
       lead-in to the real corner (zero early curb-cutting; clears stop line into
       intersection on left turns), then tracks a C2 cubic Bezier onto the target
       right-hand lane via 100 Hz Pure-Pursuit with Frenetix kinematic bounds,
       modelV2 roadEdges curb guard, and smooth vision exit handoff.
     - Fallback (unmapped driveways/alleys): 3.0 m left lead-in + smooth bounded
       arc (+/-95 deg yaw cap) with 50->75 deg vision unwind & roadEdges guard.
     - Bidirectional human yield: opposite light touch OR firm same-direction pull
       immediately yields without fighting the driver or tripping MADS off.

Pure Python state machine with zero cereal/Params/filesystem dependencies.
"""
from dataclasses import dataclass
from enum import Enum
import math

from openpilot.sunnypilot.selfdrive.controls.lib.osm_turn_planner import OsmTurnGeometry


class TurnSide(Enum):
  NONE = 0
  RIGHT = 1    # +curvature, +yaw_rate, -steeringAngleDeg, opposite torque is + (left)
  LEFT = -1    # -curvature, -yaw_rate, +steeringAngleDeg, opposite torque is - (right)


class TurnConfirmPhase(Enum):
  IDLE = 0
  INTENT_ARMED = 1
  REFLICK_GAP = 2
  TURN_HOLD_STOP = 3
  STEP_ON = 4
  STEP_OFF = 5
  LOCKED = 6
  ABORTED = 7
  MANUAL_PAUSED = 8


@dataclass(frozen=True)
class TurnConfirmConfig:
  enabled: bool = True
  allow_left_turns: bool = True

  # Fallback geometry (used only when no offline OSM junction exists within 65m)
  kappa_right: float = 0.090         # 1/m (~196 deg right wheel)
  kappa_left: float = 0.085          # 1/m (~185 deg left wheel, magnitude)
  fallback_left_lead_in_m: float = 4.5  # clear stop line & near lane before arcing left on unmapped streets
  max_lat_accel_ms2: float = 2.6     # 0.265 g lateral accel cap (gentle entry at 20-25 km/h)
  max_off_kappa: float = 0.035       # 1/m (~75 deg) upper curvature clamp during exit blend
  max_total_yaw_deg: float = 95.0    # fallback HARD CAP on cumulative yaw
  unwind_start_deg: float = 50.0     # fallback: begin blending toward exit-street modelV2 at 50 deg
  unwind_vision_band_deg: float = 25.0
  unwind_floor_ratio: float = 0.40
  taper_band_deg: float = 20.0
  taper_min_scale: float = 0.18
  max_curv_slew_rate: float = 0.085  # 1/m/s (~185 deg/s) smooth slew cap without EPAS spikes

  # OSM SD-Map Geometric Path + 100 Hz Pure-Pursuit parameters
  # Asymmetric right-hand-traffic geometry:
  #   - RIGHT (near-side corner): wide swept Muscat radius (12.2m) + responsive 3.5m margin + 0.17 slew
  #   - LEFT  (far-side box pivot): stay dead-straight deep into intersection box, pivot R=7.0m so car
  #     never cuts diagonally across the wrong-way oncoming lane at the cross-street mouth.
  osm_gps_to_rear_axle_m: float = 1.85  # comma four windshield GNSS antenna sits ~1.85m ahead of rear axle
  osm_right_radius_m: float = 12.2   # responsive early swept right corner matching Muscat residential mouths
  osm_left_radius_m: float = 7.0     # box-pivot left turn clearing oncoming lane before entering cross street
  osm_min_setback_m: float = 4.5     # min Bezier corner setback if driver confirms close to apex
  osm_max_kappa: float = 0.112       # 1/m (~243 deg wheel) smooth wide-approach right-turn ceiling
  osm_left_max_kappa: float = 0.140  # 1/m (~304 deg cmd / ~346 deg actual w/ 1.14x gain -> inside 360 deg rack)
  osm_tight_max_kappa: float = 0.145 # 1/m (~315 deg wheel) tight stop-line confirm ceiling (x_apex < 10.5m)
  osm_max_lead_in_m: float = 80.0    # max straight approach distance before corner (prevents 65m+ blind fallback)
  osm_right_lead_in_margin_m: float = 2.6  # responsive right-turn corner-mouth trigger (+0.45*v)
  osm_right_lead_in_time_s: float = 0.45
  osm_left_lead_in_margin_m: float = 0.8   # strict box-entry margin preventing early oncoming-lane cut (+0.20*v)
  osm_left_lead_in_time_s: float = 0.20
  osm_approach_max_opp_curv: float = 0.004  # prevent modelV2 from drifting away from upcoming corner
  osm_approach_left_max_inward_curv: float = 0.006   # ~13 deg max inward lane-keep during left approach
  osm_approach_right_max_inward_curv: float = 0.010  # ~22 deg max inward lane-keep during right approach
  osm_approach_hijack_curv: float = 0.025            # if modelV2 dives >54 deg early during approach, hold 0.0
  pp_min_lookahead_m: float = 3.8    # Pure-Pursuit minimum lookahead (m) for responsive wide right approaches
  pp_tight_lookahead_m: float = 3.2  # Pure-Pursuit minimum lookahead (m) for left box-pivot & tight confirms
  pp_max_lookahead_m: float = 6.0    # Pure-Pursuit maximum lookahead (m)
  pp_lookahead_gain_s: float = 0.25  # speed-proportional lookahead (s)
  osm_entry_slew_rate: float = 0.17  # 1/m/s (~368 deg/s) crisp right-turn initiation right at corner mouth
  osm_tight_entry_slew_rate: float = 0.17  # 1/m/s (~368 deg/s) crisp left box-pivot & stop-line initiation
  osm_unwind_slew_rate: float = 0.14 # 1/m/s (~300 deg/s) smooth natural unwind out of corners
  osm_exit_taper_start_deg: float = 26.0  # heading-proportional unwind ceiling below 26 deg remaining
  osm_exit_taper_power: float = 1.05
  osm_exit_taper_min_kappa: float = 0.018
  osm_vision_blend_start_deg: float = 18.0  # start blending PP -> unwinding modelV2 at <= 18 deg remaining
  osm_vision_blend_end_deg: float = 3.0     # 100% modelV2 by 3 deg remaining
  osm_lock_heading_deg: float = 7.0         # early LOCKED when aligned within 7 deg + modelV2 steady
  osm_lock_max_curv: float = 0.025
  osm_lock_s: float = 0.25
  osm_heading_cap_margin_deg: float = 8.0   # hard heading cap = clamp(|exit_heading| + 8, 55, 125)

  # Vision curb-clearance guard (modelV2.roadEdges at x = 5 m)
  curb_guard_max_std_m: float = 1.50  # only engage curb guard when roadEdge confidence is strong
  curb_guard_engage_m: float = 2.30   # inner curb distance at x=5m below which curvature is bounded
  curb_guard_margin_m: float = 1.20   # Tesla Model Y half-width (0.96m) + 0.24m safety buffer

  # Confirmation timing:
  #   - Primary: Tesla 0x311 left-stalk pull-back (flash-to-pass) after >= 0.20s armed
  #     (00000266 confirmed user relies on stalk pull on 17/17 turns; unconfirmed left turns
  #      were caused by INTENT_ARMED modelV2 hijacks, now blocked by _armed_straight_cmd).
  #   - Fallback: explicit double-blinker ON -> OFF -> ON within <= 0.85s.
  allow_stalk_confirm: bool = True
  min_first_blink_s: float = 0.20
  min_stalk_confirm_arm_s: float = 0.20
  reflick_window_s: float = 0.85
  hazards_debounce_s: float = 0.25

  # Unconfirmed INTENT_ARMED straight-keep shield (blocks modelV2 autonomous T-junction hijacks)
  armed_max_curv: float = 0.012          # ~26 deg max straight lane-keep while waiting for confirmation
  armed_crawl_max_curv: float = 0.006    # ~13 deg max below 7 km/h approaching stop lines
  armed_model_hijack_curv: float = 0.035 # if modelV2 commands >75 deg unconfirmed, hold 0.0 straight

  # Speed & geometry gates
  v_init_max_ms: float = 6.95        # 25.0 km/h max speed to arm/confirm a turn
  v_abort_ms: float = 8.35           # 30.0 km/h speed runaway abort
  v_hold_min_ms: float = 0.5         # 1.8 km/h standstill hold threshold
  max_arm_curvature: float = 0.020   # ~43 deg wheel; refuse arming if already mid-turn
  high_speed_turn_curvature: float = 0.012
  ramp_s: float = 0.80               # smooth cosine S-curve ramp-in duration

  # Armed manual-steer yield & hands-off straight recovery
  armed_manual_instant_nm: float = 2.20
  armed_manual_pressed_nm: float = 1.15
  armed_manual_pressed_debounce_s: float = 0.20
  armed_manual_torque_nm: float = 1.45
  armed_manual_debounce_s: float = 0.15
  manual_pause_recover_s: float = 0.40
  manual_pause_recover_torque_nm: float = 0.40

  # Bidirectional human override (opposite light touch + same-direction firm pull)
  opp_abort_torque_nm: float = 1.45
  opp_abort_instant_nm: float = 2.60
  opp_abort_pressed_nm: float = 0.80
  opp_abort_debounce_s: float = 0.15
  opp_abort_pressed_debounce_s: float = 0.10
  same_abort_pressed_nm: float = 1.80
  same_abort_pressed_debounce_s: float = 0.15
  same_abort_instant_nm: float = 2.80

  # Continuous vision road-lock detector (fallback mode)
  painted_lock_min_yaw_deg: float = 50.0
  painted_lock_lane_prob: float = 0.35
  painted_lock_max_curv: float = 0.025
  painted_lock_s: float = 0.25

  unpainted_lock_min_yaw_deg: float = 65.0
  unpainted_lock_max_ystd10: float = 0.12
  unpainted_lock_max_curv: float = 0.020
  unpainted_lock_s: float = 0.30

  # Vision obstacle evasion veto & hard safety budgets
  vision_evasion_curv: float = 0.025
  vision_evasion_s: float = 0.10
  max_active_time_s: float = 38.0
  max_wall_time_s: float = 65.0
  max_total_dist_m: float = 115.0    # accommodates up to 80m early OSM approach + 25m intersection turn
  max_dt_s: float = 0.20


@dataclass(frozen=True)
class TurnConfirmObservation:
  dt: float
  enabled: bool
  lat_ready: bool
  v_ego: float
  yaw_rate_rad_s: float              # + = turning right, - = turning left
  current_curvature: float           # + = turning right, - = turning left
  left_blinker: bool
  right_blinker: bool
  left_blindspot: bool
  right_blindspot: bool
  steering_pressed: bool
  steering_torque: float             # Nm (+ left / - right)
  model_curvature: float             # uncontaminated Desire.none modelV2.action.desiredCurvature
  model_valid: bool
  lane_prob_max: float               # max(laneLineProbs[1], laneLineProbs[2])
  pos_ystd10: float                  # modelV2.position.yStd[10] (inf if unavailable)
  stalk_confirm: bool = False        # 0x311 UI_warning momentary left-stalk pull-back
  osm_turn: OsmTurnGeometry | None = None
  left_road_edge_y5: float = -10.0   # modelV2.roadEdges[0].y at x=5m (negative = left)
  right_road_edge_y5: float = 10.0   # modelV2.roadEdges[1].y at x=5m (positive = right)
  left_road_edge_std: float = 10.0   # modelV2.roadEdgeStds[0]
  right_road_edge_std: float = 10.0  # modelV2.roadEdgeStds[1]


TESLA_UI_WARNING_ADDR = 0x311
TESLA_UI_WARNING_CHECKSUM_BASE = (TESLA_UI_WARNING_ADDR & 0xFF) + ((TESLA_UI_WARNING_ADDR >> 8) & 0xFF)  # 0x14


def is_tesla_stalk_flash_pull(dat: bytes) -> bool:
  """Detect momentary left-stalk pull-back (flash-to-pass) from raw Bus-0 0x311 UI_warning bytes."""
  if len(dat) < 7:
    return False
  if ((sum(dat[1:7]) + TESLA_UI_WARNING_CHECKSUM_BASE) & 0xFF) != dat[0]:
    return False
  return (dat[6] & 0x0C) == 0x04 and (dat[2] & 0x08) == 0


@dataclass(frozen=True)
class TurnConfirmCommand:
  override_active: bool
  hold_blinker_lat: bool
  desired_curvature: float
  phase: TurnConfirmPhase
  side: TurnSide
  total_yaw_deg: float
  step_index: int
  reason: str


@dataclass(frozen=True)
class _OsmActivePath:
  geom: OsmTurnGeometry
  lead_in_m: float
  x_apex: float
  exit_heading_deg: float
  max_yaw_cap_deg: float
  waypoints: tuple[tuple[float, float], ...]
  bezier_end_idx: int
  ux: float
  uy: float
  tx: float
  ty: float


def _clamp(val: float, lo: float, hi: float) -> float:
  return max(lo, min(hi, val))


def build_osm_turn_path(geom: OsmTurnGeometry, side: TurnSide, cfg: TurnConfirmConfig) -> _OsmActivePath | None:
  """Construct a C2 cubic Bezier + straight exit path onto the legal Oman right-hand target lane."""
  s = float(side.value)
  if s == 0.0:
    return None
  if s * geom.exit_heading_deg < 35.0 or s * geom.exit_heading_deg > 145.0:
    return None

  theta = math.radians(geom.exit_heading_deg)
  ux, uy = math.cos(theta), math.sin(theta)
  if abs(uy) < 0.5:
    return None

  # Right-hand normal vector pointing to the RIGHT of exit direction (Oman right-hand traffic).
  # Shift junction_fwd_m by +osm_gps_to_rear_axle_m to express the intersection in the rear-axle
  # odometry frame (comma four GNSS sits ~1.85m forward of rear axle; omitting this causes a 1.85m
  # early cut on both Left and Right 90-deg turns).
  nx, ny = -uy, ux
  tx = geom.junction_fwd_m + cfg.osm_gps_to_rear_axle_m + geom.exit_lane_offset_m * nx
  ty = geom.junction_right_m + geom.exit_lane_offset_m * ny

  # Intersect ego approach line (y = 0) with the exit target right-hand lane line
  s_corner = -ty / uy
  x_apex = tx + s_corner * ux
  if x_apex < 1.5 or x_apex > (cfg.osm_max_lead_in_m + 18.0):
    return None

  r_nom = cfg.osm_right_radius_m if side == TurnSide.RIGHT else cfg.osm_left_radius_m
  alpha = _clamp(abs(theta), math.radians(35.0), math.radians(130.0))
  d_nom = r_nom * math.tan(0.5 * alpha)
  d_in = _clamp(d_nom, cfg.osm_min_setback_m, max(cfg.osm_min_setback_m, x_apex))
  x_start = max(0.0, x_apex - d_in)
  if x_start > cfg.osm_max_lead_in_m:
    return None
  # Keep exit setback proportional when driver confirms tight against the apex
  d_out = min(d_nom, d_in + 2.5)

  p0x, p0y = x_start, 0.0
  p3x, p3y = x_apex + d_out * ux, d_out * uy
  k = 0.5523  # circular-arc optimal cubic Bezier handle ratio
  p1x, p1y = p0x + k * (x_apex - p0x), 0.0
  p2x, p2y = p3x + k * (x_apex - p3x), p3y + k * (0.0 - p3y)

  pts: list[tuple[float, float]] = []
  # Include approach lead-in points if x_start > 0.5m
  if x_start > 0.5:
    n_lead = max(2, int(x_start / 1.0))
    for i in range(n_lead):
      pts.append((x_start * (i / n_lead), 0.0))

  # Sample cubic Bezier densely (~40 pts)
  n_bez = 40
  for i in range(n_bez + 1):
    t = i / n_bez
    u = 1.0 - t
    bx = (u ** 3) * p0x + 3.0 * (u ** 2) * t * p1x + 3.0 * u * (t ** 2) * p2x + (t ** 3) * p3x
    by = (u ** 3) * p0y + 3.0 * (u ** 2) * t * p1y + 3.0 * u * (t ** 2) * p2y + (t ** 3) * p3y
    pts.append((bx, by))
  bezier_end_idx = len(pts) - 1

  # Extend straight down the right-hand exit lane centerline for 35m
  for d_ext in range(1, 36):
    pts.append((p3x + d_ext * ux, p3y + d_ext * uy))

  max_yaw_cap = _clamp(abs(geom.exit_heading_deg) + cfg.osm_heading_cap_margin_deg, 55.0, 125.0)
  return _OsmActivePath(
    geom=geom,
    lead_in_m=x_start,
    x_apex=x_apex,
    exit_heading_deg=geom.exit_heading_deg,
    max_yaw_cap_deg=max_yaw_cap,
    waypoints=tuple(pts),
    bezier_end_idx=bezier_end_idx,
    ux=ux,
    uy=uy,
    tx=tx,
    ty=ty,
  )


class TurnConfirmController:
  def __init__(self, cfg: TurnConfirmConfig | None = None) -> None:
    self.cfg = cfg if cfg is not None else TurnConfirmConfig()
    self.reset()

  def reset(self) -> None:
    self.phase = TurnConfirmPhase.IDLE
    self.side = TurnSide.NONE
    self.total_yaw_deg = 0.0
    self.step_yaw_deg = 0.0
    self.off_dist_m = 0.0
    self.total_dist_m = 0.0
    self.active_time_s = 0.0
    self.wall_time_s = 0.0
    self.step_index = 0
    self._armed_on_s = 0.0
    self._gap_s = 0.0
    self._ramp_elapsed_s = 0.0
    self._ramp_start_curv = 0.0
    self._last_cmd_curv = 0.0
    self._opp_abort_s = 0.0
    self._opp_pressed_s = 0.0
    self._same_pressed_s = 0.0
    self._armed_pressed_s = 0.0
    self._manual_recover_s = 0.0
    self._hazards_s = 0.0
    self._evasion_s = 0.0
    self._painted_lock_s = 0.0
    self._unpainted_lock_s = 0.0
    self._osm_lock_s = 0.0
    self._prev_stalk_confirm = False
    self._reason = "idle"
    # Local 100 Hz odometry & active OSM geometric path
    self._odom_x = 0.0
    self._odom_y = 0.0
    self._odom_psi = 0.0
    self._active_osm_path: _OsmActivePath | None = None
    self._last_osm_turn_obj: OsmTurnGeometry | None = None
    self._path_idx = 0
    self._turn_arc_started = False

  @property
  def turn_arc_started(self) -> bool:
    return self._turn_arc_started

  def _cmd(self, obs: TurnConfirmObservation, *, override_active: bool, hold_blinker_lat: bool,
           desired_curvature: float, reason: str) -> TurnConfirmCommand:
    self._reason = reason
    if not math.isfinite(desired_curvature):
      desired_curvature = 0.0
      override_active = False
      hold_blinker_lat = False
    return TurnConfirmCommand(
      override_active=override_active,
      hold_blinker_lat=hold_blinker_lat,
      desired_curvature=desired_curvature,
      phase=self.phase,
      side=self.side,
      total_yaw_deg=self.total_yaw_deg,
      step_index=self.step_index,
      reason=reason,
    )

  def _safe_model_curv(self, obs: TurnConfirmObservation) -> float:
    return obs.model_curvature if math.isfinite(obs.model_curvature) else 0.0

  def _abort(self, obs: TurnConfirmObservation, reason: str,
             phase: TurnConfirmPhase = TurnConfirmPhase.ABORTED) -> TurnConfirmCommand:
    self.phase = phase
    self._opp_abort_s = 0.0
    self._opp_pressed_s = 0.0
    self._same_pressed_s = 0.0
    self._armed_pressed_s = 0.0
    self._manual_recover_s = 0.0
    self._hazards_s = 0.0
    self._evasion_s = 0.0
    return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                     desired_curvature=self._safe_model_curv(obs), reason=reason)

  def _lock(self, obs: TurnConfirmObservation, reason: str) -> TurnConfirmCommand:
    self.phase = TurnConfirmPhase.LOCKED
    self._painted_lock_s = 0.0
    self._unpainted_lock_s = 0.0
    self._osm_lock_s = 0.0
    return self._cmd(obs, override_active=False, hold_blinker_lat=True,
                     desired_curvature=self._safe_model_curv(obs), reason=reason)

  def _target_blindspot(self, obs: TurnConfirmObservation, side: TurnSide) -> bool:
    if side == TurnSide.RIGHT:
      return obs.right_blindspot
    if side == TurnSide.LEFT:
      return obs.left_blindspot
    return False

  def _side_allowed(self, side: TurnSide) -> bool:
    if side == TurnSide.RIGHT:
      return True
    if side == TurnSide.LEFT:
      return self.cfg.allow_left_turns
    return False

  def _kappa_on_mag(self) -> float:
    return self.cfg.kappa_right if self.side == TurnSide.RIGHT else self.cfg.kappa_left

  def _check_human_override(self, obs: TurnConfirmObservation) -> str | None:
    """Detect intentional human takeover in EITHER direction:
      - Light opposite touch -> 'opposite_touch_abort'
      - Firm same-direction pull (tightening a tight turn/U-turn) -> 'same_dir_override'
    """
    cfg = self.cfg
    s = float(self.side.value)
    opp_torque = s * obs.steering_torque      # + = opposite to turn
    same_torque = -opp_torque                 # + = same direction as turn

    # 1. Opposite direction (light touch aborts cleanly)
    if opp_torque >= cfg.opp_abort_instant_nm:
      return "opposite_touch_abort"
    if obs.steering_pressed and opp_torque >= cfg.opp_abort_pressed_nm:
      self._opp_pressed_s += obs.dt
    else:
      self._opp_pressed_s = 0.0
    if self._opp_pressed_s + 1e-9 >= cfg.opp_abort_pressed_debounce_s:
      return "opposite_touch_abort"
    if opp_torque >= cfg.opp_abort_torque_nm:
      self._opp_abort_s += obs.dt
    else:
      self._opp_abort_s = 0.0
    if self._opp_abort_s + 1e-9 >= cfg.opp_abort_debounce_s:
      return "opposite_touch_abort"

    # 2. Same direction (firm driver pull yields cleanly instead of tripping MADS off)
    if same_torque >= cfg.same_abort_instant_nm:
      return "same_dir_override"
    if obs.steering_pressed and same_torque >= cfg.same_abort_pressed_nm:
      self._same_pressed_s += obs.dt
    else:
      self._same_pressed_s = 0.0
    if self._same_pressed_s + 1e-9 >= cfg.same_abort_pressed_debounce_s:
      return "same_dir_override"

    return None

  def _check_armed_manual_steer(self, obs: TurnConfirmObservation) -> bool:
    cfg = self.cfg
    mag = abs(obs.steering_torque)
    if mag >= cfg.armed_manual_instant_nm:
      return True
    if obs.steering_pressed and mag >= cfg.armed_manual_pressed_nm:
      self._armed_pressed_s += obs.dt
    else:
      self._armed_pressed_s = 0.0
    if self._armed_pressed_s + 1e-9 >= cfg.armed_manual_pressed_debounce_s:
      return True
    if mag >= cfg.armed_manual_torque_nm:
      self._opp_abort_s += obs.dt
    else:
      self._opp_abort_s = 0.0
    return self._opp_abort_s + 1e-9 >= cfg.armed_manual_debounce_s

  def _arm(self, side: TurnSide) -> None:
    self.phase = TurnConfirmPhase.INTENT_ARMED
    self.side = side
    self._armed_on_s = 0.0
    self._gap_s = 0.0
    self._opp_abort_s = 0.0
    self._armed_pressed_s = 0.0
    self._manual_recover_s = 0.0

  def _start_confirmed_turn(self, obs: TurnConfirmObservation, *, at_standstill: bool) -> None:
    self.total_yaw_deg = 0.0
    self.step_yaw_deg = 0.0
    self.off_dist_m = 0.0
    self.total_dist_m = 0.0
    self.active_time_s = 0.0
    self.wall_time_s = 0.0
    self._evasion_s = 0.0
    self._opp_abort_s = 0.0
    self._opp_pressed_s = 0.0
    self._same_pressed_s = 0.0
    self._painted_lock_s = 0.0
    self._unpainted_lock_s = 0.0
    self._osm_lock_s = 0.0
    self._ramp_elapsed_s = 0.0
    self._ramp_start_curv = obs.current_curvature
    self._last_cmd_curv = obs.current_curvature
    self._odom_x = 0.0
    self._odom_y = 0.0
    self._odom_psi = 0.0
    self._path_idx = 0
    self._active_osm_path = (
      build_osm_turn_path(obs.osm_turn, self.side, self.cfg)
      if obs.osm_turn is not None else None
    )
    self._last_osm_turn_obj = obs.osm_turn
    self._turn_arc_started = False
    if at_standstill:
      self.phase = TurnConfirmPhase.TURN_HOLD_STOP
      self.step_index = 0
    else:
      self.phase = TurnConfirmPhase.STEP_ON
      self.step_index = 1

  def _start_step_on(self, start_curv: float) -> None:
    self.phase = TurnConfirmPhase.STEP_ON
    self.step_index += 1
    self.step_yaw_deg = 0.0
    self._ramp_elapsed_s = 0.0
    self._ramp_start_curv = start_curv
    self._last_cmd_curv = start_curv

  def _inputs_valid(self, obs: TurnConfirmObservation) -> bool:
    if not (math.isfinite(obs.dt) and 0.0 < obs.dt <= self.cfg.max_dt_s):
      return False
    return all(math.isfinite(v) for v in (
      obs.v_ego,
      obs.yaw_rate_rad_s,
      obs.current_curvature,
      obs.steering_torque,
      obs.model_curvature,
      obs.lane_prob_max,
    )) and (not math.isnan(obs.pos_ystd10))

  def _blinker_side(self, obs: TurnConfirmObservation) -> tuple[TurnSide, bool]:
    if obs.left_blinker and obs.right_blinker:
      return TurnSide.NONE, True
    if obs.right_blinker:
      return TurnSide.RIGHT, False
    if obs.left_blinker:
      return TurnSide.LEFT, False
    return TurnSide.NONE, False

  def _apply_curb_guard(self, obs: TurnConfirmObservation, curv: float) -> float:
    """Prevent active turn arc from encroaching on a high-confidence close inner road edge."""
    cfg = self.cfg
    if self.side == TurnSide.RIGHT:
      if (math.isfinite(obs.right_road_edge_y5) and math.isfinite(obs.right_road_edge_std)
          and obs.right_road_edge_std <= cfg.curb_guard_max_std_m
          and obs.right_road_edge_y5 < cfg.curb_guard_engage_m):
        margin = max(0.0, obs.right_road_edge_y5 - cfg.curb_guard_margin_m)
        # Circular arc lateral offset at x = 5 m is y = 0.5 * k * 5^2 = 12.5 * k
        curb_cap = margin / 12.5
        return min(curv, curb_cap)
    elif self.side == TurnSide.LEFT:
      if (math.isfinite(obs.left_road_edge_y5) and math.isfinite(obs.left_road_edge_std)
          and obs.left_road_edge_std <= cfg.curb_guard_max_std_m
          and (-obs.left_road_edge_y5) < cfg.curb_guard_engage_m):
        margin = max(0.0, (-obs.left_road_edge_y5) - cfg.curb_guard_margin_m)
        curb_cap = margin / 12.5
        return max(curv, -curb_cap)
    return curv

  def _smooth_slew(self, obs: TurnConfirmObservation, target_curv: float) -> float:
    cfg = self.cfg
    self._ramp_elapsed_s += obs.dt
    if self._ramp_elapsed_s < cfg.ramp_s:
      alpha = _clamp(self._ramp_elapsed_s / max(cfg.ramp_s, 1e-3), 0.0, 1.0)
      smooth_alpha = 0.5 * (1.0 - math.cos(math.pi * alpha))
      cmd_curv = self._ramp_start_curv + smooth_alpha * (target_curv - self._ramp_start_curv)
    else:
      max_delta = max(cfg.max_curv_slew_rate, 1e-3) * obs.dt
      cmd_curv = self._last_cmd_curv + _clamp(target_curv - self._last_cmd_curv, -max_delta, max_delta)
    self._last_cmd_curv = cmd_curv
    return cmd_curv

  def _pure_pursuit_target(self, path: _OsmActivePath, ld: float) -> tuple[float, float]:
    pts = path.waypoints
    n = len(pts)
    ex, ey = self._odom_x, self._odom_y

    # Advance closest waypoint index monotonically forward
    best_i = self._path_idx
    best_d2 = (pts[best_i][0] - ex) ** 2 + (pts[best_i][1] - ey) ** 2
    search_end = min(n, best_i + 16)
    for i in range(best_i + 1, search_end):
      d2 = (pts[i][0] - ex) ** 2 + (pts[i][1] - ey) ** 2
      if d2 <= best_d2:
        best_d2 = d2
        best_i = i
    self._path_idx = best_i

    # Walk forward from best_i until distance from ego reaches >= ld (with linear interpolation)
    prev_x, prev_y = pts[best_i]
    prev_d = math.hypot(prev_x - ex, prev_y - ey)
    for i in range(best_i + 1, n):
      cx, cy = pts[i]
      cur_d = math.hypot(cx - ex, cy - ey)
      if cur_d >= ld:
        denom = cur_d - prev_d
        frac = _clamp((ld - prev_d) / denom, 0.0, 1.0) if denom > 1e-4 else 1.0
        return prev_x + frac * (cx - prev_x), prev_y + frac * (cy - prev_y)
      prev_x, prev_y, prev_d = cx, cy, cur_d
    return pts[-1]

  def _armed_straight_cmd(self, obs: TurnConfirmObservation, model_curv: float, reason: str) -> TurnConfirmCommand:
    """Formal safety shield for unconfirmed INTENT_ARMED: hold gentle straight lane-keep only.

    Prevents modelV2 from autonomously initiating a T-junction turn (+230 deg / -304 deg)
    while only a single blinker is on without explicit double-blinker confirmation.
    """
    cfg = self.cfg
    if abs(model_curv) > cfg.armed_model_hijack_curv:
      clamped = 0.0
    else:
      cap = cfg.armed_crawl_max_curv if obs.v_ego < 2.0 else cfg.armed_max_curv
      clamped = _clamp(model_curv, -cap, cap)
    return self._cmd(
      obs,
      override_active=abs(clamped - model_curv) > 1e-5,
      hold_blinker_lat=True,
      desired_curvature=clamped,
      reason=reason,
    )

  def _osm_step_cmd(self, obs: TurnConfirmObservation, model_curv: float,
                    path: _OsmActivePath) -> TurnConfirmCommand:
    cfg = self.cfg
    s = float(self.side.value)
    is_left = self.side == TurnSide.LEFT
    side_tag = "l" if is_left else "r"

    # 1. Straight approach lead-in: stay on guarded straight lane-keep until approaching the real corner
    #    (eliminates early turning into right curbs and ensures left turns enter the intersection box).
    #    Continuously re-anchor path from live 5 Hz GPS updates during long approaches to prevent drift.
    if not self._turn_arc_started:
      if obs.osm_turn is not None and obs.osm_turn is not self._last_osm_turn_obj:
        self._last_osm_turn_obj = obs.osm_turn
        new_path = build_osm_turn_path(obs.osm_turn, self.side, cfg)
        if new_path is not None:
          expected_fwd = path.geom.junction_fwd_m - self._odom_x
          if new_path.geom.way_id == path.geom.way_id or abs(new_path.geom.junction_fwd_m - expected_fwd) <= 6.0:
            path = new_path
            self._active_osm_path = new_path
            self._odom_x = 0.0
            self._odom_y = 0.0
            self._odom_psi = 0.0
            self._path_idx = 0

      if is_left:
        margin_m = cfg.osm_left_lead_in_margin_m + cfg.osm_left_lead_in_time_s * obs.v_ego
      else:
        margin_m = cfg.osm_right_lead_in_margin_m + cfg.osm_right_lead_in_time_s * obs.v_ego
      trigger_x = max(0.0, path.lead_in_m - margin_m)
      if self._odom_x < trigger_x:
        # Clamp both opposite drift AND premature inward modelV2 dive (especially left into oncoming!).
        # If modelV2 tries to dive into the intersection early (>54 deg), hold 0.0 dead straight.
        opp_cap = cfg.osm_approach_max_opp_curv
        inward_cap = cfg.osm_approach_left_max_inward_curv if is_left else cfg.osm_approach_right_max_inward_curv
        if s * model_curv > cfg.osm_approach_hijack_curv:
          approach_curv = 0.0
        elif s > 0.0:
          approach_curv = _clamp(model_curv, -opp_cap, inward_cap)
        else:
          approach_curv = _clamp(model_curv, -inward_cap, opp_cap)
        self._last_cmd_curv = obs.current_curvature
        return self._cmd(obs, override_active=abs(approach_curv - model_curv) > 1e-5, hold_blinker_lat=True,
                         desired_curvature=approach_curv, reason=f"osm_approach_{side_tag}")
      self._turn_arc_started = True
      self._ramp_elapsed_s = 0.0
      self._ramp_start_curv = obs.current_curvature
      self._last_cmd_curv = obs.current_curvature

    # 2. Hard OSM heading cap (exact exit angle + 8 deg margin -> zero overturning)
    signed_psi_deg = s * math.degrees(self._odom_psi)
    if signed_psi_deg >= path.max_yaw_cap_deg:
      return self._lock(obs, "osm_heading_cap")

    # 3. Check early vision + geometry exit lock onto exit street
    rem_deg = s * (path.exit_heading_deg - math.degrees(self._odom_psi))
    vision_aligned = (
      abs(model_curv) <= cfg.osm_lock_max_curv
      and (obs.lane_prob_max >= 0.30 or obs.pos_ystd10 <= 0.14)
    )
    geom_aligned = (self._path_idx >= path.bezier_end_idx and abs(rem_deg) <= 7.0)
    if (rem_deg <= cfg.osm_lock_heading_deg and vision_aligned) or geom_aligned:
      self._osm_lock_s += obs.dt
      if self._osm_lock_s + 1e-9 >= cfg.osm_lock_s:
        return self._lock(obs, "osm_vision_lock")
    else:
      self._osm_lock_s = 0.0

    # 4. 100 Hz closed-loop Pure-Pursuit tracking onto right-hand exit lane
    d_avail = max(cfg.osm_min_setback_m, path.x_apex)
    is_tight_confirm = is_left or (d_avail < 9.5)
    ld_min = cfg.pp_tight_lookahead_m if is_tight_confirm else cfg.pp_min_lookahead_m
    ld = _clamp(ld_min + cfg.pp_lookahead_gain_s * obs.v_ego, ld_min, cfg.pp_max_lookahead_m)
    gx, gy = self._pure_pursuit_target(path, ld)
    dx = gx - self._odom_x
    dy = gy - self._odom_y
    cos_p, sin_p = math.cos(self._odom_psi), math.sin(self._odom_psi)
    local_x = dx * cos_p + dy * sin_p
    local_y = -dx * sin_p + dy * cos_p
    dist_sq = max(local_x * local_x + local_y * local_y, 1.0)
    pp_curv = 2.0 * local_y / dist_sq

    # Adaptive kinematic feasibility bounds: wide right approaches stay gentle (<= 0.112 1/m),
    # left box-pivots & tight stop-line confirms allow up to 0.145 1/m (bounded by 2.6 m/s^2 lat accel).
    if is_left:
      base_max_k = cfg.osm_left_max_kappa
    elif d_avail < 10.5:
      base_max_k = _clamp(1.04 / d_avail, cfg.osm_max_kappa, cfg.osm_tight_max_kappa)
    else:
      base_max_k = cfg.osm_max_kappa
    v_sq = max(obs.v_ego * obs.v_ego, 1.0)
    max_k = min(base_max_k, cfg.max_lat_accel_ms2 / v_sq)
    pp_curv = _clamp(pp_curv, -max_k, max_k)

    # Heading-proportional exit unwind ceiling: prevents Pure-Pursuit from staying pegged
    # at full lock past ~62-70 deg even under odometry offset (only caps inward turn curvature).
    if rem_deg <= cfg.osm_exit_taper_start_deg:
      frac = _clamp(rem_deg / max(cfg.osm_exit_taper_start_deg, 1e-3), 0.0, 1.0)
      exit_cap = max(cfg.osm_exit_taper_min_kappa, max_k * (frac ** cfg.osm_exit_taper_power))
      if s > 0.0:
        pp_curv = min(pp_curv, exit_cap)
      else:
        pp_curv = max(pp_curv, -exit_cap)

    # 5. Smooth vision handoff over final 22 -> 4 deg remaining heading whenever modelV2 is unwinding
    target_curv = pp_curv
    if rem_deg <= cfg.osm_vision_blend_start_deg and obs.model_valid:
      signed_mv = s * model_curv
      signed_pp = s * pp_curv
      # Blend when vision is already unwinding below Pure-Pursuit (or aligned near exit)
      if -0.035 <= signed_mv <= max(signed_pp, cfg.osm_lock_max_curv):
        span = max(cfg.osm_vision_blend_start_deg - cfg.osm_vision_blend_end_deg, 1e-3)
        mv_w = _clamp((cfg.osm_vision_blend_start_deg - rem_deg) / span, 0.0, 1.0)
        clamped_mv = _clamp(model_curv, -max_k, max_k)
        target_curv = (1.0 - mv_w) * pp_curv + mv_w * clamped_mv

    # 6. Vision inner-curb clearance guard + rate-limited tracking (crisp unwind slew rate
    #    prevents wheel from lagging behind the exit taper at 10-15 km/h).
    target_curv = self._apply_curb_guard(obs, target_curv)
    entry_slew = cfg.osm_tight_entry_slew_rate if is_tight_confirm else cfg.osm_entry_slew_rate
    slew_rate = entry_slew if abs(target_curv) >= abs(self._last_cmd_curv) else cfg.osm_unwind_slew_rate
    max_delta = max(slew_rate, 1e-3) * obs.dt
    cmd_curv = self._last_cmd_curv + _clamp(target_curv - self._last_cmd_curv, -max_delta, max_delta)
    self._last_cmd_curv = cmd_curv
    return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                     desired_curvature=cmd_curv, reason=f"osm_turn_{side_tag}")

  def _fallback_step_on_cmd(self, obs: TurnConfirmObservation, model_curv: float) -> TurnConfirmCommand:
    cfg = self.cfg
    s = float(self.side.value)
    side_tag = "r" if self.side == TurnSide.RIGHT else "l"

    # Unmapped left turns get a brief straight forward lead-in so they don't cut into oncoming traffic
    if not self._turn_arc_started:
      lead_in = cfg.fallback_left_lead_in_m if self.side == TurnSide.LEFT else 0.0
      if self._odom_x < lead_in:
        self._last_cmd_curv = obs.current_curvature
        return self._cmd(obs, override_active=False, hold_blinker_lat=True,
                         desired_curvature=model_curv, reason=f"lead_in_{side_tag}")
      self._turn_arc_started = True
      self._ramp_elapsed_s = 0.0
      self._ramp_start_curv = obs.current_curvature
      self._last_cmd_curv = obs.current_curvature

    v_sq = max(obs.v_ego * obs.v_ego, 1.0)
    kappa_max = min(self._kappa_on_mag(), cfg.max_lat_accel_ms2 / v_sq)
    clamped_model_signed = _clamp(s * model_curv, -cfg.max_off_kappa, kappa_max)

    rem_unwind = cfg.max_total_yaw_deg - self.total_yaw_deg
    cap_frac = _clamp(rem_unwind / max(cfg.taper_band_deg, 1e-3), cfg.taper_min_scale, 1.0)
    cap_ceiling = cap_frac * kappa_max

    vision_sees_exit = (
      abs(model_curv) >= 0.005
      or obs.lane_prob_max >= 0.25
      or obs.pos_ystd10 <= cfg.unpainted_lock_max_ystd10
    )
    if vision_sees_exit:
      model_w = _clamp((self.total_yaw_deg - cfg.unwind_start_deg) / max(cfg.unwind_vision_band_deg, 1e-3), 0.0, 1.0)
      blended = (1.0 - model_w) * kappa_max + model_w * clamped_model_signed
      floor_frac = _clamp(rem_unwind / max(cfg.max_total_yaw_deg - cfg.unwind_start_deg, 1e-3), cfg.taper_min_scale, 1.0)
      min_floor = floor_frac * cfg.unwind_floor_ratio * kappa_max
      target_mag = _clamp(max(blended, min_floor), -cfg.max_off_kappa, min(kappa_max, cap_ceiling))
    else:
      target_mag = min(kappa_max, cap_ceiling)

    target_curv = self._apply_curb_guard(obs, s * target_mag)
    cmd_curv = self._smooth_slew(obs, target_curv)
    return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                     desired_curvature=cmd_curv, reason=f"turn_{side_tag}")

  def step(self, obs: TurnConfirmObservation) -> TurnConfirmCommand:
    stalk_now = bool(obs.stalk_confirm)
    stalk_rising = stalk_now and not self._prev_stalk_confirm
    try:
      return self._step_inner(obs, stalk_rising)
    finally:
      self._prev_stalk_confirm = stalk_now

  def _step_inner(self, obs: TurnConfirmObservation, stalk_rising: bool) -> TurnConfirmCommand:
    cfg = self.cfg
    model_curv = self._safe_model_curv(obs)
    active_side, hazards = self._blinker_side(obs)

    # 1. Feature disabled -> always reset cleanly
    if not (cfg.enabled and obs.enabled):
      self.reset()
      return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                       desired_curvature=model_curv, reason="disabled")

    # 2. Invalid / non-finite / stale dt -> fail-passive
    if not self._inputs_valid(obs):
      return self._abort(obs, "invalid_input")

    # 3. Hazards (both blinkers ON simultaneously) -> debounce 0.25s
    if hazards:
      self._hazards_s += obs.dt
      if self._hazards_s + 1e-9 >= cfg.hazards_debounce_s:
        return self._abort(obs, "hazards")
      if self.phase in (TurnConfirmPhase.TURN_HOLD_STOP, TurnConfirmPhase.STEP_ON, TurnConfirmPhase.STEP_OFF):
        return self._cmd(obs, override_active=self._turn_arc_started, hold_blinker_lat=True,
                         desired_curvature=self._last_cmd_curv if self._turn_arc_started else model_curv,
                         reason="hazards_debounce_hold")
      if self.phase == TurnConfirmPhase.INTENT_ARMED:
        return self._armed_straight_cmd(obs, model_curv, "hazards_debounce")
      hold_lat = self.phase == TurnConfirmPhase.LOCKED
      return self._cmd(obs, override_active=False, hold_blinker_lat=hold_lat,
                       desired_curvature=model_curv, reason="hazards_debounce")
    self._hazards_s = 0.0

    # 4. Handle blinker OFF transitions
    if active_side == TurnSide.NONE:
      if self.phase == TurnConfirmPhase.INTENT_ARMED:
        if self._armed_on_s + 1e-9 >= cfg.min_first_blink_s:
          self.phase = TurnConfirmPhase.REFLICK_GAP
          self._gap_s = 0.0
          return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                           desired_curvature=model_curv, reason="reflick_gap_start")
        self.reset()
        return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                         desired_curvature=model_curv, reason="short_blink_reset")

      if self.phase == TurnConfirmPhase.REFLICK_GAP:
        self._gap_s += obs.dt
        if (self._gap_s > cfg.reflick_window_s or obs.v_ego > cfg.v_init_max_ms or
            not obs.lat_ready or not obs.model_valid):
          self.reset()
          return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                           desired_curvature=model_curv, reason="reflick_window_expired")
        return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                         desired_curvature=model_curv, reason="reflick_gap_wait")

      self.reset()
      return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                       desired_curvature=model_curv, reason="blinker_off")

    # Exactly one blinker (LEFT or RIGHT) is ON
    if not self._side_allowed(active_side):
      return self._abort(obs, "side_disabled")
    if not obs.model_valid:
      return self._abort(obs, "model_invalid")
    if not obs.lat_ready:
      return self._abort(obs, "lat_not_ready")
    if self._target_blindspot(obs, active_side):
      return self._abort(obs, "blindspot")

    # 5. Latched fail-passive states (with straight hands-off recovery from armed_manual_steer)
    if self.phase == TurnConfirmPhase.MANUAL_PAUSED and self._reason == "armed_manual_steer":
      straight_hands_off = (
        active_side == self.side
        and obs.v_ego <= cfg.v_init_max_ms
        and abs(obs.current_curvature) <= cfg.max_arm_curvature
        and not obs.steering_pressed
        and abs(obs.steering_torque) < cfg.manual_pause_recover_torque_nm
      )
      if straight_hands_off:
        self._manual_recover_s += obs.dt
        if self._manual_recover_s + 1e-9 >= cfg.manual_pause_recover_s:
          self._arm(active_side)
          self._armed_on_s = max(cfg.min_first_blink_s, cfg.min_stalk_confirm_arm_s)
          side_tag = "right" if self.side == TurnSide.RIGHT else "left"
          return self._armed_straight_cmd(obs, model_curv, f"armed_{side_tag}_wait_confirm")
      else:
        self._manual_recover_s = 0.0
      return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                       desired_curvature=model_curv, reason=self._reason)

    if self.phase in (TurnConfirmPhase.ABORTED, TurnConfirmPhase.MANUAL_PAUSED):
      return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                       desired_curvature=model_curv, reason=self._reason)

    # 6. Latched LOCKED holds pure modelV2 lane-keep until blinker clears
    if self.phase == TurnConfirmPhase.LOCKED:
      if active_side != self.side:
        return self._abort(obs, "opposite_blinker")
      override_reason = self._check_human_override(obs)
      if override_reason is not None:
        return self._abort(obs, override_reason)
      return self._cmd(obs, override_active=False, hold_blinker_lat=True,
                       desired_curvature=model_curv, reason=self._reason)

    # 7. REFLICK_GAP -> 2nd blinker confirms same side or re-arms opposite side
    if self.phase == TurnConfirmPhase.REFLICK_GAP:
      if active_side != self.side:
        if obs.v_ego > cfg.v_init_max_ms:
          self.reset()
          return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                           desired_curvature=model_curv, reason="speed_above_init_max")
        self._arm(active_side)
        return self._armed_straight_cmd(obs, model_curv, "rearmed_opposite_side")

      if obs.v_ego > cfg.v_init_max_ms:
        self.reset()
        return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                         desired_curvature=model_curv, reason="confirm_speed_too_high")
      if abs(obs.current_curvature) > cfg.max_arm_curvature:
        return self._abort(obs, "wheel_already_turned", phase=TurnConfirmPhase.MANUAL_PAUSED)

      at_stop = obs.v_ego < cfg.v_hold_min_ms
      self._start_confirmed_turn(obs, at_standstill=at_stop)
      if at_stop:
        return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                         desired_curvature=obs.current_curvature, reason="confirmed_hold_stop")

    # 8. IDLE -> evaluate 1st blinker arming
    if self.phase == TurnConfirmPhase.IDLE:
      if obs.v_ego > cfg.v_init_max_ms:
        if abs(obs.current_curvature) > cfg.high_speed_turn_curvature:
          return self._abort(obs, "high_speed_manual_steer", phase=TurnConfirmPhase.MANUAL_PAUSED)
        return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                         desired_curvature=model_curv, reason="speed_above_init_max")

      if abs(obs.current_curvature) > cfg.max_arm_curvature:
        return self._abort(obs, "wheel_already_turned", phase=TurnConfirmPhase.MANUAL_PAUSED)

      self._arm(active_side)

    # 9. INTENT_ARMED -> hold clean Desire.none lane-keep waiting for stalk pull-back or 2x blink
    if self.phase == TurnConfirmPhase.INTENT_ARMED:
      if active_side != self.side:
        self._arm(active_side)
      if obs.v_ego > cfg.v_init_max_ms:
        self.reset()
        return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                         desired_curvature=model_curv, reason="speed_rose_above_init_max")
      if self._check_armed_manual_steer(obs):
        return self._abort(obs, "armed_manual_steer", phase=TurnConfirmPhase.MANUAL_PAUSED)
      self._armed_on_s += obs.dt

      if cfg.allow_stalk_confirm and stalk_rising and (self._armed_on_s + 1e-9 >= cfg.min_stalk_confirm_arm_s):
        if abs(obs.current_curvature) > cfg.max_arm_curvature:
          return self._abort(obs, "wheel_already_turned", phase=TurnConfirmPhase.MANUAL_PAUSED)
        at_stop = obs.v_ego < cfg.v_hold_min_ms
        self._start_confirmed_turn(obs, at_standstill=at_stop)
        if at_stop:
          return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                           desired_curvature=obs.current_curvature, reason="confirmed_hold_stop")
      else:
        side_tag = "right" if self.side == TurnSide.RIGHT else "left"
        return self._armed_straight_cmd(obs, model_curv, f"armed_{side_tag}_wait_confirm")

    # 10. Confirmed / Active phases (TURN_HOLD_STOP, STEP_ON): run all active safety guards
    if active_side != self.side:
      return self._abort(obs, "opposite_blinker")
    if obs.v_ego > cfg.v_abort_ms:
      return self._abort(obs, "speed_abort")
    override_reason = self._check_human_override(obs)
    if override_reason is not None:
      return self._abort(obs, override_reason)

    s = float(self.side.value)
    if s * model_curv < -cfg.vision_evasion_curv:
      self._evasion_s += obs.dt
      if self._evasion_s + 1e-9 >= cfg.vision_evasion_s:
        return self._abort(obs, "vision_obstacle_evasion")
    else:
      self._evasion_s = 0.0

    self.wall_time_s += obs.dt
    if self.wall_time_s > cfg.max_wall_time_s:
      return self._abort(obs, "wall_timeout")

    if self.phase == TurnConfirmPhase.TURN_HOLD_STOP:
      if obs.osm_turn is not None and obs.osm_turn is not self._last_osm_turn_obj:
        self._last_osm_turn_obj = obs.osm_turn
        new_path = build_osm_turn_path(obs.osm_turn, self.side, cfg)
        if new_path is not None:
          self._active_osm_path = new_path
      if obs.v_ego < cfg.v_hold_min_ms:
        return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                         desired_curvature=self._last_cmd_curv, reason="confirmed_hold_stop")
      self._start_step_on(self._last_cmd_curv)

    if obs.v_ego < cfg.v_hold_min_ms:
      return self._cmd(obs, override_active=self._turn_arc_started, hold_blinker_lat=True,
                       desired_curvature=self._last_cmd_curv if self._turn_arc_started else model_curv,
                       reason="standstill_hold")

    # 100 Hz midpoint RK2 local odometry integration (strictly paced by driver throttle/brake)
    self.active_time_s += obs.dt
    ds = max(0.0, obs.v_ego) * obs.dt
    self.total_dist_m += ds
    if self.active_time_s > cfg.max_active_time_s:
      return self._abort(obs, "active_timeout")
    if self.total_dist_m > cfg.max_total_dist_m:
      return self._abort(obs, "distance_limit")

    dpsi = obs.yaw_rate_rad_s * obs.dt
    psi_mid = self._odom_psi + 0.5 * dpsi
    self._odom_x += ds * math.cos(psi_mid)
    self._odom_y += ds * math.sin(psi_mid)
    self._odom_psi += dpsi

    dyaw_deg = s * math.degrees(dpsi)
    self.total_yaw_deg = max(0.0, self.total_yaw_deg + dyaw_deg)
    self.step_yaw_deg = self.total_yaw_deg

    # 11. Primary path: OSM SD-Map Geometric Path + 100 Hz Closed-Loop Pure-Pursuit
    if self._active_osm_path is not None:
      return self._osm_step_cmd(obs, model_curv, self._active_osm_path)

    # 12. Fallback path (unmapped driveways/alleys): hard +/-95 deg yaw cap + continuous road-lock
    if self.total_yaw_deg >= cfg.max_total_yaw_deg:
      return self._lock(obs, "yaw_cap_95deg")

    if (self.total_yaw_deg >= cfg.painted_lock_min_yaw_deg and
        obs.lane_prob_max >= cfg.painted_lock_lane_prob and
        abs(model_curv) <= cfg.painted_lock_max_curv):
      self._painted_lock_s += obs.dt
      if self._painted_lock_s + 1e-9 >= cfg.painted_lock_s:
        return self._lock(obs, "road_lock_painted")
    else:
      self._painted_lock_s = 0.0

    if (self.total_yaw_deg >= cfg.unpainted_lock_min_yaw_deg and
        obs.pos_ystd10 <= cfg.unpainted_lock_max_ystd10 and
        abs(model_curv) <= cfg.unpainted_lock_max_curv):
      self._unpainted_lock_s += obs.dt
      if self._unpainted_lock_s + 1e-9 >= cfg.unpainted_lock_s:
        return self._lock(obs, "road_lock_unpainted")
    else:
      self._unpainted_lock_s = 0.0

    return self._fallback_step_on_cmd(obs, model_curv)
