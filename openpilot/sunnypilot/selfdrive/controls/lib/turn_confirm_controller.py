"""Symmetric Left & Right Blinker + Stalk-Pull Turn Controller (Stage 1, custom-c4).

Human-in-the-loop lateral-only turn confirmation protocol hardware-verified on
2023 Tesla Model Y Party CAN (0x311 UI_warning):
  1. 1st Blinker (L or R) at v <= 25 km/h (or braking straight into <= 25 km/h)
     -> INTENT_ARMED: holds uncontaminated Desire.none lane-keep (no premature turn).
  2. Confirmation (blinker stays continuously ON, OR fallback OFF->ON <= 1.5 s):
     - Primary (Tesla A harness, ON + pull): quick left-stalk pull back
       (0x311 UI_warning momentary high-beam flash bits: b6 & 0x0C == 0x04,
       b2 & 0x08 == 0, valid checksum) after >= 0.15 s armed -> TURN_CONFIRMED.
     - Fallback: quick OFF -> ON same-side blinker re-flick within <= 1.5 s.
  3. Driver owns throttle/brake at all times; controller executes a smooth
     continuous bounded turn hard-capped at +/-95 deg calibrated IMU yaw
     (cosine S-curve ramp-in, capped at +/-kappa_turn, 70->95 deg exit taper)
     with continuous vision road-lock early exit and standstill wheel-hold support.

Pure Python state machine with zero cereal/Params/filesystem dependencies.
"""
from dataclasses import dataclass
from enum import Enum
import math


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

  # Symmetric geometry (Tesla Model Y L=2.89m, steerRatio~13)
  # Right turns hug inside curb (~205 deg); left turns cross wider intersection (~162 deg)
  kappa_right: float = 0.095         # 1/m (~205 deg right wheel)
  kappa_left: float = 0.075          # 1/m (~162 deg left wheel, magnitude)
  max_lat_accel_ms2: float = 2.6     # 0.265 g lateral accel cap (gentle entry if confirmed at 20-25 km/h)
  max_off_kappa: float = 0.035       # 1/m (~75 deg) upper curvature clamp during exit blend
  max_total_yaw_deg: float = 95.0    # HARD CAP on cumulative yaw from initialization
  unwind_start_deg: float = 50.0     # begin blending toward exit-street modelV2 at 50 deg yaw
  unwind_vision_band_deg: float = 25.0  # ramp modelV2 exit tracking 0% -> 100% over 50 -> 75 deg
  unwind_floor_ratio: float = 0.40   # gentle anti-stall floor if modelV2 goes blank on unpainted roads
  taper_band_deg: float = 20.0       # cap ceiling smoothly tapers over final 20 deg (75 -> 95 deg)
  taper_min_scale: float = 0.18      # smooth terminal floor so blind turns still reach 95 deg cleanly
  max_curv_slew_rate: float = 0.075  # 1/m/s (~160 deg/s) smooth human-like unwind without EPAS spikes

  # Confirmation timing (0x311 UI_warning stalk pull-back OR fallback OFF -> ON -> OFF -> ON)
  min_first_blink_s: float = 0.05    # reject single-frame CAN glitches before arming gap
  min_stalk_confirm_arm_s: float = 0.15  # reject accidental stalk pull during initial blinker flick
  reflick_window_s: float = 1.50     # max OFF-gap between 1st and 2nd blinker to confirm (fallback)
  hazards_debounce_s: float = 0.25   # reject 100ms 0x311 L<->R stalk-swap overlap; abort real hazards

  # Speed & geometry gates
  v_init_max_ms: float = 6.95        # 25.0 km/h max speed to arm/confirm a turn (allows blink+pull while braking)
  v_abort_ms: float = 8.35           # 30.0 km/h speed runaway abort
  v_hold_min_ms: float = 0.5         # 1.8 km/h standstill hold threshold
  max_arm_curvature: float = 0.020   # ~43 deg wheel; refuse arming if already mid-turn
  high_speed_turn_curvature: float = 0.012  # ~26 deg wheel; latch MANUAL_PAUSED on high-speed curves/slip lanes
  ramp_s: float = 0.85               # smooth cosine S-curve ramp-in duration (zero start/stop jerk)

  # Armed manual-steer yield & hands-off straight recovery
  armed_manual_instant_nm: float = 2.20
  armed_manual_pressed_nm: float = 1.15
  armed_manual_pressed_debounce_s: float = 0.20
  armed_manual_torque_nm: float = 1.45
  armed_manual_debounce_s: float = 0.15
  manual_pause_recover_s: float = 0.40       # auto-rearm if driver goes straight & hands-off before turn
  manual_pause_recover_torque_nm: float = 0.40

  # Opposite-direction light-touch abort (calibrated above 00000252 hands-free EPAS spin inertia)
  opp_abort_torque_nm: float = 1.45
  opp_abort_instant_nm: float = 2.60
  opp_abort_pressed_nm: float = 0.80
  opp_abort_debounce_s: float = 0.15
  opp_abort_pressed_debounce_s: float = 0.10

  # Continuous vision road-lock detector (active throughout confirmed turn; no sawtooth STEP_OFF needed)
  painted_lock_min_yaw_deg: float = 50.0
  painted_lock_lane_prob: float = 0.35
  painted_lock_max_curv: float = 0.025
  painted_lock_s: float = 0.25

  unpainted_lock_min_yaw_deg: float = 65.0
  unpainted_lock_max_ystd10: float = 0.12
  unpainted_lock_max_curv: float = 0.020
  unpainted_lock_s: float = 0.30

  # Vision obstacle evasion veto & hard safety budgets
  vision_evasion_curv: float = 0.025  # magnitude of opposite-direction modelV2 swerve to abort
  vision_evasion_s: float = 0.10
  max_active_time_s: float = 25.0     # moving time budget
  max_wall_time_s: float = 60.0       # total elapsed budget including traffic stops
  max_total_dist_m: float = 45.0      # hard distance budget (covers wide left-turn intersections)
  max_dt_s: float = 0.20              # reject stale dt


@dataclass(frozen=True)
class TurnConfirmObservation:
  dt: float
  enabled: bool
  lat_ready: bool
  v_ego: float
  yaw_rate_rad_s: float              # + = turning right, - = turning left (calibrated_pose.angular_velocity.yaw)
  current_curvature: float           # + = turning right, - = turning left (controlsd self.curvature)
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
  stalk_confirm: bool = False        # 0x311 UI_warning momentary left-stalk pull-back (blinker stays ON)


TESLA_UI_WARNING_ADDR = 0x311
TESLA_UI_WARNING_CHECKSUM_BASE = (TESLA_UI_WARNING_ADDR & 0xFF) + ((TESLA_UI_WARNING_ADDR >> 8) & 0xFF)  # 0x14


def is_tesla_stalk_flash_pull(dat: bytes) -> bool:
  """Detect momentary left-stalk pull-back (flash-to-pass) from raw Bus-0 0x311 UI_warning bytes.

  Hardware-verified across 153 Muscat 2023 Model Y segments:
    - Auto High Beam ON idle:  b6 = 0x4d ((b6 & 0x0C) == 0x0C), b2 bit3 = 1
    - Auto High Beam OFF idle: b6 = 0x41 ((b6 & 0x0C) == 0x00), b2 bit3 = 0
    - Left-stalk pull-back:    b6 = 0x45 ((b6 & 0x0C) == 0x04), b2 bit3 = 0
  """
  if len(dat) < 7:
    return False
  if ((sum(dat[1:7]) + TESLA_UI_WARNING_CHECKSUM_BASE) & 0xFF) != dat[0]:
    return False
  return (dat[6] & 0x0C) == 0x04 and (dat[2] & 0x08) == 0


@dataclass(frozen=True)
class TurnConfirmCommand:
  override_active: bool              # True in TURN_HOLD_STOP / STEP_ON / STEP_OFF -> use desired_curvature
  hold_blinker_lat: bool             # True in INTENT_ARMED / TURN_HOLD_STOP / STEP_ON / STEP_OFF / LOCKED
  desired_curvature: float           # 1/m (equals obs.model_curvature when override_active=False)
  phase: TurnConfirmPhase
  side: TurnSide
  total_yaw_deg: float               # positive magnitude of yaw rotated in confirmed turn direction
  step_index: int
  reason: str


def _clamp(val: float, lo: float, hi: float) -> float:
  return max(lo, min(hi, val))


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
    self._armed_pressed_s = 0.0
    self._manual_recover_s = 0.0
    self._hazards_s = 0.0
    self._evasion_s = 0.0
    self._painted_lock_s = 0.0
    self._unpainted_lock_s = 0.0
    self._prev_stalk_confirm = False
    self._reason = "idle"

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

  def _check_opposite_abort(self, obs: TurnConfirmObservation) -> bool:
    cfg = self.cfg
    # Positive opp_torque always means driver pulling OPPOSITE to the turn direction:
    # RIGHT (s=+1): left torque (+) aborts; LEFT (s=-1): right torque (-) aborts.
    s = float(self.side.value)
    opp_torque = s * obs.steering_torque
    if opp_torque >= cfg.opp_abort_instant_nm:
      return True
    if obs.steering_pressed and opp_torque >= cfg.opp_abort_pressed_nm:
      self._opp_pressed_s += obs.dt
    else:
      self._opp_pressed_s = 0.0
    if self._opp_pressed_s + 1e-9 >= cfg.opp_abort_pressed_debounce_s:
      return True
    if opp_torque >= cfg.opp_abort_torque_nm:
      self._opp_abort_s += obs.dt
    else:
      self._opp_abort_s = 0.0
    return self._opp_abort_s + 1e-9 >= cfg.opp_abort_debounce_s

  def _check_armed_manual_steer(self, obs: TurnConfirmObservation) -> bool:
    """In INTENT_ARMED (1st blinker only), yield cleanly if the driver chooses to steer manually,
    while ignoring brief light hand rests while braking straight into an intersection."""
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

  def _start_confirmed_turn(self, start_curv: float, *, at_standstill: bool) -> None:
    self.total_yaw_deg = 0.0
    self.step_yaw_deg = 0.0
    self.off_dist_m = 0.0
    self.total_dist_m = 0.0
    self.active_time_s = 0.0
    self.wall_time_s = 0.0
    self._evasion_s = 0.0
    self._opp_abort_s = 0.0
    self._opp_pressed_s = 0.0
    self._painted_lock_s = 0.0
    self._unpainted_lock_s = 0.0
    self._ramp_elapsed_s = 0.0
    self._ramp_start_curv = start_curv
    self._last_cmd_curv = start_curv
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
    """Returns (active_side, hazards_active)."""
    if obs.left_blinker and obs.right_blinker:
      return TurnSide.NONE, True
    if obs.right_blinker:
      return TurnSide.RIGHT, False
    if obs.left_blinker:
      return TurnSide.LEFT, False
    return TurnSide.NONE, False

  def _step_on_cmd(self, obs: TurnConfirmObservation, model_curv: float) -> TurnConfirmCommand:
    cfg = self.cfg
    s = float(self.side.value)
    # Physics lateral-accel cap keeps entry smooth when confirmed at 20-25 km/h
    # and opens to full kappa_right/kappa_left as driver slows below ~19 km/h.
    v_sq = max(obs.v_ego * obs.v_ego, 1.0)
    kappa_max = min(self._kappa_on_mag(), cfg.max_lat_accel_ms2 / v_sq)
    clamped_model_signed = _clamp(s * model_curv, -cfg.max_off_kappa, kappa_max)

    # Hard-cap ceiling guarantees smooth taper over final 75 -> 95 deg even if modelV2 spikes high.
    rem_unwind = cfg.max_total_yaw_deg - self.total_yaw_deg
    cap_frac = _clamp(rem_unwind / max(cfg.taper_band_deg, 1e-3), cfg.taper_min_scale, 1.0)
    cap_ceiling = cap_frac * kappa_max

    # Vision-guided exit unwind (50 -> 75 deg): whenever modelV2 sees the exit road (non-zero
    # curvature, visible lane lines, or tight path confidence), smoothly blend onto modelV2
    # instead of holding full lock until 70+ deg. If modelV2 is completely blind/blank
    # (0 curvature + no lanes + high uncertainty), keep cap_ceiling so the 95 deg arc finishes cleanly.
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
    target_curv = s * target_mag

    self._ramp_elapsed_s += obs.dt
    if self._ramp_elapsed_s < cfg.ramp_s:
      alpha = _clamp(self._ramp_elapsed_s / max(cfg.ramp_s, 1e-3), 0.0, 1.0)
      # Smooth cosine ease-in-out S-curve (zero initial/terminal jerk on Tesla EPAS)
      smooth_alpha = 0.5 * (1.0 - math.cos(math.pi * alpha))
      cmd_curv = self._ramp_start_curv + smooth_alpha * (target_curv - self._ramp_start_curv)
    else:
      # Post-ramp slew limit so 50 -> 95 deg exit unwind stays smooth without EPAS inertia spikes
      max_delta = max(cfg.max_curv_slew_rate, 1e-3) * obs.dt
      cmd_curv = self._last_cmd_curv + _clamp(target_curv - self._last_cmd_curv, -max_delta, max_delta)

    self._last_cmd_curv = cmd_curv
    side_tag = "r" if self.side == TurnSide.RIGHT else "l"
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

    # 3. Hazards (both blinkers ON simultaneously) -> debounce 0.25s to ignore 100ms 0x311 L<->R swap overlap
    if hazards:
      self._hazards_s += obs.dt
      if self._hazards_s + 1e-9 >= cfg.hazards_debounce_s:
        return self._abort(obs, "hazards")
      if self.phase in (TurnConfirmPhase.TURN_HOLD_STOP, TurnConfirmPhase.STEP_ON, TurnConfirmPhase.STEP_OFF):
        return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                         desired_curvature=self._last_cmd_curv, reason="hazards_debounce_hold")
      hold_lat = self.phase in (TurnConfirmPhase.INTENT_ARMED, TurnConfirmPhase.LOCKED)
      return self._cmd(obs, override_active=False, hold_blinker_lat=hold_lat,
                       desired_curvature=model_curv, reason="hazards_debounce")
    self._hazards_s = 0.0

    # 4. Handle blinker OFF transitions explicitly so REFLICK_GAP works seamlessly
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

      # In all other phases (IDLE, TURN_HOLD_STOP, STEP_ON, STEP_OFF, LOCKED, ABORTED, MANUAL_PAUSED),
      # turning the blinker OFF resets cleanly to IDLE (hands back to straight Desire.none lane-keep).
      self.reset()
      return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                       desired_curvature=model_curv, reason="blinker_off")

    # From here on, exactly one blinker (LEFT or RIGHT) is ON.
    if not self._side_allowed(active_side):
      return self._abort(obs, "side_disabled")
    if not obs.model_valid:
      return self._abort(obs, "model_invalid")
    if not obs.lat_ready:
      return self._abort(obs, "lat_not_ready")
    if self._target_blindspot(obs, active_side):
      return self._abort(obs, "blindspot")

    # 5. Latched fail-passive states stay paused until blinker clears — EXCEPT when
    #    MANUAL_PAUSED came only from a brief armed_manual_steer hand nudge and the driver
    #    returns straight & hands-off before the turn (auto-recovers to INTENT_ARMED so
    #    a clean blink+pull or OFF->ON double-blink at the intersection isn't swallowed).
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
          self._armed_on_s = cfg.min_stalk_confirm_arm_s
          side_tag = "right" if self.side == TurnSide.RIGHT else "left"
          return self._cmd(obs, override_active=False, hold_blinker_lat=True,
                           desired_curvature=model_curv, reason=f"armed_{side_tag}_wait_confirm")
      else:
        self._manual_recover_s = 0.0
      return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                       desired_curvature=model_curv, reason=self._reason)

    if self.phase in (TurnConfirmPhase.ABORTED, TurnConfirmPhase.MANUAL_PAUSED):
      return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                       desired_curvature=model_curv, reason=self._reason)

    # 6. Latched LOCKED holds pure modelV2 lane-keep until blinker clears (opposite touch or blinker swap aborts)
    if self.phase == TurnConfirmPhase.LOCKED:
      if active_side != self.side:
        return self._abort(obs, "opposite_blinker")
      if self._check_opposite_abort(obs):
        return self._abort(obs, "opposite_touch_abort")
      return self._cmd(obs, override_active=False, hold_blinker_lat=True,
                       desired_curvature=model_curv, reason=self._reason)

    # 7. REFLICK_GAP -> 2nd blinker received! Same side = CONFIRM, opposite side = re-arm new side
    if self.phase == TurnConfirmPhase.REFLICK_GAP:
      if active_side != self.side:
        if obs.v_ego > cfg.v_init_max_ms:
          self.reset()
          return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                           desired_curvature=model_curv, reason="speed_above_init_max")
        self._arm(active_side)
        return self._cmd(obs, override_active=False, hold_blinker_lat=True,
                         desired_curvature=model_curv, reason="rearmed_opposite_side")

      # Same side 2nd blinker within <= 1.5 s -> CONFIRM!
      if obs.v_ego > cfg.v_init_max_ms:
        self.reset()
        return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                         desired_curvature=model_curv, reason="confirm_speed_too_high")
      if abs(obs.current_curvature) > cfg.max_arm_curvature:
        return self._abort(obs, "wheel_already_turned", phase=TurnConfirmPhase.MANUAL_PAUSED)

      at_stop = obs.v_ego < cfg.v_hold_min_ms
      self._start_confirmed_turn(obs.current_curvature, at_standstill=at_stop)
      if at_stop:
        return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                         desired_curvature=obs.current_curvature, reason="confirmed_hold_stop")
      # Fall through to Section 10 (STEP_ON) on this exact tick for zero lag!

    # 8. IDLE -> evaluate 1st blinker arming (allow early straight approach; pause only on high-speed curves/slip lanes)
    if self.phase == TurnConfirmPhase.IDLE:
      if obs.v_ego > cfg.v_init_max_ms:
        if abs(obs.current_curvature) > cfg.high_speed_turn_curvature:
          return self._abort(obs, "high_speed_manual_steer", phase=TurnConfirmPhase.MANUAL_PAUSED)
        return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                         desired_curvature=model_curv, reason="speed_above_init_max")

      if abs(obs.current_curvature) > cfg.max_arm_curvature:
        return self._abort(obs, "wheel_already_turned", phase=TurnConfirmPhase.MANUAL_PAUSED)

      self._arm(active_side)

    # 9. INTENT_ARMED -> hold clean Desire.none lane-keep waiting for left-stalk pull-back (ON + pull) or 2x blink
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

      # Primary confirmation: fresh left-stalk pull-back rising edge while blinker stays continuously ON
      if stalk_rising and (self._armed_on_s + 1e-9 >= cfg.min_stalk_confirm_arm_s):
        if abs(obs.current_curvature) > cfg.max_arm_curvature:
          return self._abort(obs, "wheel_already_turned", phase=TurnConfirmPhase.MANUAL_PAUSED)
        at_stop = obs.v_ego < cfg.v_hold_min_ms
        self._start_confirmed_turn(obs.current_curvature, at_standstill=at_stop)
        if at_stop:
          return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                           desired_curvature=obs.current_curvature, reason="confirmed_hold_stop")
        # Fall through to Section 10 (STEP_ON) on this exact tick for zero lag!
      else:
        side_tag = "right" if self.side == TurnSide.RIGHT else "left"
        return self._cmd(obs, override_active=False, hold_blinker_lat=True,
                         desired_curvature=model_curv, reason=f"armed_{side_tag}_wait_confirm")

    # 10. Confirmed / Active phases (TURN_HOLD_STOP, STEP_ON, STEP_OFF): run all active safety guards
    if active_side != self.side:
      return self._abort(obs, "opposite_blinker")
    if obs.v_ego > cfg.v_abort_ms:
      return self._abort(obs, "speed_abort")
    if self._check_opposite_abort(obs):
      return self._abort(obs, "opposite_touch_abort")

    s = float(self.side.value)
    # Vision opposite-evasion veto: abort if uncontaminated modelV2 swerves AWAY from turn around obstacle
    if s * model_curv < -cfg.vision_evasion_curv:
      self._evasion_s += obs.dt
      if self._evasion_s + 1e-9 >= cfg.vision_evasion_s:
        return self._abort(obs, "vision_obstacle_evasion")
    else:
      self._evasion_s = 0.0

    self.wall_time_s += obs.dt
    if self.wall_time_s > cfg.max_wall_time_s:
      return self._abort(obs, "wall_timeout")

    # Confirmed at standstill (waiting for brake release) -> hold wheel steady, start STEP_ON once rolling
    if self.phase == TurnConfirmPhase.TURN_HOLD_STOP:
      if obs.v_ego < cfg.v_hold_min_ms:
        return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                         desired_curvature=self._last_cmd_curv, reason="confirmed_hold_stop")
      self._start_step_on(self._last_cmd_curv)

    # Standstill freeze mid-turn (e.g. yielding to pedestrian/cross-traffic) -> hold wheel steady
    if obs.v_ego < cfg.v_hold_min_ms:
      return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                       desired_curvature=self._last_cmd_curv, reason="standstill_hold")

    # Moving yaw + distance integration (paced strictly by driver throttle/brake)
    self.active_time_s += obs.dt
    ds = max(0.0, obs.v_ego) * obs.dt
    self.total_dist_m += ds
    if self.active_time_s > cfg.max_active_time_s:
      return self._abort(obs, "active_timeout")
    if self.total_dist_m > cfg.max_total_dist_m:
      return self._abort(obs, "distance_limit")

    dyaw_deg = s * math.degrees(obs.yaw_rate_rad_s * obs.dt)
    self.total_yaw_deg = max(0.0, self.total_yaw_deg + dyaw_deg)

    # Hard +/-95 deg heading cap checked on EVERY active tick
    if self.total_yaw_deg >= cfg.max_total_yaw_deg:
      return self._lock(obs, "yaw_cap_95deg")

    # Continuous vision road-lock detection (active throughout turn — no sawtooth STEP_OFF needed)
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

    # 11. Smooth continuous bounded turn (no mid-turn STEP_OFF whips; tapers 70 -> 95 deg into modelV2)
    self.step_yaw_deg = self.total_yaw_deg
    return self._step_on_cmd(obs, model_curv)
