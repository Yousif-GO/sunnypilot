"""Bounded ON -> OFF -> ON low-speed right-turn controller (custom-c4).

Keeps modelV2 running in uncontaminated Desire.none while alternating bounded
right-turn curvature pulses (STEP_ON, yaw-paced) with short vision road-search
rolls (STEP_OFF, distance-paced), hard-capped at 90 degrees of calibrated IMU
yaw from initialization.

Pure Python state machine with zero cereal/Params/filesystem dependencies so it
is fast to unit test and directly replayable against rlogs.
"""
from dataclasses import dataclass
from enum import Enum
import math


class StepTurnPhase(Enum):
  IDLE = 0
  ARMED = 1
  STEP_ON = 2
  STEP_OFF = 3
  LOCKED = 4
  ABORTED = 5


@dataclass(frozen=True)
class StepTurnConfig:
  enabled: bool = True
  # v2 Muscat-calibrated profile (Tesla Model Y L=2.89m, steerRatio~13 -> ~205 deg wheel, matching 0000024b human turns)
  kappa_on: float = 0.095            # 1/m target right-turn curvature during STEP_ON (~205 deg wheel)
  max_off_kappa: float = 0.035       # 1/m (~75 deg) upper clamp on curvature during STEP_OFF search
  step_yaw_deg: float = 25.0         # clockwise yaw rotation per STEP_ON pulse
  off_dist_m: float = 1.2            # forward roll distance per STEP_OFF search phase
  max_total_yaw_deg: float = 90.0    # HARD CAP on cumulative yaw from initialization
  near_cap_yaw_deg: float = 88.0     # do not start another STEP_OFF/STEP_ON cycle above this
  taper_band_deg: float = 15.0       # linearly taper kappa_on over the last 15 deg (75 -> 90 deg)
  taper_min_scale: float = 0.20      # floor during final degrees so car cleanly reaches 90 deg (no Zeno stall)

  # Speed & geometry gates
  v_init_max_ms: float = 5.0         # 18.0 km/h max speed to arm/initiate a step turn
  v_abort_ms: float = 7.0            # ~25.2 km/h speed runaway abort
  v_hold_min_ms: float = 0.5         # ~1.8 km/h standstill freeze threshold
  max_arm_curvature: float = 0.020   # ~43 deg wheel; refuse arming if already mid-turn
  high_speed_turn_curvature: float = 0.012  # ~26 deg wheel; latch ABORTED above v_init_max only if actually curving (slip lanes)
  ramp_s: float = 0.65               # smooth linear ramp duration across STEP_ON <-> STEP_OFF (no sudden 200 deg/s snap)

  # Option B right-nudge trigger (calibrated to Tesla Model Y EPAS3S torsion bar)
  require_right_nudge: bool = True
  right_nudge_torque_nm: float = -0.65
  right_nudge_pressed_nm: float = -0.50
  right_nudge_neutral_nm: float = -0.40
  right_nudge_debounce_s: float = 0.06

  # Feather-light left-touch abort (above +0.91 Nm EPAS rapid-spin inertia seen on 0000024b seg 7, still 4-8x lighter than hands_on_level>=3)
  left_abort_torque_nm: float = 1.15
  left_abort_instant_nm: float = 1.80
  left_abort_pressed_nm: float = 0.50
  left_abort_debounce_s: float = 0.08

  # Vision road-lock detector (active during STEP_OFF)
  painted_lock_min_yaw_deg: float = 50.0
  painted_lock_lane_prob: float = 0.35
  painted_lock_max_curv: float = 0.025
  painted_lock_s: float = 0.25

  unpainted_lock_min_yaw_deg: float = 65.0
  unpainted_lock_max_ystd10: float = 0.10
  unpainted_lock_max_curv: float = 0.020
  unpainted_lock_s: float = 0.30

  # Obstacle evasion & hard safety budgets
  vision_evasion_curv: float = -0.025  # negative = modelV2 swerving left around obstacle
  vision_evasion_s: float = 0.10
  max_active_time_s: float = 25.0      # moving time budget (allows slow ~3 km/h residential creep)
  max_wall_time_s: float = 60.0        # total elapsed budget including traffic stops
  max_total_dist_m: float = 35.0       # hard distance budget (headroom for softer 0.095 1/m + 0.65s ramps)
  max_dt_s: float = 0.20               # reject stale dt


@dataclass(frozen=True)
class StepTurnObservation:
  dt: float
  enabled: bool
  lat_ready: bool
  v_ego: float
  yaw_rate_rad_s: float              # + = turning right (calibrated_pose.angular_velocity.yaw)
  current_curvature: float           # + = turning right (controlsd self.curvature)
  left_blinker: bool
  right_blinker: bool
  right_blindspot: bool
  steering_pressed: bool
  steering_torque: float             # Nm (+ left / - right)
  model_curvature: float             # uncontaminated Desire.none modelV2.action.desiredCurvature
  model_valid: bool
  lane_prob_max: float               # max(laneLineProbs[1], laneLineProbs[2])
  pos_ystd10: float                  # modelV2.position.yStd[10] (inf if unavailable)


@dataclass(frozen=True)
class StepTurnCommand:
  override_active: bool              # True in STEP_ON / STEP_OFF -> use desired_curvature
  hold_blinker_lat: bool             # True in ARMED / STEP_ON / STEP_OFF / LOCKED -> keep CC.latActive=True
  desired_curvature: float           # 1/m (equals obs.model_curvature when override_active=False)
  phase: StepTurnPhase
  total_yaw_deg: float
  step_index: int
  reason: str


def _clamp(val: float, lo: float, hi: float) -> float:
  return max(lo, min(hi, val))


class StepRightTurnController:
  def __init__(self, cfg: StepTurnConfig | None = None) -> None:
    self.cfg = cfg if cfg is not None else StepTurnConfig()
    self.reset()

  def reset(self) -> None:
    self.phase = StepTurnPhase.IDLE
    self.total_yaw_deg = 0.0
    self.step_yaw_deg = 0.0
    self.off_dist_m = 0.0
    self.total_dist_m = 0.0
    self.active_time_s = 0.0
    self.wall_time_s = 0.0
    self.step_index = 0
    self._ramp_elapsed_s = 0.0
    self._ramp_start_curv = 0.0
    self._last_cmd_curv = 0.0
    self._nudge_primed = False
    self._neutral_s = 0.0
    self._right_nudge_s = 0.0
    self._left_abort_s = 0.0
    self._evasion_s = 0.0
    self._painted_lock_s = 0.0
    self._unpainted_lock_s = 0.0
    self._reason = "idle"

  def _cmd(self, obs: StepTurnObservation, *, override_active: bool, hold_blinker_lat: bool,
           desired_curvature: float, reason: str) -> StepTurnCommand:
    self._reason = reason
    if not math.isfinite(desired_curvature):
      desired_curvature = 0.0
      override_active = False
      hold_blinker_lat = False
    return StepTurnCommand(
      override_active=override_active,
      hold_blinker_lat=hold_blinker_lat,
      desired_curvature=desired_curvature,
      phase=self.phase,
      total_yaw_deg=self.total_yaw_deg,
      step_index=self.step_index,
      reason=reason,
    )

  def _safe_model_curv(self, obs: StepTurnObservation) -> float:
    return obs.model_curvature if math.isfinite(obs.model_curvature) else 0.0

  def _abort(self, obs: StepTurnObservation, reason: str) -> StepTurnCommand:
    self.phase = StepTurnPhase.ABORTED
    self._left_abort_s = 0.0
    self._right_nudge_s = 0.0
    self._evasion_s = 0.0
    return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                     desired_curvature=self._safe_model_curv(obs), reason=reason)

  def _lock(self, obs: StepTurnObservation, reason: str) -> StepTurnCommand:
    self.phase = StepTurnPhase.LOCKED
    self._painted_lock_s = 0.0
    self._unpainted_lock_s = 0.0
    return self._cmd(obs, override_active=False, hold_blinker_lat=True,
                     desired_curvature=self._safe_model_curv(obs), reason=reason)

  def _check_left_abort(self, obs: StepTurnObservation) -> bool:
    cfg = self.cfg
    if obs.steering_torque >= cfg.left_abort_instant_nm:
      return True
    if obs.steering_pressed and obs.steering_torque >= cfg.left_abort_pressed_nm:
      return True
    if obs.steering_torque >= cfg.left_abort_torque_nm:
      self._left_abort_s += obs.dt
    else:
      self._left_abort_s = 0.0
    return self._left_abort_s + 1e-9 >= cfg.left_abort_debounce_s

  def _start_step_on(self, start_curv: float, *, first_step: bool) -> None:
    self.phase = StepTurnPhase.STEP_ON
    if first_step:
      self.total_yaw_deg = 0.0
      self.total_dist_m = 0.0
      self.active_time_s = 0.0
      self.wall_time_s = 0.0
      self.step_index = 1
      self._evasion_s = 0.0
      self._left_abort_s = 0.0
    else:
      self.step_index += 1
    self.step_yaw_deg = 0.0
    self._ramp_elapsed_s = 0.0
    self._ramp_start_curv = start_curv
    self._last_cmd_curv = start_curv

  def _start_step_off(self, start_curv: float) -> None:
    self.phase = StepTurnPhase.STEP_OFF
    self.off_dist_m = 0.0
    self._painted_lock_s = 0.0
    self._unpainted_lock_s = 0.0
    self._ramp_elapsed_s = 0.0
    self._ramp_start_curv = start_curv
    self._last_cmd_curv = start_curv

  def _inputs_valid(self, obs: StepTurnObservation) -> bool:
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

  def step(self, obs: StepTurnObservation) -> StepTurnCommand:
    cfg = self.cfg
    model_curv = self._safe_model_curv(obs)

    # 1. Right blinker OFF always resets cleanly to IDLE (clears ABORTED/LOCKED latches too)
    if not obs.right_blinker:
      self.reset()
      return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                       desired_curvature=model_curv, reason="blinker_off")

    # 2. Feature disabled or invalid/non-finite observations -> fail-passive
    if not (cfg.enabled and obs.enabled):
      self.reset()
      return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                       desired_curvature=model_curv, reason="disabled")

    if not self._inputs_valid(obs):
      return self._abort(obs, "invalid_input")

    # 3. Left blinker, blindspot, model loss, or lat not ready -> fail-passive
    if obs.left_blinker:
      return self._abort(obs, "left_blinker")
    if obs.right_blindspot:
      return self._abort(obs, "right_blindspot")
    if not obs.model_valid:
      return self._abort(obs, "model_invalid")
    if not obs.lat_ready:
      return self._abort(obs, "lat_not_ready")

    # 4. Latched ABORTED stays fail-passive until right blinker turns OFF
    if self.phase == StepTurnPhase.ABORTED:
      return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                       desired_curvature=model_curv, reason=self._reason)

    # 5. Latched LOCKED holds pure modelV2 lane-keep until right blinker clears (left touch still aborts!)
    if self.phase == StepTurnPhase.LOCKED:
      if self._check_left_abort(obs):
        return self._abort(obs, "left_touch_abort")
      return self._cmd(obs, override_active=False, hold_blinker_lat=True,
                       desired_curvature=model_curv, reason=self._reason)

    # 6. IDLE -> evaluate arming (allow early straight blinker approaches; latch ABORTED only on high-speed curves/slip lanes)
    if self.phase == StepTurnPhase.IDLE:
      if obs.v_ego > cfg.v_init_max_ms:
        if abs(obs.current_curvature) > cfg.high_speed_turn_curvature:
          return self._abort(obs, "high_speed_manual_steer")
        return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                         desired_curvature=model_curv, reason="speed_above_init_max")

      if abs(obs.current_curvature) > cfg.max_arm_curvature:
        return self._abort(obs, "wheel_already_turned")

      # Enter ARMED (holds uncontaminated Desire.none lane-keep while approaching corner)
      self.phase = StepTurnPhase.ARMED
      self._nudge_primed = False
      self._neutral_s = 0.0
      self._right_nudge_s = 0.0
      self._left_abort_s = 0.0

    # 7. ARMED -> hold Desire.none lane-keep and wait for Option B right nudge (or auto if Option A)
    if self.phase == StepTurnPhase.ARMED:
      if obs.v_ego > cfg.v_init_max_ms:
        self.phase = StepTurnPhase.IDLE
        return self._cmd(obs, override_active=False, hold_blinker_lat=False,
                         desired_curvature=model_curv, reason="speed_rose_above_init_max")

      if self._check_left_abort(obs):
        return self._abort(obs, "left_touch_abort")

      if not cfg.require_right_nudge:
        if obs.v_ego >= cfg.v_hold_min_ms:
          self._start_step_on(obs.current_curvature, first_step=True)
        else:
          return self._cmd(obs, override_active=False, hold_blinker_lat=True,
                           desired_curvature=model_curv, reason="armed_standstill")
      else:
        # Rising-edge prime: ensure driver was not continuously pulling right before arming
        if not self._nudge_primed:
          if obs.steering_torque > cfg.right_nudge_neutral_nm and not obs.steering_pressed:
            self._neutral_s += obs.dt
            if self._neutral_s + 1e-9 >= cfg.right_nudge_debounce_s:
              self._nudge_primed = True
          else:
            self._neutral_s = 0.0
        else:
          if obs.v_ego >= cfg.v_hold_min_ms:
            pressed_nudge = obs.steering_pressed and obs.steering_torque <= cfg.right_nudge_pressed_nm
            if obs.steering_torque <= cfg.right_nudge_torque_nm:
              self._right_nudge_s += obs.dt
            else:
              self._right_nudge_s = 0.0

            if pressed_nudge or self._right_nudge_s + 1e-9 >= cfg.right_nudge_debounce_s:
              self._start_step_on(obs.current_curvature, first_step=True)
          else:
            self._right_nudge_s = 0.0

        if self.phase == StepTurnPhase.ARMED:
          return self._cmd(obs, override_active=False, hold_blinker_lat=True,
                           desired_curvature=model_curv,
                           reason="armed_wait_nudge" if self._nudge_primed else "armed_priming")

    # 8. Active phases: STEP_ON and STEP_OFF -> run all active safety guards first
    if obs.v_ego > cfg.v_abort_ms:
      return self._abort(obs, "speed_abort")

    if self._check_left_abort(obs):
      return self._abort(obs, "left_touch_abort")

    # Vision obstacle evasion veto: abort if uncontaminated modelV2 swerves left
    if model_curv < cfg.vision_evasion_curv:
      self._evasion_s += obs.dt
      if self._evasion_s + 1e-9 >= cfg.vision_evasion_s:
        return self._abort(obs, "vision_left_evasion")
    else:
      self._evasion_s = 0.0

    self.wall_time_s += obs.dt
    if self.wall_time_s > cfg.max_wall_time_s:
      return self._abort(obs, "wall_timeout")

    # Standstill freeze: driver stopped mid-turn for traffic/pedestrian -> hold wheel steady
    if obs.v_ego < cfg.v_hold_min_ms:
      return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                       desired_curvature=self._last_cmd_curv, reason="standstill_hold")

    # Moving integration (distance- and yaw-paced so driver throttle controls turn pace naturally)
    self.active_time_s += obs.dt
    ds = max(0.0, obs.v_ego) * obs.dt
    self.total_dist_m += ds
    if self.active_time_s > cfg.max_active_time_s:
      return self._abort(obs, "active_timeout")
    if self.total_dist_m > cfg.max_total_dist_m:
      return self._abort(obs, "distance_limit")

    dyaw_deg = math.degrees(obs.yaw_rate_rad_s * obs.dt)
    self.total_yaw_deg = max(0.0, self.total_yaw_deg + dyaw_deg)

    # Hard 90.0 deg heading cap checked on EVERY active tick
    if self.total_yaw_deg >= cfg.max_total_yaw_deg:
      return self._lock(obs, "yaw_cap_90deg")

    # 9. STEP_ON: bounded right-turn step (30 deg of yaw per step, tapered 75 -> 90 deg)
    if self.phase == StepTurnPhase.STEP_ON:
      self.step_yaw_deg = max(0.0, self.step_yaw_deg + dyaw_deg)
      if self.step_yaw_deg >= cfg.step_yaw_deg and self.total_yaw_deg < cfg.near_cap_yaw_deg:
        self._start_step_off(self._last_cmd_curv)
      else:
        remaining_deg = cfg.max_total_yaw_deg - self.total_yaw_deg
        taper = _clamp(remaining_deg / max(cfg.taper_band_deg, 1e-3), cfg.taper_min_scale, 1.0)
        target_curv = max(model_curv, cfg.kappa_on * taper)
        self._ramp_elapsed_s += obs.dt
        alpha = _clamp(self._ramp_elapsed_s / max(cfg.ramp_s, 1e-3), 0.0, 1.0)
        cmd_curv = self._ramp_start_curv + alpha * (target_curv - self._ramp_start_curv)
        self._last_cmd_curv = cmd_curv
        return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                         desired_curvature=cmd_curv, reason=f"step_on_{self.step_index}")

    # 10. STEP_OFF: vision road-search & curb-clearing roll (1.5 m forward distance)
    self.off_dist_m += ds

    # Continuous road-lock detection during STEP_OFF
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

    # Completed OFF search roll without road lock -> enter next STEP_ON (or lock if already near 90 deg)
    if self.off_dist_m >= cfg.off_dist_m:
      if self.total_yaw_deg >= cfg.near_cap_yaw_deg:
        return self._lock(obs, "yaw_near_cap_after_off")
      self._start_step_on(self._last_cmd_curv, first_step=False)
      remaining_deg = cfg.max_total_yaw_deg - self.total_yaw_deg
      taper = _clamp(remaining_deg / max(cfg.taper_band_deg, 1e-3), cfg.taper_min_scale, 1.0)
      target_curv = max(model_curv, cfg.kappa_on * taper)
      self._ramp_elapsed_s += obs.dt
      alpha = _clamp(self._ramp_elapsed_s / max(cfg.ramp_s, 1e-3), 0.0, 1.0)
      cmd_curv = self._ramp_start_curv + alpha * (target_curv - self._ramp_start_curv)
      self._last_cmd_curv = cmd_curv
      return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                       desired_curvature=cmd_curv, reason=f"step_on_{self.step_index}")

    # Smoothly unwind to uncontaminated modelV2 clamped gently so nose clears curb & scans exit road
    search_curv = min(model_curv, cfg.max_off_kappa)
    self._ramp_elapsed_s += obs.dt
    alpha = _clamp(self._ramp_elapsed_s / max(cfg.ramp_s, 1e-3), 0.0, 1.0)
    cmd_curv = self._ramp_start_curv + alpha * (search_curv - self._ramp_start_curv)
    self._last_cmd_curv = cmd_curv
    return self._cmd(obs, override_active=True, hold_blinker_lat=True,
                     desired_curvature=cmd_curv, reason=f"step_off_{self.step_index}")
