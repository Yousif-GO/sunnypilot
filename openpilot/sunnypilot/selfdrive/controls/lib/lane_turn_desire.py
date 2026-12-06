"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import os
from openpilot.cereal import custom

from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import (
  ROUTE_REPLAY_DESIRE_PATH,
  read_replay_desire_state,
)

TurnDirection = custom.ModelDataV2SP.TurnDirection

LANE_CHANGE_SPEED_MIN = 20 * CV.MPH_TO_MS
STAGE2_MAX_TURN_SPEED_MS = 8.50  # 30.6 km/h urban cornering cap (matches 19 mph LaneTurnValue, below 20 mph lane change)
STAGE2_OVERRIDE_TORQUE_NM = 1.8  # Immediate driver override torque threshold (Tesla STEER_THRESHOLD is 1.0 Nm)
STAGE2_OVERRIDE_HOLD_TICKS = 15  # 0.15 s @ 100 Hz sustained steeringPressed debounce for light wheel touches
STAGE2_DESIRE_FLAG_PATH = "/data/media/0/muscat_stage2/enable_desire"
STAGE2_STEER_FLAG_PATH = "/data/media/0/muscat_stage2/enable_steer"


def _read_bool_env(name: str) -> bool | None:
  val = os.environ.get(name, "").strip().lower()
  if val in ("1", "true", "yes"):
    return True
  if val in ("0", "false", "no"):
    return False
  return None


def is_stage2_desire_enabled(flag_path: str = STAGE2_DESIRE_FLAG_PATH) -> bool:
  """Opt-in gate for Stage 2 vision-embedding Desire injection (default OFF)."""
  env_override = _read_bool_env("MUSCAT_STAGE2_DESIRE")
  if env_override is not None:
    return env_override
  return os.path.exists(flag_path)


def is_stage2_steer_enabled(flag_path: str = STAGE2_STEER_FLAG_PATH,
                            desire_flag_path: str = STAGE2_DESIRE_FLAG_PATH) -> bool:
  """Opt-in gate for Stage 2 active blinker-turn steering in controlsd (default OFF)."""
  if not is_stage2_desire_enabled(desire_flag_path):
    return False
  env_override = _read_bool_env("MUSCAT_STAGE2_STEER")
  if env_override is not None:
    return env_override
  return os.path.exists(flag_path)


def should_allow_stage2_turn_steer(stage2_steer_enabled: bool, lane_turn_desire_enabled: bool,
                                   lane_turn_value_ms: float, left_blinker: bool, right_blinker: bool,
                                   blindspot_left: bool, blindspot_right: bool, v_ego: float,
                                   model_valid: bool) -> bool:
  """Fail-closed authorization for active Stage 2 turn steering on single-blinker city corners."""
  if not (stage2_steer_enabled and lane_turn_desire_enabled and model_valid):
    return False
  return resolve_stage2_turn_direction(
    True, lane_turn_value_ms, left_blinker, right_blinker, blindspot_left, blindspot_right, v_ego,
  ) != TurnDirection.none


def is_stage2_driver_override(steering_pressed: bool, steering_torque: float,
                              prev_pressed_ticks: int,
                              torque_thresh_nm: float = STAGE2_OVERRIDE_TORQUE_NM,
                              hold_ticks: int = STAGE2_OVERRIDE_HOLD_TICKS) -> tuple[bool, int]:
  """Debounce sub-1.8 Nm pre-corner touches while yielding immediately on firm torque or sustained hold."""
  if abs(float(steering_torque)) >= torque_thresh_nm:
    return True, max(int(prev_pressed_ticks) + 1, hold_ticks)
  if steering_pressed:
    ticks = int(prev_pressed_ticks) + 1
    return ticks >= hold_ticks, ticks
  return False, 0


def update_stage2_blinker_pause(blinker_active: bool, steering_angle_deg: float,
                                steering_pressed: bool, lat_ready: bool,
                                stage2_turn_allowed: bool, prev_manual_hold: bool,
                                prev_stage2_turn_active: bool,
                                release_angle_deg: float = 35.0,
                                stage2_steer_enabled: bool = False) -> tuple[bool, bool, bool]:
  """Arbitrate blinker pause between manual turns and opt-in Stage 2 steering.

  Returns (blinker_pause, manual_hold, stage2_turn_active). Any driver override
  (steering_pressed=True) during an active Stage 2 turn yields immediately to manual
  hold until blinkers clear and steering unwinds within +/-release_angle_deg.
  """
  if not lat_ready and not blinker_active:
    return False, False, False

  if prev_manual_hold:
    if blinker_active or abs(steering_angle_deg) > release_angle_deg:
      return True, True, False
    return False, False, False

  if (stage2_turn_allowed or prev_stage2_turn_active) and steering_pressed:
    return True, True, False

  if blinker_active:
    if stage2_turn_allowed:
      return False, False, True
    # When Stage 2 steer is enabled and driver signals early while approaching straight
    # (e.g. decelerating 36 -> 28 km/h), pause lateral without latching manual_hold so
    # Stage 2 arms as soon as speed drops below cap. Still latch manual_hold on driver
    # override, large manual steer angle, or mid-turn safety abort.
    if (stage2_steer_enabled and not prev_stage2_turn_active and
        not steering_pressed and abs(steering_angle_deg) <= release_angle_deg):
      return True, False, False
    return True, True, False

  if prev_stage2_turn_active and abs(steering_angle_deg) > release_angle_deg:
    return False, False, True
  return False, False, False


def resolve_stage2_turn_direction(stage2_enabled: bool, lane_turn_value_ms: float,
                                  left_blinker: bool, right_blinker: bool,
                                  blindspot_left: bool, blindspot_right: bool,
                                  v_ego: float) -> custom.ModelDataV2SP.TurnDirection:
  """Pure resolver emitting TurnDirection for Stage 2 fine-tuned policies when explicitly opted in.

  Default-OFF preserves uncontaminated Desire.none for Stage 1 StepRightTurnController.
  """
  if not stage2_enabled:
    return TurnDirection.none
  one_blinker = bool(left_blinker) != bool(right_blinker)
  if not one_blinker:
    return TurnDirection.none
  max_speed_ms = min(float(lane_turn_value_ms), STAGE2_MAX_TURN_SPEED_MS)
  if float(v_ego) >= max_speed_ms or float(v_ego) < 0.0:
    return TurnDirection.none
  if right_blinker and not blindspot_right:
    return TurnDirection.turnRight
  if left_blinker and not blindspot_left:
    return TurnDirection.turnLeft
  return TurnDirection.none


def get_lane_turn_speed_limit_ms(params: Params) -> float:
  value = float(params.get("LaneTurnValue", return_default=True)) * CV.MPH_TO_MS
  return min(float(LANE_CHANGE_SPEED_MIN), value)


def is_right_turn_authorized(enabled: bool, lane_turn_value_ms: float,
                             left_blinker: bool, right_blinker: bool,
                             right_blindspot: bool, v_ego: float) -> bool:
  """Single source of truth for right-turn-only lateral authorization.

  Shared by LaneTurnController (20 Hz in modeld / modeld_v2) and controlsd (100 Hz)
  so right-blinker activation causes zero 50 ms EPAS dropout and zero logic drift.
  Unprotected left turns across oncoming traffic stay permanently manual on
  radar-less Tesla Model Y HW3.
  """
  return bool(enabled and right_blinker and not left_blinker and
              not right_blindspot and v_ego < lane_turn_value_ms)


class LaneTurnController:
  def __init__(self, desire_helper, replay_desire_path=ROUTE_REPLAY_DESIRE_PATH):
    self.DH = desire_helper
    self.turn_direction = TurnDirection.none
    self.params = Params()
    self.lane_turn_value = get_lane_turn_speed_limit_ms(self.params)
    self.param_read_counter = 0
    self.enabled = self.params.get_bool("LaneTurnDesire")
    self.stage2_desire_enabled = is_stage2_desire_enabled()
    self._replay_desire_path = replay_desire_path

  def read_params(self):
    self.enabled = self.params.get_bool("LaneTurnDesire")
    self.lane_turn_value = get_lane_turn_speed_limit_ms(self.params)
    self.stage2_desire_enabled = is_stage2_desire_enabled()

  def update_params(self) -> None:
    if self.param_read_counter % 50 == 0:
      self.read_params()
    self.param_read_counter += 1

  def update_lane_turn(self, blindspot_left: bool, blindspot_right: bool, left_blinker: bool, right_blinker: bool, v_ego: float) -> None:
    # Route Replay Desire override & Stage 2 suppression when Replay owns turn / shadow check
    replay_dir, suppress_stage2 = read_replay_desire_state(self._replay_desire_path)
    if replay_dir != TurnDirection.none:
      bsm_blocked = (replay_dir == TurnDirection.turnRight and blindspot_right) or (
        replay_dir == TurnDirection.turnLeft and blindspot_left
      )
      max_speed_ms = min(float(self.lane_turn_value), STAGE2_MAX_TURN_SPEED_MS)
      if not bsm_blocked and 0.0 <= float(v_ego) < max_speed_ms:
        self.turn_direction = replay_dir
        return
      if suppress_stage2:
        self.turn_direction = TurnDirection.none
        return
    elif suppress_stage2:
      self.turn_direction = TurnDirection.none
      return

    # custom-c4: Default OFF keeps modeld / modeld_v2 in uncontaminated Desire.none.
    # Only emits TurnDirection.turnLeft/turnRight when MUSCAT_STAGE2_DESIRE=1 or flag file exists.
    if not self.enabled:
      self.turn_direction = TurnDirection.none
      return
    self.turn_direction = resolve_stage2_turn_direction(
      self.stage2_desire_enabled, self.lane_turn_value,
      left_blinker, right_blinker, blindspot_left, blindspot_right, v_ego,
    )

  def get_turn_direction(self):
    if self.turn_direction != TurnDirection.none and (self.enabled or read_replay_desire_state(self._replay_desire_path)[0] != TurnDirection.none):
      return self.turn_direction
    return TurnDirection.none
