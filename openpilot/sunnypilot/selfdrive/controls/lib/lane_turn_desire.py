"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.cereal import custom

from openpilot.common.constants import CV
from openpilot.common.params import Params

TurnDirection = custom.ModelDataV2SP.TurnDirection

LANE_CHANGE_SPEED_MIN = 20 * CV.MPH_TO_MS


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
  def __init__(self, desire_helper):
    self.DH = desire_helper
    self.turn_direction = TurnDirection.none
    self.params = Params()
    self.lane_turn_value = get_lane_turn_speed_limit_ms(self.params)
    self.param_read_counter = 0
    self.enabled = self.params.get_bool("LaneTurnDesire")

  def read_params(self):
    self.enabled = self.params.get_bool("LaneTurnDesire")
    self.lane_turn_value = get_lane_turn_speed_limit_ms(self.params)

  def update_params(self) -> None:
    if self.param_read_counter % 50 == 0:
      self.read_params()
    self.param_read_counter += 1

  def update_lane_turn(self, blindspot_left: bool, blindspot_right: bool, left_blinker: bool, right_blinker: bool, v_ego: float) -> None:
    # custom-c4: right turns only; left turns stay manual (left blinker pauses latActive in controlsd)
    if is_right_turn_authorized(True, self.lane_turn_value, left_blinker, right_blinker, blindspot_right, v_ego):
      self.turn_direction = TurnDirection.turnRight
    else:
      self.turn_direction = TurnDirection.none

  def get_turn_direction(self):
    if not self.enabled:
      return TurnDirection.none
    return self.turn_direction
