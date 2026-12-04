import os
from pathlib import Path
import tempfile
from unittest import mock

from openpilot.cereal import log, custom
from openpilot.common.params import Params
from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase

from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper, LaneChangeState, LaneChangeDirection
from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt
from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_desire import (
  LANE_CHANGE_SPEED_MIN,
  STAGE2_MAX_TURN_SPEED_MS,
  LaneTurnController,
  is_right_turn_authorized,
  is_stage2_desire_enabled,
  resolve_stage2_turn_direction,
)
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeMode


TurnDirection = custom.ModelDataV2SP.TurnDirection


class TestLaneTurnDesire(OpenpilotTestCase):
  @parameterized.expand([
    (True, False, 5, False, False, TurnDirection.none),  # custom-c4: left turns stay permanently manual
    (False, True, 6, False, False, TurnDirection.none),  # custom-c4: StepRightTurnController owns right turns; model stays Desire.none
    (True, False, 9, False, False, TurnDirection.none),
    (True, False, 7, True, False, TurnDirection.none),
    (False, True, 6, False, True, TurnDirection.none),
    (False, False, 5, False, False, TurnDirection.none),
    (True, True, 5, False, False, TurnDirection.none),
  ])
  def test_lane_turn_desire_conditions(self, left_blinker, right_blinker, v_ego, blindspot_left, blindspot_right, expected):
    dh = DesireHelper()
    controller = LaneTurnController(dh)
    controller.enabled = True
    controller.lane_turn_value = LANE_CHANGE_SPEED_MIN
    controller.turn_direction = TurnDirection.none
    controller.update_lane_turn(blindspot_left, blindspot_right, left_blinker, right_blinker, v_ego)
    assert controller.get_turn_direction() == expected

  def test_lane_turn_desire_disabled(self):
    dh = DesireHelper()
    controller = LaneTurnController(dh)
    controller.enabled = False
    controller.lane_turn_value = LANE_CHANGE_SPEED_MIN
    controller.turn_direction = TurnDirection.none
    controller.update_lane_turn(False, False, False, True, 7)
    assert controller.get_turn_direction() == TurnDirection.none

  def test_lane_turn_keeps_model_desire_uncontaminated(self):
    dh = DesireHelper()
    controller = LaneTurnController(dh)
    controller.enabled = True
    controller.lane_turn_value = LANE_CHANGE_SPEED_MIN
    controller.turn_direction = TurnDirection.none
    # left blinker never emits turnLeft
    controller.update_lane_turn(False, False, True, False, 5)
    assert controller.get_turn_direction() == TurnDirection.none
    # right blinker also keeps model in Desire.none so StepRightTurnController gets clean STEP_OFF road search
    controller.update_lane_turn(False, False, False, True, 6)
    assert controller.get_turn_direction() == TurnDirection.none
    # no turn
    controller.update_lane_turn(False, False, False, False, 7)
    assert controller.get_turn_direction() == TurnDirection.none

  @parameterized.expand([
    (8.93, TurnDirection.none),
    (8.96, TurnDirection.none),
    (8.95, TurnDirection.none),
  ])
  def test_lane_turn_desire_speed_boundary(self, v_ego, expected):
    dh = DesireHelper()
    controller = LaneTurnController(dh)
    controller.enabled = True
    controller.lane_turn_value = LANE_CHANGE_SPEED_MIN
    controller.turn_direction = TurnDirection.none
    controller.update_lane_turn(True, False, False, True, v_ego)
    assert controller.get_turn_direction() == expected

  def test_controls_ext_right_turn_authorization_fail_closed(self):
    class FakeSM:
      def __init__(self, alive, valid, cs):
        self.alive = {'modelDataV2SP': alive}
        self.valid = {'modelDataV2SP': valid}
        self._cs = cs

      def __getitem__(self, key):
        assert key == 'carState'
        return self._cs

    ext = ControlsExt.__new__(ControlsExt)
    ext.lane_turn_desire_enabled = True
    ext.lane_turn_speed_limit_ms = LANE_CHANGE_SPEED_MIN

    right_cs = DummyCarState(vEgo=5.0, rightBlinker=True)
    left_cs = DummyCarState(vEgo=5.0, leftBlinker=True)
    fast_right_cs = DummyCarState(vEgo=10.0, rightBlinker=True)
    bsm_right_cs = DummyCarState(vEgo=5.0, rightBlinker=True, rightBlindspot=True)

    assert ext.is_right_turn_authorized(FakeSM(True, True, right_cs)) is True
    assert ext.is_right_turn_authorized(FakeSM(False, True, right_cs)) is False
    assert ext.is_right_turn_authorized(FakeSM(True, False, right_cs)) is False
    assert ext.is_right_turn_authorized(FakeSM(True, True, left_cs)) is False
    assert ext.is_right_turn_authorized(FakeSM(True, True, fast_right_cs)) is False
    assert ext.is_right_turn_authorized(FakeSM(True, True, bsm_right_cs)) is False
    assert is_right_turn_authorized(False, LANE_CHANGE_SPEED_MIN, False, True, False, 5.0) is False


class DummyCarState:
  def __init__(self, vEgo=0, leftBlinker=False, rightBlinker=False, leftBlindspot=False, rightBlindspot=False,
               steeringPressed=False, steeringTorque=0, brakePressed=False):
    self.vEgo = vEgo
    self.leftBlinker = leftBlinker
    self.rightBlinker = rightBlinker
    self.leftBlindspot = leftBlindspot
    self.rightBlindspot = rightBlindspot
    self.steeringPressed = steeringPressed
    self.steeringTorque = steeringTorque
    self.brakePressed = brakePressed


def set_lane_turn_params():
  params = Params()
  params.put("LaneTurnDesire", True)
  params.put("LaneTurnValue", 20.0)


class TestDesireHelperIntegration(OpenpilotTestCase):
  @parameterized.expand([
    # Low-speed turns stay Desire.none in DesireHelper (StepRightTurnController handles right turns in controlsd)
    (DummyCarState(vEgo=5, leftBlinker=True, rightBlinker=False, leftBlindspot=False, rightBlindspot=False), True, 1.0,
     log.Desire.none),
    (DummyCarState(vEgo=7, leftBlinker=False, rightBlinker=True, leftBlindspot=False, rightBlindspot=False), True, 1.0,
     log.Desire.none),
    # Lane change desire only (no turn desires)
    (DummyCarState(vEgo=9, leftBlinker=True, rightBlinker=False, leftBlindspot=False, rightBlindspot=False,
                   steeringPressed=True, steeringTorque=1), True, 1.0, log.Desire.laneChangeLeft),
    (DummyCarState(vEgo=9, leftBlinker=False, rightBlinker=True, leftBlindspot=False, rightBlindspot=False,
                   steeringPressed=True, steeringTorque=-1), True, 1.0, log.Desire.laneChangeRight),
    # No desire (inactive)
    (DummyCarState(vEgo=9, leftBlinker=False, rightBlinker=False), False, 1.0, log.Desire.none),
    (DummyCarState(vEgo=4, leftBlinker=False, rightBlinker=False), True, 1.0, log.Desire.none),  # No blinkers? no desire!
  ], names=["carstate", "lateral_active", "lane_change_prob", "expected_desire"])
  def test_desire_helper_integration(self, carstate, lateral_active, lane_change_prob, expected_desire, set_lane_turn_params):
    dh = DesireHelper()
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    for _ in range(10):
      dh.update(carstate, lateral_active, lane_change_prob,
                left_edge_detected=False, right_edge_detected=False)
    assert dh.desire == expected_desire

  def test_nudge_overrides_edge_detection(self, set_lane_turn_params):
    """Manual steering nudge should override road edge detection and allow lane change."""
    dh = DesireHelper()
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    carstate = DummyCarState(vEgo=15, leftBlinker=True, steeringPressed=True, steeringTorque=1)
    for _ in range(10):
      dh.update(carstate, True, 1.0, left_edge_detected=True, right_edge_detected=False)
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting
    assert dh.lane_change_direction == LaneChangeDirection.left
    assert dh.desire == log.Desire.laneChangeLeft

  def test_nudge_does_not_override_bsm(self, set_lane_turn_params):
    """Manual steering nudge must NOT override BSM blindspot detection."""
    dh = DesireHelper()
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    carstate = DummyCarState(vEgo=15, leftBlinker=True, leftBlindspot=True, steeringPressed=True, steeringTorque=1)
    for _ in range(10):
      dh.update(carstate, True, 1.0, left_edge_detected=False, right_edge_detected=False)
    assert dh.lane_change_state == LaneChangeState.preLaneChange
    assert dh.desire == log.Desire.none

  def test_edge_blocks_auto_lane_change(self, set_lane_turn_params):
    """Road edge detection should still block auto (nudgeless) lane changes."""
    dh = DesireHelper()
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGELESS
    dh.alc.param_read_counter = 1
    carstate = DummyCarState(vEgo=15, leftBlinker=True)
    for _ in range(10):
      dh.update(carstate, True, 1.0, left_edge_detected=True, right_edge_detected=False)
    assert dh.lane_change_state == LaneChangeState.preLaneChange
    assert dh.desire == log.Desire.none

  def test_auto_lane_change_allowed_without_edge(self, set_lane_turn_params):
    """Auto lane change should proceed when no edge and no BSM detected."""
    dh = DesireHelper()
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGELESS
    dh.alc.param_read_counter = 1
    carstate = DummyCarState(vEgo=15, leftBlinker=True)
    for _ in range(10):
      dh.update(carstate, True, 1.0, left_edge_detected=False, right_edge_detected=False)
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting
    assert dh.desire == log.Desire.laneChangeLeft

  def test_right_edge_does_not_block_left_lane_change(self, set_lane_turn_params):
    """Edge on opposite side should not affect lane change direction."""
    dh = DesireHelper()
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGELESS
    dh.alc.param_read_counter = 1
    carstate = DummyCarState(vEgo=15, leftBlinker=True)
    for _ in range(10):
      dh.update(carstate, True, 1.0, left_edge_detected=False, right_edge_detected=True)
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting
    assert dh.desire == log.Desire.laneChangeLeft


class TestStage2MuscatDesireOptIn(OpenpilotTestCase):
  def test_default_off_preserves_none(self):
    assert resolve_stage2_turn_direction(False, STAGE2_MAX_TURN_SPEED_MS, False, True, False, False, 4.0) == TurnDirection.none
    assert resolve_stage2_turn_direction(False, STAGE2_MAX_TURN_SPEED_MS, True, False, False, False, 4.0) == TurnDirection.none

  def test_opt_in_emits_left_and_right_below_cap(self):
    assert resolve_stage2_turn_direction(True, 8.9, False, True, False, False, 4.5) == TurnDirection.turnRight
    assert resolve_stage2_turn_direction(True, 8.9, True, False, False, False, 4.5) == TurnDirection.turnLeft

  def test_opt_in_blocks_hazards_blindspot_and_high_speed(self):
    # Hazards (both blinkers ON)
    assert resolve_stage2_turn_direction(True, 8.9, True, True, False, False, 4.0) == TurnDirection.none
    # Blindspot active
    assert resolve_stage2_turn_direction(True, 8.9, False, True, False, True, 4.0) == TurnDirection.none
    assert resolve_stage2_turn_direction(True, 8.9, True, False, True, False, 4.0) == TurnDirection.none
    # Speed >= 25 km/h cap (6.95 m/s) even if lane_turn_value_ms is higher
    assert resolve_stage2_turn_direction(True, 8.9, False, True, False, False, 7.0) == TurnDirection.none
    # Respects lower lane_turn_value_ms
    assert resolve_stage2_turn_direction(True, 5.0, True, False, False, False, 5.2) == TurnDirection.none

  def test_is_stage2_desire_enabled_env_and_flag(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = Path(tmpdir)
      flag = tmp_path / "enable_desire"
      with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("MUSCAT_STAGE2_DESIRE", None)
        assert is_stage2_desire_enabled(str(flag)) is False
        flag.write_text("1")
        assert is_stage2_desire_enabled(str(flag)) is True
        os.environ["MUSCAT_STAGE2_DESIRE"] = "0"
        assert is_stage2_desire_enabled(str(flag)) is False
        os.environ["MUSCAT_STAGE2_DESIRE"] = "1"
        assert is_stage2_desire_enabled(str(tmp_path / "missing")) is True
