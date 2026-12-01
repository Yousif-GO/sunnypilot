import math
from types import SimpleNamespace
import unittest

from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt
from openpilot.sunnypilot.selfdrive.controls.lib.step_right_turn import (
  StepRightTurnController,
  StepTurnConfig,
  StepTurnObservation,
  StepTurnPhase,
)


def make_obs(**overrides) -> StepTurnObservation:
  base = dict(
    dt=0.01,
    enabled=True,
    lat_ready=True,
    v_ego=2.8,  # ~10.1 km/h
    yaw_rate_rad_s=0.0,
    current_curvature=0.0,
    left_blinker=False,
    right_blinker=True,
    right_blindspot=False,
    steering_pressed=False,
    steering_torque=0.0,
    model_curvature=0.0,
    model_valid=True,
    lane_prob_max=0.02,
    pos_ystd10=0.14,
  )
  base.update(overrides)
  return StepTurnObservation(**base)


def prime_and_trigger(ctrl: StepRightTurnController, v_ego: float = 2.8) -> None:
  # Arm and prime neutral torque (100ms), then apply light rightward nudge (-0.75 Nm for 70ms)
  for _ in range(10):
    cmd = ctrl.step(make_obs(v_ego=v_ego, steering_torque=0.0))
    assert cmd.phase == StepTurnPhase.ARMED
    assert cmd.hold_blinker_lat is True
    assert cmd.override_active is False
  for _ in range(7):
    cmd = ctrl.step(make_obs(v_ego=v_ego, steering_torque=-0.75))
  assert cmd.phase == StepTurnPhase.STEP_ON


class TestStepRightTurnController(unittest.TestCase):
  def test_option_b_waits_for_right_nudge_and_holds_lane_keep(self):
    ctrl = StepRightTurnController()
    # Approach for 3 seconds with right blinker at 10 km/h without nudging -> stays ARMED in Desire.none lane-keep
    for _ in range(300):
      cmd = ctrl.step(make_obs(v_ego=2.8, steering_torque=0.1, model_curvature=0.002))
      self.assertEqual(cmd.phase, StepTurnPhase.ARMED)
      self.assertTrue(cmd.hold_blinker_lat)
      self.assertFalse(cmd.override_active)
      self.assertAlmostEqual(cmd.desired_curvature, 0.002)

    # Light rightward nudge triggers STEP_ON cleanly
    for _ in range(7):
      cmd = ctrl.step(make_obs(v_ego=2.8, steering_torque=-0.75))
    self.assertEqual(cmd.phase, StepTurnPhase.STEP_ON)
    self.assertTrue(cmd.override_active)
    self.assertTrue(cmd.hold_blinker_lat)
    self.assertEqual(cmd.step_index, 1)

  def test_full_on_off_on_bicycle_simulation_hard_capped_at_90_deg(self):
    ctrl = StepRightTurnController()
    prime_and_trigger(ctrl, v_ego=2.8)

    v = 2.8
    curv = 0.0
    x, y, psi = 0.0, 0.0, 0.0
    phases_seen = []
    steps_seen = set()

    for _ in range(1500):
      yaw_rate = v * curv
      cmd = ctrl.step(make_obs(
        v_ego=v,
        yaw_rate_rad_s=yaw_rate,
        current_curvature=curv,
        model_curvature=0.0,
        lane_prob_max=0.02,  # unpainted, uncertain -> forces full ON/OFF/ON to 90 deg cap
        pos_ystd10=0.15,
      ))
      if not phases_seen or phases_seen[-1] != cmd.phase:
        phases_seen.append(cmd.phase)
      if cmd.step_index:
        steps_seen.add(cmd.step_index)
      if cmd.phase == StepTurnPhase.LOCKED:
        break
      # Simple first-order steering actuator lag (~0.15s)
      curv += (cmd.desired_curvature - curv) * (0.01 / 0.15)
      psi += v * curv * 0.01
      x += v * math.cos(psi) * 0.01
      y += v * math.sin(psi) * 0.01

    self.assertEqual(cmd.phase, StepTurnPhase.LOCKED)
    self.assertEqual(cmd.reason, "yaw_cap_90deg")
    self.assertFalse(cmd.override_active)
    self.assertTrue(cmd.hold_blinker_lat)
    # Must alternate 25 deg ON / 1.2 m OFF across 4 steps -> LOCKED at 90 deg hard cap
    self.assertEqual(phases_seen, [
      StepTurnPhase.STEP_ON,
      StepTurnPhase.STEP_OFF,
      StepTurnPhase.STEP_ON,
      StepTurnPhase.STEP_OFF,
      StepTurnPhase.STEP_ON,
      StepTurnPhase.STEP_OFF,
      StepTurnPhase.STEP_ON,
      StepTurnPhase.LOCKED,
    ])
    self.assertEqual(steps_seen, {1, 2, 3, 4})
    self.assertGreaterEqual(math.degrees(psi), 89.5)
    self.assertLessEqual(math.degrees(psi), 92.5)
    # Verify realistic Muscat 90-degree corner footprint (~12-20m with softer 0.095 1/m + 0.65s ramps)
    self.assertGreater(x, 10.0)
    self.assertLess(x, 22.0)
    self.assertGreater(y, 10.0)
    self.assertLess(y, 22.0)

    # Stays latched LOCKED while blinker remains ON (never triggers a second turn!)
    for _ in range(50):
      cmd2 = ctrl.step(make_obs(v_ego=2.8, steering_torque=-1.5, steering_pressed=True))
      self.assertEqual(cmd2.phase, StepTurnPhase.LOCKED)
      self.assertFalse(cmd2.override_active)

    # Blinker OFF resets cleanly to IDLE
    cmd3 = ctrl.step(make_obs(right_blinker=False))
    self.assertEqual(cmd3.phase, StepTurnPhase.IDLE)

  def test_early_road_lock_painted_lanes_in_step_off(self):
    ctrl = StepRightTurnController()
    prime_and_trigger(ctrl, v_ego=2.5)
    v = 2.5
    curv = 0.0
    locked_cmd = None

    for _ in range(1200):
      yaw_rate = v * curv
      # Once past 50 deg (Step 2 OFF), simulated camera sees crisp painted lanes & straight model path
      sees_new_road = ctrl.total_yaw_deg >= 50.0
      cmd = ctrl.step(make_obs(
        v_ego=v,
        yaw_rate_rad_s=yaw_rate,
        current_curvature=curv,
        model_curvature=0.008 if sees_new_road else 0.0,
        lane_prob_max=0.62 if sees_new_road else 0.02,
        pos_ystd10=0.05 if sees_new_road else 0.14,
      ))
      if cmd.phase == StepTurnPhase.LOCKED:
        locked_cmd = cmd
        break
      curv += (cmd.desired_curvature - curv) * (0.01 / 0.15)

    self.assertIsNotNone(locked_cmd)
    assert locked_cmd is not None
    self.assertEqual(locked_cmd.reason, "road_lock_painted")
    self.assertLess(locked_cmd.total_yaw_deg, 75.0)
    self.assertIn(locked_cmd.step_index, (2, 3))

  def test_early_road_lock_unpainted_muscat_road_in_step_off(self):
    ctrl = StepRightTurnController(StepTurnConfig(step_yaw_deg=35.0))
    prime_and_trigger(ctrl, v_ego=2.5)
    v = 2.5
    curv = 0.0
    locked_cmd = None

    for _ in range(1200):
      yaw_rate = v * curv
      # Past 70 deg (Step 2 OFF), unpainted road has lane_prob=0.04 but tight yStd10=0.07 & straight model_curv
      aligned = ctrl.total_yaw_deg >= 68.0
      cmd = ctrl.step(make_obs(
        v_ego=v,
        yaw_rate_rad_s=yaw_rate,
        current_curvature=curv,
        model_curvature=0.005 if aligned else 0.0,
        lane_prob_max=0.04,
        pos_ystd10=0.07 if aligned else 0.15,
      ))
      if cmd.phase == StepTurnPhase.LOCKED:
        locked_cmd = cmd
        break
      curv += (cmd.desired_curvature - curv) * (0.01 / 0.15)

    self.assertIsNotNone(locked_cmd)
    assert locked_cmd is not None
    self.assertEqual(locked_cmd.reason, "road_lock_unpainted")
    self.assertGreaterEqual(locked_cmd.total_yaw_deg, 65.0)
    self.assertLess(locked_cmd.total_yaw_deg, 85.0)

  def test_standstill_freezes_progress_and_holds_wheel(self):
    ctrl = StepRightTurnController()
    prime_and_trigger(ctrl, v_ego=2.5)
    # Run 0.5s of STEP_ON
    for _ in range(50):
      cmd = ctrl.step(make_obs(v_ego=2.5, yaw_rate_rad_s=0.25))
    held_curv = cmd.desired_curvature
    yaw_before = cmd.total_yaw_deg
    active_t_before = ctrl.active_time_s
    self.assertGreater(held_curv, 0.05)

    # Driver stops for pedestrian for 5.0 seconds
    for _ in range(500):
      stop_cmd = ctrl.step(make_obs(v_ego=0.0, yaw_rate_rad_s=0.0))
      self.assertEqual(stop_cmd.phase, StepTurnPhase.STEP_ON)
      self.assertEqual(stop_cmd.reason, "standstill_hold")
      self.assertTrue(stop_cmd.override_active)
      self.assertTrue(stop_cmd.hold_blinker_lat)
      self.assertAlmostEqual(stop_cmd.desired_curvature, held_curv)

    self.assertAlmostEqual(ctrl.total_yaw_deg, yaw_before)
    self.assertAlmostEqual(ctrl.active_time_s, active_t_before)

    # Driver rolls again -> resumes seamlessly
    resume_cmd = ctrl.step(make_obs(v_ego=2.2, yaw_rate_rad_s=0.22))
    self.assertEqual(resume_cmd.phase, StepTurnPhase.STEP_ON)
    self.assertGreater(resume_cmd.total_yaw_deg, yaw_before)

  def test_left_touch_abort_ignores_brief_epas_noise_and_latches(self):
    ctrl = StepRightTurnController()
    prime_and_trigger(ctrl, v_ego=2.5)

    # +0.91 Nm EPAS rapid-spin inertia noise (measured on 0000024b seg 7) does NOT false-abort
    for _ in range(15):
      cmd = ctrl.step(make_obs(v_ego=2.5, steering_torque=0.95, yaw_rate_rad_s=0.2))
      self.assertEqual(cmd.phase, StepTurnPhase.STEP_ON)
    cmd = ctrl.step(make_obs(v_ego=2.5, steering_torque=0.1, yaw_rate_rad_s=0.2))
    self.assertEqual(cmd.phase, StepTurnPhase.STEP_ON)

    # Sustained light leftward touch (+1.20 Nm for 80ms) aborts immediately and pauses latActive
    for _ in range(8):
      cmd = ctrl.step(make_obs(v_ego=2.5, steering_torque=1.20, yaw_rate_rad_s=0.2))
    self.assertEqual(cmd.phase, StepTurnPhase.ABORTED)
    self.assertEqual(cmd.reason, "left_touch_abort")
    self.assertFalse(cmd.override_active)
    self.assertFalse(cmd.hold_blinker_lat)

    # Stays latched ABORTED until blinker clears
    for _ in range(30):
      cmd2 = ctrl.step(make_obs(v_ego=2.5, steering_torque=-1.0))
      self.assertEqual(cmd2.phase, StepTurnPhase.ABORTED)
      self.assertFalse(cmd2.hold_blinker_lat)

    # Clearing blinker resets cleanly
    cmd3 = ctrl.step(make_obs(right_blinker=False))
    self.assertEqual(cmd3.phase, StepTurnPhase.IDLE)

  def test_early_blinker_straight_approach_arms_below_18kph(self):
    ctrl = StepRightTurnController()
    # Mimic 0000024b segs 2/4/6: flick right blinker early at 35 km/h while holding wheel straight (-3 deg)
    for _ in range(50):
      cmd = ctrl.step(make_obs(v_ego=9.5, steering_pressed=True, steering_torque=-1.3, current_curvature=0.0015))
      self.assertEqual(cmd.phase, StepTurnPhase.IDLE)
      self.assertFalse(cmd.hold_blinker_lat)

    # Brake straight down to 14 km/h -> arms cleanly without premature high_speed_manual_steer abort!
    for _ in range(10):
      cmd = ctrl.step(make_obs(v_ego=3.9, steering_pressed=False, steering_torque=0.0, current_curvature=0.001))
      self.assertEqual(cmd.phase, StepTurnPhase.ARMED)
      self.assertTrue(cmd.hold_blinker_lat)

    # Light right nudge at corner mouth now triggers STEP_ON
    for _ in range(7):
      cmd = ctrl.step(make_obs(v_ego=3.5, steering_torque=-0.75, current_curvature=0.001))
    self.assertEqual(cmd.phase, StepTurnPhase.STEP_ON)

  def test_instant_left_tug_and_vision_left_evasion_abort(self):
    ctrl = StepRightTurnController()
    prime_and_trigger(ctrl, v_ego=2.5)
    # Single-frame +1.9 Nm tug aborts in 10ms
    cmd = ctrl.step(make_obs(v_ego=2.5, steering_torque=1.9))
    self.assertEqual(cmd.phase, StepTurnPhase.ABORTED)
    self.assertEqual(cmd.reason, "left_touch_abort")

    # Vision left-evasion veto (-0.04 1/m for 100ms)
    ctrl.reset()
    prime_and_trigger(ctrl, v_ego=2.5)
    for _ in range(10):
      cmd = ctrl.step(make_obs(v_ego=2.5, model_curvature=-0.04))
    self.assertEqual(cmd.phase, StepTurnPhase.ABORTED)
    self.assertEqual(cmd.reason, "vision_left_evasion")
    self.assertFalse(cmd.hold_blinker_lat)

  def test_slip_lane_high_speed_manual_steer_never_reengages_at_low_speed(self):
    ctrl = StepRightTurnController()
    # Mimic 00000243 seg 22: enter curved slip lane at 35 km/h steering right manually, then slow to 10 km/h
    for _ in range(50):
      cmd = ctrl.step(make_obs(v_ego=9.5, steering_pressed=True, steering_torque=-1.5, current_curvature=0.022))
      self.assertFalse(cmd.hold_blinker_lat)
      self.assertFalse(cmd.override_active)

    # Speed drops below 15 km/h while still holding blinker -> stays ABORTED, never grabs wheel!
    for _ in range(100):
      cmd = ctrl.step(make_obs(v_ego=2.5, steering_pressed=True, steering_torque=-1.2, current_curvature=0.024))
      self.assertEqual(cmd.phase, StepTurnPhase.ABORTED)
      self.assertFalse(cmd.hold_blinker_lat)
      self.assertFalse(cmd.override_active)

  def test_safety_guards_bsm_left_blinker_speed_nan_and_stale_dt(self):
    # Right blindspot aborts
    ctrl = StepRightTurnController()
    prime_and_trigger(ctrl)
    cmd = ctrl.step(make_obs(right_blindspot=True))
    self.assertEqual(cmd.phase, StepTurnPhase.ABORTED)
    self.assertEqual(cmd.reason, "right_blindspot")

    # Left blinker aborts
    ctrl.reset()
    prime_and_trigger(ctrl)
    cmd = ctrl.step(make_obs(left_blinker=True))
    self.assertEqual(cmd.phase, StepTurnPhase.ABORTED)
    self.assertEqual(cmd.reason, "left_blinker")

    # Speed runaway (> 7.0 m/s) aborts
    ctrl.reset()
    prime_and_trigger(ctrl)
    cmd = ctrl.step(make_obs(v_ego=7.5))
    self.assertEqual(cmd.phase, StepTurnPhase.ABORTED)
    self.assertEqual(cmd.reason, "speed_abort")

    # NaN / stale dt fail-passive
    ctrl.reset()
    prime_and_trigger(ctrl)
    cmd = ctrl.step(make_obs(yaw_rate_rad_s=float("nan")))
    self.assertEqual(cmd.phase, StepTurnPhase.ABORTED)
    self.assertEqual(cmd.reason, "invalid_input")

    ctrl.reset()
    prime_and_trigger(ctrl)
    cmd = ctrl.step(make_obs(dt=0.5))
    self.assertEqual(cmd.phase, StepTurnPhase.ABORTED)
    self.assertEqual(cmd.reason, "invalid_input")

  def test_controls_ext_adapter_uses_imu_and_fails_closed_when_model_dead(self):
    class FakeSM:
      def __init__(self, alive, valid, cs, mv):
        self.alive = {'modelV2': alive}
        self.valid = {'modelV2': valid}
        self._data = {'carState': cs, 'modelV2': mv}

      def __getitem__(self, key):
        return self._data[key]

    ext = ControlsExt.__new__(ControlsExt)
    ext.lane_turn_desire_enabled = True
    ext.step_right_turn = StepRightTurnController(StepTurnConfig(require_right_nudge=False))
    ext._prev_step_turn_phase = StepTurnPhase.IDLE

    cs = SimpleNamespace(
      vEgo=2.5, leftBlinker=False, rightBlinker=True, rightBlindspot=False,
      steeringPressed=False, steeringTorque=0.0,
    )
    mv = SimpleNamespace(
      laneLineProbs=[0.0, 0.05, 0.05, 0.0],
      position=SimpleNamespace(yStd=[0.12] * 33),
      action=SimpleNamespace(desiredCurvature=0.005),
    )
    pose = SimpleNamespace(angular_velocity=SimpleNamespace(yaw=0.35))

    # Model dead -> fail-closed
    cmd_dead = ext.update_step_right_turn(FakeSM(False, True, cs, mv), 0.01, True, 0.0, pose)
    self.assertEqual(cmd_dead.phase, StepTurnPhase.ABORTED)
    self.assertFalse(cmd_dead.hold_blinker_lat)

    # Reset blinker then run with valid model -> triggers STEP_ON and integrates IMU yaw
    ext.step_right_turn.reset()
    cmd_live = ext.update_step_right_turn(FakeSM(True, True, cs, mv), 0.01, True, 0.0, pose)
    self.assertEqual(cmd_live.phase, StepTurnPhase.STEP_ON)
    self.assertTrue(cmd_live.override_active)
    self.assertGreater(cmd_live.total_yaw_deg, 0.15)

    # Empty laneLineProbs / yStd at startup do not raise IndexError
    mv_empty = SimpleNamespace(
      laneLineProbs=[],
      position=SimpleNamespace(yStd=[]),
      action=SimpleNamespace(desiredCurvature=0.0),
    )
    cmd_empty = ext.update_step_right_turn(FakeSM(True, True, cs, mv_empty), 0.01, True, 0.0, None)
    self.assertEqual(cmd_empty.phase, StepTurnPhase.STEP_ON)


if __name__ == "__main__":
  unittest.main()
