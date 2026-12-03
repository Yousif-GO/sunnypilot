import math
from types import SimpleNamespace
import unittest

from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt
from openpilot.sunnypilot.selfdrive.controls.lib.osm_turn_planner import (
  OsmTurnGeometry,
  OsmTurnPlanner,
  _OsmTileIndex,
  _OsmWay,
)
from openpilot.sunnypilot.selfdrive.controls.lib.turn_confirm_controller import (
  TurnConfirmConfig,
  TurnConfirmController,
  TurnConfirmObservation,
  TurnConfirmPhase,
  TurnSide,
  is_tesla_stalk_flash_pull,
)


def make_obs(**overrides) -> TurnConfirmObservation:
  base = dict(
    dt=0.01,
    enabled=True,
    lat_ready=True,
    v_ego=2.8,  # ~10.1 km/h
    yaw_rate_rad_s=0.0,
    current_curvature=0.0,
    left_blinker=False,
    right_blinker=False,
    left_blindspot=False,
    right_blindspot=False,
    steering_pressed=False,
    steering_torque=0.0,
    model_curvature=0.0,
    model_valid=True,
    lane_prob_max=0.02,
    pos_ystd10=0.14,
  )
  base.update(overrides)
  return TurnConfirmObservation(**base)


def double_blink_confirm(ctrl: TurnConfirmController, side: TurnSide, v_ego: float = 2.8,
                         on1_ticks: int = 25, gap_ticks: int = 30, osm_turn: OsmTurnGeometry | None = None):
  """Simulate 1st blinker ON (>=0.20s) -> brief OFF gap (<= 0.85s) -> 2nd same-side blinker ON."""
  rb = side == TurnSide.RIGHT
  lb = side == TurnSide.LEFT
  for _ in range(on1_ticks):
    cmd = ctrl.step(make_obs(v_ego=v_ego, right_blinker=rb, left_blinker=lb, osm_turn=osm_turn))
    assert cmd.phase == TurnConfirmPhase.INTENT_ARMED
    assert cmd.override_active is False
    assert cmd.hold_blinker_lat is True
  for _ in range(gap_ticks):
    cmd = ctrl.step(make_obs(v_ego=v_ego, right_blinker=False, left_blinker=False, osm_turn=osm_turn))
    assert cmd.phase == TurnConfirmPhase.REFLICK_GAP
    assert cmd.override_active is False
  return ctrl.step(make_obs(v_ego=v_ego, right_blinker=rb, left_blinker=lb, osm_turn=osm_turn))


class TestTurnConfirmController(unittest.TestCase):
  def test_single_blinker_left_or_right_only_arms_never_turns(self):
    for side in (TurnSide.RIGHT, TurnSide.LEFT):
      ctrl = TurnConfirmController()
      rb = side == TurnSide.RIGHT
      lb = side == TurnSide.LEFT
      # Even waiting 30 seconds at a stop line or slow approach NEVER turns on 1st blinker
      for _ in range(3000):
        cmd = ctrl.step(make_obs(v_ego=2.5, right_blinker=rb, left_blinker=lb, model_curvature=0.002))
        self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
        self.assertEqual(cmd.side, side)
        self.assertTrue(cmd.hold_blinker_lat)
        self.assertFalse(cmd.override_active)
        self.assertAlmostEqual(cmd.desired_curvature, 0.002)

  def test_reflick_window_expiry_and_opposite_side_rearm(self):
    ctrl = TurnConfirmController()
    # 1st right blinker ON (0.3s) -> OFF for 1.6s (> 1.5s window) -> 2nd right blinker only re-arms
    for _ in range(30):
      ctrl.step(make_obs(right_blinker=True))
    for _ in range(160):
      ctrl.step(make_obs())
    self.assertEqual(ctrl.phase, TurnConfirmPhase.IDLE)
    cmd = ctrl.step(make_obs(right_blinker=True))
    self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
    self.assertFalse(cmd.override_active)

    # Opposite side during REFLICK_GAP re-arms new side, never confirms old side
    for _ in range(25):
      ctrl.step(make_obs(right_blinker=True))
    for _ in range(20):
      ctrl.step(make_obs())
    self.assertEqual(ctrl.phase, TurnConfirmPhase.REFLICK_GAP)
    cmd_opp = ctrl.step(make_obs(left_blinker=True))
    self.assertEqual(cmd_opp.phase, TurnConfirmPhase.INTENT_ARMED)
    self.assertEqual(cmd_opp.side, TurnSide.LEFT)
    self.assertFalse(cmd_opp.override_active)

  def test_full_right_turn_double_blink_bicycle_sim_capped_at_95_deg(self):
    ctrl = TurnConfirmController()
    cmd = double_blink_confirm(ctrl, TurnSide.RIGHT, v_ego=2.8)
    self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    self.assertEqual(cmd.side, TurnSide.RIGHT)

    v = 2.8
    curv = 0.0
    x = y = psi = 0.0
    phases_seen = [cmd.phase]
    for _ in range(2000):
      curv += (cmd.desired_curvature - curv) * (0.01 / 0.15)
      psi += v * curv * 0.01
      x += v * math.cos(psi) * 0.01
      y += v * math.sin(psi) * 0.01
      cmd = ctrl.step(make_obs(
        v_ego=v, yaw_rate_rad_s=v * curv, current_curvature=curv,
        right_blinker=True, lane_prob_max=0.02, pos_ystd10=0.15,
      ))
      if phases_seen[-1] != cmd.phase:
        phases_seen.append(cmd.phase)
      if cmd.phase == TurnConfirmPhase.LOCKED:
        break

    self.assertEqual(cmd.phase, TurnConfirmPhase.LOCKED)
    self.assertEqual(cmd.reason, "yaw_cap_95deg")
    # Smooth continuous bounded turn: ZERO mid-turn STEP_OFF whips
    self.assertEqual(phases_seen, [TurnConfirmPhase.STEP_ON, TurnConfirmPhase.LOCKED])
    self.assertGreaterEqual(math.degrees(psi), 94.5)
    self.assertLessEqual(math.degrees(psi), 97.0)
    self.assertGreater(x, 10.0)
    self.assertGreater(y, 12.0)

  def test_full_left_turn_double_blink_bicycle_sim_capped_at_minus_95_deg(self):
    ctrl = TurnConfirmController()
    cmd = double_blink_confirm(ctrl, TurnSide.LEFT, v_ego=3.0)
    self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    self.assertEqual(cmd.side, TurnSide.LEFT)
    # Fallback unmapped left turn starts with a 3.0m straight lead-in (does not cut into oncoming lane)
    self.assertEqual(cmd.reason, "lead_in_l")

    v = 3.0
    curv = 0.0
    x = y = psi = 0.0
    phases_seen = [cmd.phase]
    min_curv = 0.0
    for _ in range(2500):
      curv += (cmd.desired_curvature - curv) * (0.01 / 0.15)
      min_curv = min(min_curv, curv)
      psi += v * curv * 0.01
      x += v * math.cos(psi) * 0.01
      y += v * math.sin(psi) * 0.01
      cmd = ctrl.step(make_obs(
        v_ego=v, yaw_rate_rad_s=v * curv, current_curvature=curv,
        left_blinker=True, lane_prob_max=0.02, pos_ystd10=0.15,
      ))
      if phases_seen[-1] != cmd.phase:
        phases_seen.append(cmd.phase)
      if cmd.phase == TurnConfirmPhase.LOCKED:
        break

    self.assertEqual(cmd.phase, TurnConfirmPhase.LOCKED)
    self.assertEqual(cmd.reason, "yaw_cap_95deg")
    self.assertEqual(phases_seen, [TurnConfirmPhase.STEP_ON, TurnConfirmPhase.LOCKED])
    # Left turn uses negative curvature (~-0.085) and negative yaw (~-95 deg)
    self.assertLess(min_curv, -0.070)
    self.assertGreater(min_curv, -0.095)
    self.assertLessEqual(math.degrees(psi), -94.5)
    self.assertGreaterEqual(math.degrees(psi), -97.0)
    # Clears stop line (lead-in + arc: x > 13m, y < -12m)
    self.assertGreater(x, 13.0)
    self.assertLess(y, -12.0)

  def test_confirm_from_full_stop_holds_straight_then_rolls_into_turn(self):
    ctrl = TurnConfirmController()
    # Driver stopped at red light / STOP sign (v = 0.0), does 2x left blinker confirm
    cmd = double_blink_confirm(ctrl, TurnSide.LEFT, v_ego=0.0)
    self.assertEqual(cmd.phase, TurnConfirmPhase.TURN_HOLD_STOP)
    self.assertEqual(cmd.reason, "confirmed_hold_stop")
    self.assertTrue(cmd.override_active)
    self.assertTrue(cmd.hold_blinker_lat)
    self.assertAlmostEqual(cmd.desired_curvature, 0.0)  # zero dry-steering at standstill

    # Hold stopped for 3 seconds -> wheels stay straight, timers stay clean
    for _ in range(300):
      cmd = ctrl.step(make_obs(v_ego=0.0, left_blinker=True))
      self.assertEqual(cmd.phase, TurnConfirmPhase.TURN_HOLD_STOP)
      self.assertAlmostEqual(cmd.desired_curvature, 0.0)

    # Driver releases brake and rolls (v = 1.5 m/s) -> enters STEP_ON (4.5m lead-in then left arc)
    cmd_roll = ctrl.step(make_obs(v_ego=1.5, left_blinker=True))
    self.assertEqual(cmd_roll.phase, TurnConfirmPhase.STEP_ON)
    self.assertEqual(cmd_roll.step_index, 1)
    for _ in range(350):  # roll > 4.5m lead-in -> arcs left smoothly
      cmd_roll = ctrl.step(make_obs(v_ego=1.5, left_blinker=True))
    self.assertLess(cmd_roll.desired_curvature, 0.0)

  def test_armed_manual_steer_yields_in_either_direction(self):
    # Right blinker armed, driver chooses to manually steer RIGHT -> yields cleanly (no wheel fight!)
    ctrl = TurnConfirmController()
    for _ in range(10):
      ctrl.step(make_obs(right_blinker=True))
    for _ in range(15):
      cmd = ctrl.step(make_obs(right_blinker=True, steering_torque=-1.55))
    self.assertEqual(cmd.phase, TurnConfirmPhase.MANUAL_PAUSED)
    self.assertFalse(cmd.hold_blinker_lat)

    # Left blinker armed, driver chooses to manually steer LEFT -> yields cleanly
    ctrl.reset()
    for _ in range(10):
      ctrl.step(make_obs(left_blinker=True))
    for _ in range(15):
      cmd = ctrl.step(make_obs(left_blinker=True, steering_torque=+1.55))
    self.assertEqual(cmd.phase, TurnConfirmPhase.MANUAL_PAUSED)
    self.assertFalse(cmd.hold_blinker_lat)

    # Reproduces 00000257--5: if driver goes straight & hands-off (>= 0.40s) before turning,
    # armed_manual_steer auto-recovers to INTENT_ARMED so OFF->ON double-blink confirms cleanly!
    for _ in range(40):
      cmd = ctrl.step(make_obs(v_ego=1.5, left_blinker=True, steering_torque=0.0, steering_pressed=False, current_curvature=0.0))
    self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
    self.assertEqual(cmd.side, TurnSide.LEFT)
    for _ in range(25):
      cmd = ctrl.step(make_obs(v_ego=1.3, left_blinker=False))
    self.assertEqual(cmd.phase, TurnConfirmPhase.REFLICK_GAP)
    cmd_go = ctrl.step(make_obs(v_ego=1.3, left_blinker=True))
    self.assertEqual(cmd_go.phase, TurnConfirmPhase.STEP_ON)
    self.assertEqual(cmd_go.side, TurnSide.LEFT)

  def test_symmetric_opposite_torque_abort_vision_evasion_bsm_and_hazards(self):
    # RIGHT turn: +1.25 Nm transient EPAS spin inertia ignored; +1.55 Nm sustained (150ms) aborts
    ctrl = TurnConfirmController()
    double_blink_confirm(ctrl, TurnSide.RIGHT)
    for _ in range(15):
      cmd = ctrl.step(make_obs(right_blinker=True, steering_torque=+1.25))
      self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    # Short 80ms +1.70 Nm EPAS inertial bounce ignored; sustained 150ms +1.55 Nm aborts
    for _ in range(8):
      cmd = ctrl.step(make_obs(right_blinker=True, steering_torque=+1.70))
      self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    ctrl.step(make_obs(right_blinker=True, steering_torque=0.0))
    for _ in range(15):
      cmd = ctrl.step(make_obs(right_blinker=True, steering_torque=+1.55))
    self.assertEqual(cmd.phase, TurnConfirmPhase.ABORTED)
    self.assertEqual(cmd.reason, "opposite_touch_abort")

    # LEFT turn: -1.25 Nm EPAS noise ignored, -1.55 Nm sustained (150ms) or -2.65 Nm instant aborts
    ctrl.reset()
    double_blink_confirm(ctrl, TurnSide.LEFT)
    for _ in range(15):
      cmd = ctrl.step(make_obs(left_blinker=True, steering_torque=-1.25))
      self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    for _ in range(15):
      cmd = ctrl.step(make_obs(left_blinker=True, steering_torque=-1.55))
    self.assertEqual(cmd.phase, TurnConfirmPhase.ABORTED)
    self.assertEqual(cmd.reason, "opposite_touch_abort")

    ctrl.reset()
    double_blink_confirm(ctrl, TurnSide.LEFT)
    cmd = ctrl.step(make_obs(left_blinker=True, steering_torque=-2.65))
    self.assertEqual(cmd.phase, TurnConfirmPhase.ABORTED)
    self.assertEqual(cmd.reason, "opposite_touch_abort")

    # Vision opposite-evasion during LEFT turn: modelV2 swerving RIGHT (+0.04) aborts
    ctrl.reset()
    double_blink_confirm(ctrl, TurnSide.LEFT)
    for _ in range(10):
      cmd = ctrl.step(make_obs(left_blinker=True, model_curvature=+0.04))
    self.assertEqual(cmd.phase, TurnConfirmPhase.ABORTED)
    self.assertEqual(cmd.reason, "vision_obstacle_evasion")

    # Left BSM aborts LEFT turn
    ctrl.reset()
    double_blink_confirm(ctrl, TurnSide.LEFT)
    cmd = ctrl.step(make_obs(left_blinker=True, left_blindspot=True))
    self.assertEqual(cmd.phase, TurnConfirmPhase.ABORTED)
    self.assertEqual(cmd.reason, "blindspot")

    # 100ms 0x311 L<->R swap overlap does NOT falsely abort; real >=250ms hazards DOES abort
    ctrl.reset()
    for _ in range(20):
      ctrl.step(make_obs(right_blinker=True))
    for _ in range(10):  # 100ms overlap frame
      cmd = ctrl.step(make_obs(left_blinker=True, right_blinker=True))
      self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
    cmd = ctrl.step(make_obs(left_blinker=True, right_blinker=False))
    self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
    self.assertEqual(cmd.side, TurnSide.LEFT)

    ctrl.reset()
    double_blink_confirm(ctrl, TurnSide.RIGHT)
    for _ in range(25):  # 250ms real hazards
      cmd = ctrl.step(make_obs(left_blinker=True, right_blinker=True))
    self.assertEqual(cmd.phase, TurnConfirmPhase.ABORTED)
    self.assertEqual(cmd.reason, "hazards")

  def test_model_curvature_spike_capped_at_kappa_turn_and_smooth_exit_taper(self):
    # Reproduces 00000252 Turn #3/#8: noisy modelV2 spike (+0.12) must NEVER exceed kappa_right (+0.095)
    ctrl = TurnConfirmController()
    double_blink_confirm(ctrl, TurnSide.RIGHT, v_ego=3.0)
    max_cmd = 0.0
    for _ in range(120):
      cmd = ctrl.step(make_obs(v_ego=3.0, right_blinker=True, model_curvature=+0.125, yaw_rate_rad_s=0.1))
      max_cmd = max(max_cmd, cmd.desired_curvature)
    self.assertLessEqual(max_cmd, ctrl.cfg.kappa_right + 1e-6)
    self.assertAlmostEqual(max_cmd, ctrl.cfg.kappa_right, places=3)

  def test_vision_guided_early_unwind_50_to_75_deg_and_25kph_lat_accel_cap(self):
    # Reproduces 00000256--2: double-blink at 22.8 km/h (6.33 m/s) arms & confirms with <= 2.6 m/s^2 cap,
    # then once yaw passes 50 deg and modelV2 drops to +0.048, controller actively unwinds before 70 deg!
    ctrl = TurnConfirmController()
    cmd = double_blink_confirm(ctrl, TurnSide.RIGHT, v_ego=6.33)
    self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    # Ramp at 22.8 km/h -> curvature capped by 2.6 / 6.33^2 ~= 0.0649 (never jumps to 0.095 at 23 km/h)
    for _ in range(100):
      cmd = ctrl.step(make_obs(v_ego=6.33, right_blinker=True, yaw_rate_rad_s=0.25))
    self.assertLessEqual(cmd.desired_curvature, 2.6 / (6.33 ** 2) + 1e-3)

    # Now slow to 9 km/h (2.5 m/s) and advance yaw through 70 deg as modelV2 sees exit street (mvC=+0.048)
    for _ in range(400):
      mv_c = 0.095 if ctrl.total_yaw_deg < 52.0 else max(0.048, 0.095 - (ctrl.total_yaw_deg - 52.0) * 0.0026)
      cmd = ctrl.step(make_obs(v_ego=2.5, right_blinker=True, yaw_rate_rad_s=math.radians(20.0), model_curvature=mv_c))
      if ctrl.total_yaw_deg >= 70.0:
        break
    self.assertGreaterEqual(ctrl.total_yaw_deg, 70.0)
    # By 70 deg yaw, controller must have ALREADY unwound well below full 0.095 lock!
    self.assertLess(cmd.desired_curvature, 0.068)
    self.assertGreater(cmd.desired_curvature, 0.045)

  def test_early_road_lock_painted_left_and_unpainted_right(self):
    # Painted exit lock on LEFT turn
    ctrl = TurnConfirmController()
    cmd = double_blink_confirm(ctrl, TurnSide.LEFT, v_ego=2.5)
    curv = 0.0
    for _ in range(1500):
      curv += (cmd.desired_curvature - curv) * (0.01 / 0.15)
      sees_lane = ctrl.total_yaw_deg >= 50.0
      cmd = ctrl.step(make_obs(
        v_ego=2.5, yaw_rate_rad_s=2.5 * curv, current_curvature=curv,
        left_blinker=True,
        model_curvature=-0.006 if sees_lane else 0.0,
        lane_prob_max=0.60 if sees_lane else 0.02,
      ))
      if cmd.phase == TurnConfirmPhase.LOCKED:
        break
    self.assertEqual(cmd.phase, TurnConfirmPhase.LOCKED)
    self.assertEqual(cmd.reason, "road_lock_painted")
    self.assertLess(cmd.total_yaw_deg, 80.0)

    # Unpainted exit lock on RIGHT turn
    ctrl2 = TurnConfirmController()
    cmd2 = double_blink_confirm(ctrl2, TurnSide.RIGHT, v_ego=2.5)
    curv = 0.0
    for _ in range(1500):
      curv += (cmd2.desired_curvature - curv) * (0.01 / 0.15)
      aligned = ctrl2.total_yaw_deg >= 68.0
      cmd2 = ctrl2.step(make_obs(
        v_ego=2.5, yaw_rate_rad_s=2.5 * curv, current_curvature=curv,
        right_blinker=True,
        model_curvature=0.005 if aligned else 0.0,
        lane_prob_max=0.03,
        pos_ystd10=0.07 if aligned else 0.15,
      ))
      if cmd2.phase == TurnConfirmPhase.LOCKED:
        break
    self.assertEqual(cmd2.phase, TurnConfirmPhase.LOCKED)
    self.assertEqual(cmd2.reason, "road_lock_unpainted")

  def test_early_blinker_straight_approach_and_slip_lane_rejection(self):
    ctrl = TurnConfirmController()
    # Early blinker at 35 km/h straight (-3 deg) stays IDLE, then arms below 20 km/h
    for _ in range(50):
      cmd = ctrl.step(make_obs(v_ego=9.5, right_blinker=True, steering_pressed=True, steering_torque=-1.3, current_curvature=0.0015))
      self.assertEqual(cmd.phase, TurnConfirmPhase.IDLE)
    cmd = ctrl.step(make_obs(v_ego=4.5, right_blinker=True, current_curvature=0.001))
    self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)

    # High-speed curved slip lane (28 km/h, -30 deg) latches MANUAL_PAUSED even after slowing down
    ctrl.reset()
    cmd_slip = ctrl.step(make_obs(v_ego=7.8, right_blinker=True, current_curvature=0.015))
    self.assertEqual(cmd_slip.phase, TurnConfirmPhase.MANUAL_PAUSED)
    cmd_slow = ctrl.step(make_obs(v_ego=2.5, right_blinker=True, current_curvature=0.020))
    self.assertEqual(cmd_slow.phase, TurnConfirmPhase.MANUAL_PAUSED)
    self.assertFalse(cmd_slow.hold_blinker_lat)

  def test_controls_ext_adapter_double_blink_left_and_fail_closed(self):
    class FakeSM:
      def __init__(self, alive, valid, cs, mv):
        self.alive = {'modelV2': alive}
        self.valid = {'modelV2': valid}
        self._data = {'carState': cs, 'modelV2': mv}

      def __getitem__(self, key):
        return self._data[key]

    ext = ControlsExt.__new__(ControlsExt)
    ext.lane_turn_desire_enabled = True
    ext.turn_confirm = TurnConfirmController()
    ext._prev_turn_confirm_phase = TurnConfirmPhase.IDLE

    mv = SimpleNamespace(
      laneLineProbs=[0.0, 0.05, 0.05, 0.0],
      position=SimpleNamespace(yStd=[0.12] * 33),
      action=SimpleNamespace(desiredCurvature=0.0),
    )
    pose_left = SimpleNamespace(angular_velocity=SimpleNamespace(yaw=-0.35))

    def cs(lb=False, rb=False, v=2.5):
      return SimpleNamespace(
        vEgo=v, leftBlinker=lb, rightBlinker=rb,
        leftBlindspot=False, rightBlindspot=False,
        steeringPressed=False, steeringTorque=0.0,
      )

    # Model dead -> fail-closed
    cmd_dead = ext.update_turn_confirm(FakeSM(False, True, cs(lb=True), mv), 0.01, True, 0.0, pose_left)
    self.assertEqual(cmd_dead.phase, TurnConfirmPhase.ABORTED)

    # Reset then perform 2x left blinker confirm -> STEP_ON LEFT integrates negative IMU yaw
    ext.turn_confirm.reset()
    for _ in range(25):
      ext.update_turn_confirm(FakeSM(True, True, cs(lb=True), mv), 0.01, True, 0.0, pose_left)
    for _ in range(15):
      ext.update_turn_confirm(FakeSM(True, True, cs(lb=False), mv), 0.01, True, 0.0, pose_left)
    cmd_live = ext.update_turn_confirm(FakeSM(True, True, cs(lb=True), mv), 0.01, True, 0.0, pose_left)
    self.assertEqual(cmd_live.phase, TurnConfirmPhase.STEP_ON)
    self.assertEqual(cmd_live.side, TurnSide.LEFT)
    self.assertGreater(cmd_live.total_yaw_deg, 0.15)
    # After 4.5m unmapped lead-in, curvature steers left (< 0)
    for _ in range(200):
      cmd_live = ext.update_turn_confirm(FakeSM(True, True, cs(lb=True), mv), 0.01, True, 0.0, pose_left)
    self.assertLess(cmd_live.desired_curvature, 0.0)

  def test_tesla_stalk_flash_pull_can_decoder_hardware_frames(self):
    # Real 2023 Model Y Bus-0 0x311 UI_warning payloads captured on Muscat drives:
    # Auto High Beam ON idle (0x4d, b2 bit3=1) -> False
    self.assertFalse(is_tesla_stalk_flash_pull(bytes.fromhex("34f30b00b1244d")))
    self.assertFalse(is_tesla_stalk_flash_pull(bytes.fromhex("c7fe8b08b1244d")))
    self.assertFalse(is_tesla_stalk_flash_pull(bytes.fromhex("74f14b02b1244d")))
    # Auto High Beam OFF idle (0000022c--3: 0x41, b2 bit3=0) -> False
    self.assertFalse(is_tesla_stalk_flash_pull(bytes.fromhex("69fb4301b12441")))
    # Real left-stalk pull-back pulses (0000024f--1 at 46.6s, 47.9s, 48.5s) -> True
    self.assertTrue(is_tesla_stalk_flash_pull(bytes.fromhex("aaf58304b12445")))
    self.assertTrue(is_tesla_stalk_flash_pull(bytes.fromhex("a7f28304b12445")))
    self.assertTrue(is_tesla_stalk_flash_pull(bytes.fromhex("b1f88308b12445")))
    # Real left-stalk pull-back with left blinker ON (00000238--11 at 10.31s) -> True
    self.assertTrue(is_tesla_stalk_flash_pull(bytes.fromhex("69f64302b12445")))
    # Corrupted checksum or short payload -> rejected (False)
    self.assertFalse(is_tesla_stalk_flash_pull(bytes.fromhex("abf58304b12445")))
    self.assertFalse(is_tesla_stalk_flash_pull(bytes.fromhex("aaf58304")))

  def test_stalk_pull_confirms_right_and_left_without_blinker_turning_off(self):
    # When opt-in allow_stalk_confirm=True is enabled, stalk pull confirms without blinker turning off
    for side in (TurnSide.RIGHT, TurnSide.LEFT):
      ctrl = TurnConfirmController(TurnConfirmConfig(allow_stalk_confirm=True))
      rb = side == TurnSide.RIGHT
      lb = side == TurnSide.LEFT
      # Blinker stays continuously ON for 0.20 s -> stays in INTENT_ARMED
      for _ in range(20):
        cmd = ctrl.step(make_obs(v_ego=3.5, right_blinker=rb, left_blinker=lb, stalk_confirm=False))
        self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
        self.assertFalse(cmd.override_active)
      # Fresh left-stalk pull-back rising edge while blinker stays ON -> immediate STEP_ON
      cmd = ctrl.step(make_obs(v_ego=3.5, right_blinker=rb, left_blinker=lb, stalk_confirm=True))
      self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
      self.assertEqual(cmd.side, side)
      self.assertTrue(cmd.hold_blinker_lat)
      if side == TurnSide.RIGHT:
        self.assertTrue(cmd.override_active)
      else:
        # Unmapped left turn starts with 4.5m straight lead-in, then activates left curvature override
        self.assertEqual(cmd.reason, "lead_in_l")
        for _ in range(150):
          cmd = ctrl.step(make_obs(v_ego=3.5, right_blinker=rb, left_blinker=lb))
        self.assertTrue(cmd.override_active)
        self.assertLess(cmd.desired_curvature, 0.0)

  def test_stalk_pull_at_standstill_enters_hold_stop_then_turns_when_rolling(self):
    ctrl = TurnConfirmController(TurnConfirmConfig(allow_stalk_confirm=True))
    for _ in range(20):
      cmd = ctrl.step(make_obs(v_ego=0.0, right_blinker=True, stalk_confirm=False))
      self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
    cmd_stop = ctrl.step(make_obs(v_ego=0.0, right_blinker=True, stalk_confirm=True))
    self.assertEqual(cmd_stop.phase, TurnConfirmPhase.TURN_HOLD_STOP)
    self.assertEqual(cmd_stop.reason, "confirmed_hold_stop")
    # Roll forward -> transitions cleanly into STEP_ON
    cmd_roll = ctrl.step(make_obs(v_ego=1.2, right_blinker=True, stalk_confirm=False))
    self.assertEqual(cmd_roll.phase, TurnConfirmPhase.STEP_ON)
    self.assertGreater(cmd_roll.desired_curvature, 0.0)

  def test_accidental_stalk_pull_during_initial_blinker_flick_rejected(self):
    # Reproduces 0000022a--18 / 00000238--11 pattern: stalk pulled 0.1s BEFORE/DURING blinker ON
    ctrl = TurnConfirmController(TurnConfirmConfig(allow_stalk_confirm=True))
    for _ in range(10):
      ctrl.step(make_obs(v_ego=4.0, right_blinker=False, stalk_confirm=True))
    for _ in range(10):
      cmd = ctrl.step(make_obs(v_ego=4.0, right_blinker=True, stalk_confirm=True))
      self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
    # Also reject a fresh rising edge within < 0.15 s of arming
    ctrl2 = TurnConfirmController(TurnConfirmConfig(allow_stalk_confirm=True))
    for _ in range(5):  # 0.05 s < 0.15 s
      ctrl2.step(make_obs(v_ego=4.0, right_blinker=True, stalk_confirm=False))
    cmd_early = ctrl2.step(make_obs(v_ego=4.0, right_blinker=True, stalk_confirm=True))
    self.assertEqual(cmd_early.phase, TurnConfirmPhase.INTENT_ARMED)

  def test_stalk_pull_ignored_at_high_speed_or_blindspot_or_mid_turn(self):
    # High speed (> 25 km/h) -> never confirms
    ctrl = TurnConfirmController(TurnConfirmConfig(allow_stalk_confirm=True))
    for _ in range(25):
      cmd = ctrl.step(make_obs(v_ego=7.5, right_blinker=True, stalk_confirm=False))
      self.assertEqual(cmd.phase, TurnConfirmPhase.IDLE)
    cmd_hi = ctrl.step(make_obs(v_ego=7.5, right_blinker=True, stalk_confirm=True))
    self.assertEqual(cmd_hi.phase, TurnConfirmPhase.IDLE)

    # Extra pull mid-turn does NOT reset yaw or bypass +/-95 deg cap
    ctrl2 = TurnConfirmController(TurnConfirmConfig(allow_stalk_confirm=True))
    for _ in range(20):
      ctrl2.step(make_obs(v_ego=3.0, right_blinker=True, stalk_confirm=False))
    ctrl2.step(make_obs(v_ego=3.0, right_blinker=True, stalk_confirm=True))
    # Rotate 50 deg right
    for _ in range(100):
      ctrl2.step(make_obs(v_ego=3.0, right_blinker=True, yaw_rate_rad_s=math.radians(50.0), stalk_confirm=False))
    yaw_before = ctrl2.total_yaw_deg
    self.assertGreater(yaw_before, 45.0)
    cmd_extra = ctrl2.step(make_obs(v_ego=3.0, right_blinker=True, yaw_rate_rad_s=0.0, stalk_confirm=True))
    self.assertGreaterEqual(cmd_extra.total_yaw_deg, yaw_before)

  def test_osm_right_turn_waits_for_corner_and_tracks_near_side_right_lane(self):
    # Reproduces 0000025b--0: junction 16.9m ahead, exit +90.3 deg (two-way right lane at x=15.15m)
    geom = OsmTurnGeometry(
      junction_fwd_m=16.9, junction_right_m=0.2, exit_heading_deg=90.3,
      exit_lane_offset_m=1.75, one_way=False, highway_class="residential", way_id=589419797,
    )
    ctrl = TurnConfirmController()
    cmd = double_blink_confirm(ctrl, TurnSide.RIGHT, v_ego=4.0, osm_turn=geom)
    self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    # Must stay straight on modelV2 during lead-in (zero early curb-cutting at fwd=0m!)
    self.assertEqual(cmd.reason, "osm_approach_r")
    self.assertFalse(cmd.override_active)

    v = 3.6
    # Model real rigid-body Tesla geometry: rear axle starts -1.85m behind windshield GPS origin (0, 0)
    lever_m = ctrl.cfg.osm_gps_to_rear_axle_m
    curv = y = psi = 0.0
    x = -lever_m
    approached_straight = False
    for _ in range(2000):
      curv += (cmd.desired_curvature - curv) * (0.01 / 0.15)
      psi += v * curv * 0.01
      x += v * math.cos(psi) * 0.01
      y += v * math.sin(psi) * 0.01
      x_gps = x + lever_m * math.cos(psi)
      if 1.0 <= x_gps <= 3.5 and abs(y) < 0.25:
        approached_straight = True
      cmd = ctrl.step(make_obs(
        v_ego=v, yaw_rate_rad_s=v * curv, current_curvature=curv,
        right_blinker=True, model_curvature=0.0, pos_ystd10=0.08, osm_turn=geom,
      ))
      if cmd.phase == TurnConfirmPhase.LOCKED:
        break

    self.assertTrue(approached_straight, "Car must drive straight through lead-in before corner")
    self.assertEqual(cmd.phase, TurnConfirmPhase.LOCKED)
    # Physical car body & windshield GPS must land squarely on near-side right lane (15.15m +/- 1.0m)
    x_gps_end = x + lever_m * math.cos(psi)
    self.assertAlmostEqual(x, 15.15, delta=1.0)
    self.assertAlmostEqual(x_gps_end, 15.15, delta=1.0)
    self.assertAlmostEqual(math.degrees(psi), 90.3, delta=8.0)

  def test_osm_left_turn_clears_stop_line_into_far_side_right_hand_lane(self):
    # Reproduces 0000025e--5: junction 13.3m ahead, exit -91.0 deg (far-side right lane at x=15.05m!)
    geom = OsmTurnGeometry(
      junction_fwd_m=13.3, junction_right_m=0.5, exit_heading_deg=-91.0,
      exit_lane_offset_m=1.75, one_way=False, highway_class="residential", way_id=261847653,
    )
    ctrl = TurnConfirmController()
    cmd = double_blink_confirm(ctrl, TurnSide.LEFT, v_ego=3.0, osm_turn=geom)
    self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    self.assertEqual(cmd.reason, "osm_approach_l")

    v = 3.0
    lever_m = ctrl.cfg.osm_gps_to_rear_axle_m
    curv = y = psi = 0.0
    x = -lever_m
    for _ in range(2200):
      curv += (cmd.desired_curvature - curv) * (0.01 / 0.15)
      psi += v * curv * 0.01
      x += v * math.cos(psi) * 0.01
      y += v * math.sin(psi) * 0.01
      cmd = ctrl.step(make_obs(
        v_ego=v, yaw_rate_rad_s=v * curv, current_curvature=curv,
        left_blinker=True, model_curvature=0.0, pos_ystd10=0.08, osm_turn=geom,
      ))
      if cmd.phase == TurnConfirmPhase.LOCKED:
        break

    self.assertEqual(cmd.phase, TurnConfirmPhase.LOCKED)
    # CRITICAL: both rear axle and GPS antenna MUST land in FAR-SIDE legal right lane (~15.05m)
    x_gps_end = x + lever_m * math.cos(psi)
    self.assertGreater(x, 13.8)
    self.assertLess(x, 16.2)
    self.assertGreater(x_gps_end, 13.8)
    self.assertLess(x_gps_end, 16.2)
    self.assertAlmostEqual(math.degrees(psi), -91.0, delta=8.0)

  def test_osm_planner_rejects_wrong_way_oneway_and_finds_legal_exit(self):
    # Synthetic intersection at (23.58000, 58.19000): ego heads North (0 deg) from 15m South
    lat_j, lon_j = 23.58000, 58.19000
    dlat_15m = 15.0 / 111132.0
    dlon_30m = 30.0 / (111320.0 * math.cos(math.radians(lat_j)))
    # One-way street entering FROM West -> East (illegal to turn LEFT / West onto it!)
    way_oneway_east = _OsmWay(
      way_id=1, highway_class="residential", lanes=1, one_way=True,
      min_lat=lat_j - 1e-4, min_lon=lon_j - dlon_30m, max_lat=lat_j + 1e-4, max_lon=lon_j + dlon_30m,
      nodes=((lat_j, lon_j - dlon_30m), (lat_j, lon_j), (lat_j, lon_j + dlon_30m)),
    )
    planner = OsmTurnPlanner(async_load=False, preloaded_index=_OsmTileIndex("test", [way_oneway_east]))
    # Turning RIGHT (East, with one-way flow) -> ALLOWED with 0.0m centerline offset
    g_right = planner.query_upcoming_turn(lat_j - dlat_15m, lon_j, 0.0, +1)
    self.assertIsNotNone(g_right)
    self.assertAlmostEqual(g_right.junction_fwd_m, 15.0, delta=0.5)
    self.assertAlmostEqual(g_right.exit_heading_deg, 90.0, delta=2.0)
    self.assertAlmostEqual(g_right.exit_lane_offset_m, 0.0)
    # Turning LEFT (West, AGAINST one-way flow) -> REJECTED (None)
    g_left = planner.query_upcoming_turn(lat_j - dlat_15m, lon_j, 0.0, -1)
    self.assertIsNone(g_left)

  def test_vision_curb_guard_and_same_direction_firm_override(self):
    # 1. High-confidence close inner right curb (y5 = 1.7m, std = 0.8m) caps curvature to ~0.04 1/m
    ctrl = TurnConfirmController()
    double_blink_confirm(ctrl, TurnSide.RIGHT, v_ego=2.8)
    for _ in range(100):
      cmd = ctrl.step(make_obs(
        v_ego=2.8, right_blinker=True,
        right_road_edge_y5=1.70, right_road_edge_std=0.80,
      ))
    self.assertLessEqual(cmd.desired_curvature, 0.045)

    # 2. Same-direction firm driver pull (reproduces 0000025e--5: +1.8 Nm LEFT pull during LEFT turn)
    ctrl2 = TurnConfirmController()
    double_blink_confirm(ctrl2, TurnSide.LEFT, v_ego=2.8)
    for _ in range(15):
      cmd2 = ctrl2.step(make_obs(
        v_ego=2.8, left_blinker=True, steering_pressed=True, steering_torque=+1.80,
      ))
    self.assertEqual(cmd2.phase, TurnConfirmPhase.ABORTED)
    self.assertEqual(cmd2.reason, "same_dir_override")

  def test_osm_tight_stopline_turn_unwinds_cleanly_without_full_lock_stick(self):
    # Reproduces 00000262--5 (Right @ fwd=9.0m) & 00000262--7 (Left @ fwd=5.3m) with real Tesla
    # 1.14x low-speed steer gain + 0.30s EPAS lag: verifies smooth exit unwind (never stuck at full lock).
    for side, fwd, exit_deg, v_ego in [
      (TurnSide.RIGHT, 9.0, +88.3, 2.36),
      (TurnSide.LEFT, 5.3, -86.0, 2.78),
    ]:
      ctrl = TurnConfirmController()
      geom = OsmTurnGeometry(
        junction_fwd_m=fwd, junction_right_m=-1.2, exit_heading_deg=exit_deg,
        exit_lane_offset_m=1.75, one_way=False, highway_class="residential", way_id=334938207,
      )
      lb, rb = (side == TurnSide.LEFT), (side == TurnSide.RIGHT)
      double_blink_confirm(ctrl, side, v_ego=v_ego, osm_turn=geom)

      x = y = psi = cur_k = peak_k = 0.0
      k_at_75 = k_at_80 = None
      s = float(side.value)
      dt = 0.01
      cmd = None
      for _ in range(1500):
        rem = s * (exit_deg - math.degrees(psi))
        mv = s * max(0.0, (rem / 25.0) * 0.04) if rem < 25.0 else 0.0
        lp = 0.6 if rem < 10.0 else 0.2
        cmd = ctrl.step(make_obs(
          dt=dt, v_ego=v_ego, yaw_rate_rad_s=v_ego * cur_k * 1.14, current_curvature=cur_k,
          left_blinker=lb, right_blinker=rb, model_curvature=mv, lane_prob_max=lp,
          pos_ystd10=0.08 if rem < 10.0 else 0.5, osm_turn=geom,
        ))
        if cmd.phase == TurnConfirmPhase.LOCKED:
          break
        cur_k += (dt / 0.30) * (cmd.desired_curvature - cur_k)
        peak_k = max(peak_k, abs(cmd.desired_curvature))
        psi_m = psi + 0.5 * (v_ego * cur_k * 1.14) * dt
        x += v_ego * math.cos(psi_m) * dt
        y += v_ego * math.sin(psi_m) * dt
        psi += (v_ego * cur_k * 1.14) * dt
        if k_at_75 is None and s * math.degrees(psi) >= 75.0:
          k_at_75 = abs(cmd.desired_curvature)
        if k_at_80 is None and s * math.degrees(psi) >= 80.0:
          k_at_80 = abs(cmd.desired_curvature)

      self.assertEqual(cmd.phase, TurnConfirmPhase.LOCKED)
      self.assertEqual(cmd.reason, "osm_vision_lock")
      self.assertLessEqual(peak_k, 0.146)
      self.assertIsNotNone(k_at_75)
      self.assertLess(k_at_75, 0.65 * peak_k)  # actively unwinding well before 75 deg!
      if k_at_80 is not None:
        self.assertLess(k_at_80, 0.40 * peak_k)

  def test_osm_early_confirm_48m_holds_approach_and_reanchors_gps(self):
    # Reproduces 00000262--3 T3 (confirming 48.1m before a tertiary T-junction):
    # holds straight osm_approach_r (clamping opposite vision drift), re-anchors at 5 Hz GPS,
    # and never triggers a blind immediate turn into the straight curb.
    ctrl = TurnConfirmController()
    v_ego = 5.0
    g0 = OsmTurnGeometry(
      junction_fwd_m=48.1, junction_right_m=1.9, exit_heading_deg=90.0,
      exit_lane_offset_m=1.75, one_way=False, highway_class="tertiary", way_id=1390428917,
    )
    cmd = double_blink_confirm(ctrl, TurnSide.RIGHT, v_ego=v_ego, osm_turn=g0)
    self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    self.assertEqual(cmd.reason, "osm_approach_r")
    self.assertFalse(ctrl.turn_arc_started)

    # Simulate 30m straight approach with opposite left modelV2 drift (-0.012 1/m) + 5 Hz GPS re-anchor
    x_true = 0.0
    g_cur = g0
    for step in range(600):  # 6.0 s = 30 m
      x_true += v_ego * 0.01
      if step % 20 == 0:
        g_cur = OsmTurnGeometry(
          junction_fwd_m=48.1 - x_true, junction_right_m=1.9, exit_heading_deg=90.0,
          exit_lane_offset_m=1.75, one_way=False, highway_class="tertiary", way_id=1390428917,
        )
      cmd = ctrl.step(make_obs(
        v_ego=v_ego, right_blinker=True, model_curvature=-0.012, osm_turn=g_cur,
      ))
      if not ctrl.turn_arc_started:
        # Opposite drift must stay clamped to >= -0.004 1/m
        self.assertGreaterEqual(cmd.desired_curvature, -0.0041)
    # Still safely approaching or just entering the real corner mouth (never blindly turned at x=5m)
    self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)

  def test_default_config_stalk_confirm_requires_arm_debounce_and_blocks_flex(self):
    # Reproduces 00000266 (17/17 deliberate stalk-pull confirms after >= 0.39s armed) while
    # blocking simultaneous (< 0.20s) stalk-flex glitches when clicking the left blinker down.
    ctrl = TurnConfirmController()
    self.assertTrue(ctrl.cfg.allow_stalk_confirm)
    # Simultaneous stalk flex at 0.08s armed must be rejected
    for _ in range(8):
      cmd = ctrl.step(make_obs(v_ego=2.5, left_blinker=True, stalk_confirm=False))
      self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
    cmd = ctrl.step(make_obs(v_ego=2.5, left_blinker=True, stalk_confirm=True))
    self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
    # Release stalk and wait until >= 0.20s armed, then deliberate stalk pull confirms cleanly
    for _ in range(15):
      cmd = ctrl.step(make_obs(v_ego=2.5, left_blinker=True, stalk_confirm=False))
      self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
    cmd = ctrl.step(make_obs(v_ego=2.5, left_blinker=True, stalk_confirm=True))
    self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    # Optional config allow_stalk_confirm=False still disables stalk confirmation cleanly
    ctrl_off = TurnConfirmController(TurnConfirmConfig(allow_stalk_confirm=False))
    for _ in range(30):
      ctrl_off.step(make_obs(v_ego=2.5, left_blinker=True, stalk_confirm=False))
    cmd_off = ctrl_off.step(make_obs(v_ego=2.5, left_blinker=True, stalk_confirm=True))
    self.assertEqual(cmd_off.phase, TurnConfirmPhase.INTENT_ARMED)

  def test_osm_approach_left_blocks_premature_modelv2_dive_into_oncoming(self):
    # Reproduces 00000266--17 L @ 3470.9s: during osm_approach_l 20m before intersection,
    # modelV2 dove left early (-0.05 1/m) -> must clamp to 0.0 dead straight until intersection box!
    geom = OsmTurnGeometry(
      junction_fwd_m=34.4, junction_right_m=-3.5, exit_heading_deg=-90.0,
      exit_lane_offset_m=1.75, one_way=False, highway_class="residential", way_id=589422096,
    )
    ctrl = TurnConfirmController()
    for _ in range(25):
      ctrl.step(make_obs(v_ego=6.0, left_blinker=True, osm_turn=geom))
    cmd = ctrl.step(make_obs(v_ego=6.0, left_blinker=True, stalk_confirm=True, osm_turn=geom))
    self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    self.assertEqual(cmd.reason, "osm_approach_l")
    # Model tries to dive hard left early (-0.06 1/m = +130 deg) -> snapped to 0.0 straight
    cmd_dive = ctrl.step(make_obs(v_ego=4.5, left_blinker=True, model_curvature=-0.060, osm_turn=geom))
    self.assertEqual(cmd_dive.reason, "osm_approach_l")
    self.assertAlmostEqual(cmd_dive.desired_curvature, 0.0, places=5)
    # Gentle left drift (-0.015 1/m) -> clamped to <= 0.006 1/m (~13 deg)
    cmd_mild = ctrl.step(make_obs(v_ego=4.5, left_blinker=True, model_curvature=-0.015, osm_turn=geom))
    self.assertEqual(cmd_mild.reason, "osm_approach_l")
    self.assertGreaterEqual(cmd_mild.desired_curvature, -0.0061)

  def test_osm_early_confirm_66m_uses_approach_not_blind_fallback(self):
    # Reproduces 00000266--15 @ 3355.94s: intersection 65.8m ahead must enter osm_approach_l
    # (straight lane-keep) instead of falling back to blind lead_in_l on a straight road!
    geom = OsmTurnGeometry(
      junction_fwd_m=65.8, junction_right_m=-3.7, exit_heading_deg=-91.0,
      exit_lane_offset_m=1.75, one_way=False, highway_class="residential", way_id=589419798,
    )
    ctrl = TurnConfirmController()
    for _ in range(25):
      ctrl.step(make_obs(v_ego=6.3, left_blinker=True, osm_turn=geom))
    cmd = ctrl.step(make_obs(v_ego=6.3, left_blinker=True, stalk_confirm=True, osm_turn=geom))
    self.assertEqual(cmd.phase, TurnConfirmPhase.STEP_ON)
    self.assertEqual(cmd.reason, "osm_approach_l")
    self.assertFalse(ctrl.turn_arc_started)

  def test_intent_armed_clamps_modelv2_tjunction_hijack(self):
    # Reproduces 00000264--3 (+230 deg LEFT @ 1094s) & 00000264--4 (-304 deg RIGHT @ 1152s):
    # unconfirmed single blinker at a T-junction must NEVER allow modelV2 to initiate a turn!
    for side, mv_hijack in [(TurnSide.LEFT, -0.156), (TurnSide.RIGHT, +0.133)]:
      ctrl = TurnConfirmController()
      lb, rb = (side == TurnSide.LEFT), (side == TurnSide.RIGHT)
      # Crawl up to T-junction without confirming; modelV2 screams full-lock turn
      for _ in range(50):
        cmd = ctrl.step(make_obs(v_ego=1.2, left_blinker=lb, right_blinker=rb, model_curvature=mv_hijack))
        self.assertEqual(cmd.phase, TurnConfirmPhase.INTENT_ARMED)
        self.assertTrue(cmd.override_active)
        self.assertAlmostEqual(cmd.desired_curvature, 0.0, places=5)
      # Moderate unconfirmed curve at 12 km/h is still capped to <= 0.012 1/m (~26 deg)
      cmd_mod = ctrl.step(make_obs(v_ego=3.5, left_blinker=lb, right_blinker=rb, model_curvature=-0.028))
      self.assertEqual(cmd_mod.phase, TurnConfirmPhase.INTENT_ARMED)
      self.assertLessEqual(abs(cmd_mod.desired_curvature), 0.0121)

  def test_osm_left_turn_box_pivot_never_enters_oncoming_lane(self):
    # Verifies Box-Pivot (R_left=7.4m, margin=0.8m) keeps entire car on the LEGAL right side
    # of the cross-street centerline (x_gps > junction_fwd_m + 0.4m) already at y_gps = -3.5m!
    for fwd in (6.5, 10.0, 12.0, 15.0):
      ctrl = TurnConfirmController()
      L = ctrl.cfg.osm_gps_to_rear_axle_m
      geom = OsmTurnGeometry(
        junction_fwd_m=fwd, junction_right_m=-1.75, exit_heading_deg=-90.0,
        exit_lane_offset_m=1.75, one_way=False, highway_class="residential", way_id=261847653,
      )
      v = 3.33  # 12 km/h
      double_blink_confirm(ctrl, TurnSide.LEFT, v_ego=v, osm_turn=geom)
      x_r, y_r, psi, cur_k = -L, 0.0, 0.0, 0.0
      x_at_mouth = None
      for _ in range(2000):
        rem = -1 * (-90.0 - math.degrees(psi))
        mv = -1 * max(0.0, (rem / 25.0) * 0.04) if rem < 25.0 else 0.0
        cmd = ctrl.step(make_obs(
          v_ego=v, yaw_rate_rad_s=v * cur_k * 1.14, current_curvature=cur_k,
          left_blinker=True, model_curvature=mv, lane_prob_max=0.6 if rem < 10.0 else 0.2,
          pos_ystd10=0.08 if rem < 10.0 else 0.5, osm_turn=geom,
        ))
        if cmd.phase == TurnConfirmPhase.LOCKED:
          break
        cur_k += (0.01 / 0.30) * (cmd.desired_curvature - cur_k)
        pm = psi + 0.5 * (v * cur_k * 1.14) * 0.01
        x_r += v * math.cos(pm) * 0.01
        y_r += v * math.sin(pm) * 0.01
        psi += (v * cur_k * 1.14) * 0.01
        x_g, y_g = x_r + L * math.cos(psi), y_r + L * math.sin(psi)
        if x_at_mouth is None and y_g <= -3.5:
          x_at_mouth = x_g
      self.assertEqual(cmd.phase, TurnConfirmPhase.LOCKED)
      self.assertIsNotNone(x_at_mouth)
      # Must ALREADY be well past the centerline on the legal right side at the cross-street mouth!
      self.assertGreater(x_at_mouth, fwd + 0.4, f"fwd={fwd}: cut into oncoming at y=-3.5m ({x_at_mouth:.2f}m)")
      x_end = x_r + L * math.cos(psi)
      self.assertAlmostEqual(x_end, fwd + 1.75, delta=0.6)


if __name__ == "__main__":
  unittest.main()
