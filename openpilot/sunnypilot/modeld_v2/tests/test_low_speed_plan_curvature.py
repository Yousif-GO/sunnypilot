import math
import unittest
import numpy as np

from openpilot.sunnypilot.modeld_v2.constants import ModelConstants, Plan
from openpilot.sunnypilot.modeld_v2.fill_model_msg import (
  LOW_SPEED_PLAN_CURV_END_MS,
  LOW_SPEED_PLAN_CURV_FULL_MS,
  blend_action_and_plan_curvature,
)


def _make_plan(v_plan: float, curvature: float) -> np.ndarray:
  """Construct a constant-speed, constant-curvature plan array matching ModelConstants.T_IDXS."""
  t_idxs = np.asarray(ModelConstants.T_IDXS, dtype=np.float64)
  plan = np.zeros((len(t_idxs), 15), dtype=np.float64)
  yaw_rate = curvature * v_plan
  plan[:, Plan.VELOCITY] = np.column_stack([np.full_like(t_idxs, v_plan), np.zeros_like(t_idxs), np.zeros_like(t_idxs)])
  plan[:, Plan.T_FROM_CURRENT_EULER] = np.column_stack([np.zeros_like(t_idxs), np.zeros_like(t_idxs), yaw_rate * t_idxs])
  plan[:, Plan.ORIENTATION_RATE] = np.column_stack([np.zeros_like(t_idxs), np.zeros_like(t_idxs), np.full_like(t_idxs, yaw_rate)])
  return plan


class TestLowSpeedPlanCurvature(unittest.TestCase):
  def test_highway_uses_exact_native_action_head(self):
    plan = _make_plan(v_plan=20.0, curvature=0.05)
    v_ego = 15.0  # > 30 km/h
    action_ay = 1.8
    res = blend_action_and_plan_curvature(action_ay, plan, ModelConstants.T_IDXS, v_ego, 0.4)
    self.assertAlmostEqual(res, action_ay / (v_ego ** 2), places=6)

  def test_braking_in_city_turn_does_not_explode_quadratically(self):
    # Mirrors route 0000023b Fail #1: driver brakes to 8.7 km/h (2.42 m/s) while model v_plan=14.0 km/h (3.89 m/s)
    true_curv = 0.085  # ~180 deg steering angle on Model Y
    v_plan = 3.89
    v_ego = 2.42
    action_ay = true_curv * (v_plan ** 2)  # ~1.286 m/s^2 -> raw action/max(2.5,v)^2 would blow up to 0.206 (~439 deg!)
    plan = _make_plan(v_plan=v_plan, curvature=true_curv)

    res = blend_action_and_plan_curvature(action_ay, plan, ModelConstants.T_IDXS, v_ego, 0.413)
    self.assertAlmostEqual(res, true_curv, places=3)
    self.assertLess(res, 0.10)  # no 1/v^2 curb-dive explosion

  def test_crawl_speed_avoids_2_5_ms_deadzone_collapse(self):
    # Mirrors route 0000023b post-STOP crawl (5.4 km/h = 1.5 m/s): raw action/2.5^2 crushes to 36%
    true_curv = 0.09
    v_ego = 1.5
    action_ay = true_curv * (v_ego ** 2)  # 0.2025 m/s^2 -> raw action/2.5^2 = 0.0324
    plan = _make_plan(v_plan=1.5, curvature=true_curv)

    res = blend_action_and_plan_curvature(action_ay, plan, ModelConstants.T_IDXS, v_ego, 0.413)
    self.assertAlmostEqual(res, true_curv, places=3)

  def test_blend_zone_continuity(self):
    plan = _make_plan(v_plan=7.0, curvature=0.04)
    action_ay = 0.02 * (7.0 ** 2)
    c_low = blend_action_and_plan_curvature(action_ay, plan, ModelConstants.T_IDXS, LOW_SPEED_PLAN_CURV_FULL_MS, 0.4)
    c_mid = blend_action_and_plan_curvature(action_ay, plan, ModelConstants.T_IDXS,
                                            0.5 * (LOW_SPEED_PLAN_CURV_FULL_MS + LOW_SPEED_PLAN_CURV_END_MS), 0.4)
    c_high = blend_action_and_plan_curvature(action_ay, plan, ModelConstants.T_IDXS, LOW_SPEED_PLAN_CURV_END_MS, 0.4)
    self.assertAlmostEqual(c_high, action_ay / (LOW_SPEED_PLAN_CURV_END_MS ** 2), places=6)
    self.assertGreater(c_low, c_mid)
    self.assertGreater(c_mid, c_high)

  def test_fallback_on_missing_or_nan_plan(self):
    action_ay = 0.5
    v_ego = 4.0
    expected = action_ay / (v_ego ** 2)
    self.assertAlmostEqual(blend_action_and_plan_curvature(action_ay, None, ModelConstants.T_IDXS, v_ego, 0.4), expected, places=6)
    bad_plan = _make_plan(v_plan=4.0, curvature=0.05)
    bad_plan[:, Plan.T_FROM_CURRENT_EULER] = math.nan
    self.assertAlmostEqual(blend_action_and_plan_curvature(action_ay, bad_plan, ModelConstants.T_IDXS, v_ego, 0.4), expected, places=6)


if __name__ == "__main__":
  unittest.main()
