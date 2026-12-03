"""Comprehensive unit & closed-loop tests for Map-Based Per-Intersection Turns (v2)."""
from dataclasses import replace
from pathlib import Path
import json
import math
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from openpilot.sunnypilot.selfdrive.controls.lib.intersection_calibrator import (
  IntersectionCalibrationStore,
  TurnCalibrationRecorder,
)
from openpilot.sunnypilot.selfdrive.controls.lib.map_road_graph import (
  GraphWay,
  IntersectionMatch,
  MapRoadGraph,
  RoadGraphTile,
  _node_key,
  enu_to_latlon,
  latlon_to_enu,
  wrap_deg,
)
from openpilot.sunnypilot.selfdrive.controls.lib.map_turn_trajectory import (
  MapTurnConfig,
  MapTurnController,
  MapTurnObservation,
  MapTurnPhase,
  MapTurnSide,
  build_intersection_trajectory,
  write_map_turn_hud_snapshot,
)


def _make_way(way_id: int, pts_enu: list[tuple[float, float]], ref_lat: float, ref_lon: float,
              one_way: bool = False, lanes: int = 2, hcls: str = "residential") -> GraphWay:
  nodes = tuple(enu_to_latlon(e, n, ref_lat, ref_lon) for e, n in pts_enu)
  nkeys = tuple(_node_key(lat, lon) for lat, lon in nodes)
  lats = [p[0] for p in nodes]
  lons = [p[1] for p in nodes]
  return GraphWay(
    way_id=way_id, highway_class=hcls, lanes=lanes, one_way=one_way,
    min_lat=min(lats), min_lon=min(lons), max_lat=max(lats), max_lon=max(lons),
    nodes=nodes, node_keys=nkeys,
  )


def _build_synthetic_grid_graph(ref_lat: float = 23.5800, ref_lon: float = 58.1900) -> MapRoadGraph:
  """Build a clean synthetic neighborhood with:
    - North-South main road (way 100): (0, -60) -> (0, 0) -> (0, +60)
    - East-West cross street (way 200, two-way): (-60, 0) -> (0, 0) -> (+60, 0)
    - One-way eastbound-only street at N=+40 (way 300): (-40, 40) -> (0, 40) -> (+40, 40)
    - Gentle curved road at E=+40 (way 400): smooth 20 deg bend (NOT an intersection!)
  """
  w_ns = _make_way(100, [(0.0, -60.0), (0.0, 0.0), (0.0, 40.0), (0.0, 80.0)], ref_lat, ref_lon)
  w_ew = _make_way(200, [(-60.0, 0.0), (0.0, 0.0), (60.0, 0.0)], ref_lat, ref_lon)
  w_ow = _make_way(300, [(-40.0, 40.0), (0.0, 40.0), (40.0, 40.0)], ref_lat, ref_lon, one_way=True)
  w_curve = _make_way(400, [(40.0, -50.0), (40.0, 0.0), (48.0, 40.0)], ref_lat, ref_lon)
  tile = RoadGraphTile("synthetic", [w_ns, w_ew, w_ow, w_curve])
  return MapRoadGraph(async_load=False, preloaded_tile=tile)


class TestMapTurnSystem(unittest.TestCase):
  REF_LAT = 23.5800
  REF_LON = 58.1900

  def test_road_graph_matches_4way_and_rejects_wrong_way_oneway_and_curves(self):
    g = _build_synthetic_grid_graph(self.REF_LAT, self.REF_LON)
    # Approaching (0, 0) heading North in right lane (+1.75m E, -25m N)
    lat, lon = enu_to_latlon(1.75, -25.0, self.REF_LAT, self.REF_LON)
    m_r = g.find_upcoming_intersection(lat, lon, 0.0, +1)
    m_l = g.find_upcoming_intersection(lat, lon, 0.0, -1)
    self.assertIsNotNone(m_r)
    self.assertIsNotNone(m_l)
    self.assertAlmostEqual(m_r.dist_to_junction_m, 25.0, delta=0.5)
    self.assertAlmostEqual(m_r.turn_angle_deg, +90.0, delta=1.0)
    self.assertAlmostEqual(m_l.turn_angle_deg, -90.0, delta=1.0)
    self.assertEqual(m_r.in_way_id, 100)
    self.assertEqual(m_r.out_way_id, 200)

    # Past (0, 0) approaching one-way eastbound street at (0, 40): RIGHT (+90) legal, LEFT (-90) ILLEGAL!
    lat2, lon2 = enu_to_latlon(1.75, 15.0, self.REF_LAT, self.REF_LON)
    m_ow_r = g.find_upcoming_intersection(lat2, lon2, 0.0, +1)
    m_ow_l = g.find_upcoming_intersection(lat2, lon2, 0.0, -1)
    self.assertIsNotNone(m_ow_r)
    self.assertEqual(m_ow_r.out_way_id, 300)
    self.assertTrue(m_ow_r.out_one_way)
    self.assertEqual(m_ow_r.out_lane_offset_m, 0.0)
    self.assertIsNone(m_ow_l, "Must reject wrong-way left turn into eastbound one-way street")

    # Gentle curved road (way 400): NO topological intersection -> must return None!
    lat_c, lon_c = enu_to_latlon(41.75, -25.0, self.REF_LAT, self.REF_LON)
    self.assertIsNone(g.find_upcoming_intersection(lat_c, lon_c, 0.0, +1))
    self.assertIsNone(g.find_upcoming_intersection(lat_c, lon_c, 0.0, -1))

  def test_zero_confirmation_right_and_left_closed_loop_with_tesla_gain_and_lag(self):
    g = _build_synthetic_grid_graph(self.REF_LAT, self.REF_LON)
    for side, start_lat_offset in [(+1, 0.0), (-1, 0.0), (+1, -3.5)]:
      ctrl = MapTurnController()
      # Start 28 m before junction heading North in right lane (+1.75 m + optional OSM bias)
      e, n = 1.75 + start_lat_offset, -28.0
      hdg = 0.0
      kappa_act = 0.0
      dt = 0.01
      lb, rb = (side == -1), (side == +1)
      saw_approach = False
      saw_tracking = False
      mouth_clear = None

      for step in range(2500):
        v = max(3.3, 5.5 - 0.5 * step * dt) if step < 400 else 3.8
        lat, lon = enu_to_latlon(e, n, self.REF_LAT, self.REF_LON)
        brg = math.degrees(hdg) % 360.0
        im = g.find_upcoming_intersection(lat, lon, brg, side)
        # Simulate modelV2 trying to hijack early during APPROACH (-0.06 1/m!) and aligning on exit
        out_hdg = 90.0 if side == +1 else 270.0
        h_err = wrap_deg(out_hdg - brg)
        if ctrl.phase in (MapTurnPhase.IDLE, MapTurnPhase.APPROACH):
          mc = side * 0.06  # malicious early modelV2 dive!
        elif abs(h_err) < 20.0:
          mc = max(-0.02, min(0.02, 0.005 * h_err))
        else:
          mc = -side * 0.05  # opposite vision noise mid-turn (must NEVER self-abort!)

        cmd = ctrl.step(MapTurnObservation(
          dt=dt, enabled=True, lat_ready=True, v_ego=v,
          yaw_rate_rad_s=v * kappa_act, current_curvature=kappa_act,
          left_blinker=lb, right_blinker=rb,
          left_blindspot=False, right_blindspot=False,
          steering_pressed=False, steering_torque=0.0,
          model_curvature=mc, model_valid=True,
          rear_lat=lat, rear_lon=lon, heading_deg=brg, pose_valid=True,
          intersection_match=im,
        ))
        if cmd.phase == MapTurnPhase.APPROACH:
          saw_approach = True
          # Malicious early modelV2 dive must be clamped to 0.0 dead straight!
          self.assertAlmostEqual(cmd.desired_curvature, 0.0, places=4)
          self.assertGreater(len(cmd.hud_ego_pts), 5)
        elif cmd.phase == MapTurnPhase.TRACKING:
          saw_tracking = True

        # Real Tesla Model Y plant: 1.14x curvature gain + 0.30 s first-order EPAS lag
        kappa_act += (dt / 0.30) * (1.14 * cmd.desired_curvature - kappa_act)
        e += v * math.sin(hdg) * dt
        n += v * math.cos(hdg) * dt
        hdg = (hdg + v * kappa_act * dt) % (2.0 * math.pi)
        # Check cross-street mouth clearance for LEFT turn at e <= -3.5 m (3.5 m into west exit)
        if side == -1 and mouth_clear is None and e <= -3.5:
          mouth_clear = n  # legal north/right-hand side of westbound street is n > 0!
        if cmd.phase == MapTurnPhase.DONE:
          break

      self.assertTrue(saw_approach, f"side={side} bias={start_lat_offset} never entered APPROACH")
      self.assertTrue(saw_tracking, f"side={side} bias={start_lat_offset} never transitioned to TRACKING")
      self.assertEqual(cmd.phase, MapTurnPhase.DONE, f"side={side} bias={start_lat_offset} failed: {cmd.reason}")
      if side == +1:
        # Target right lane on eastbound street is n = -1.75 m
        self.assertAlmostEqual(n, -1.75, delta=0.5)
      else:
        # Left turn must stay strictly on legal side (n > +0.5 m) at cross-street mouth AND exit at n = +1.75 m
        self.assertIsNotNone(mouth_clear)
        self.assertGreater(mouth_clear, 0.5, f"Left turn cut into oncoming at mouth: n={mouth_clear:.2f}m")
        self.assertAlmostEqual(n, +1.75, delta=0.5)

  def test_standstill_hold_at_intersection_then_rolls_smoothly_on_gas(self):
    g = _build_synthetic_grid_graph(self.REF_LAT, self.REF_LON)
    ctrl = MapTurnController()
    lat, lon = enu_to_latlon(1.75, -8.5, self.REF_LAT, self.REF_LON)
    im = g.find_upcoming_intersection(lat, lon, 0.0, +1)
    # Come to full stop right at corner entry (v=0.0 m/s)
    for _ in range(50):
      cmd = ctrl.step(MapTurnObservation(
        dt=0.01, enabled=True, lat_ready=True, v_ego=0.0,
        yaw_rate_rad_s=0.0, current_curvature=0.0,
        left_blinker=False, right_blinker=True,
        left_blindspot=False, right_blindspot=False,
        steering_pressed=False, steering_torque=0.0,
        model_curvature=0.0, model_valid=True,
        rear_lat=lat, rear_lon=lon, heading_deg=0.0, pose_valid=True,
        intersection_match=im,
      ))
    self.assertEqual(cmd.phase, MapTurnPhase.TRACKING)
    self.assertEqual(cmd.reason, "map_hold_stop")
    self.assertTrue(cmd.hold_blinker_lat)

    # Driver presses gas (v=3.0 m/s) -> immediately steers right along trajectory!
    cmd_go = ctrl.step(MapTurnObservation(
      dt=0.01, enabled=True, lat_ready=True, v_ego=3.0,
      yaw_rate_rad_s=0.0, current_curvature=0.0,
      left_blinker=False, right_blinker=True,
      left_blindspot=False, right_blindspot=False,
      steering_pressed=False, steering_torque=0.0,
      model_curvature=0.0, model_valid=True,
      rear_lat=lat, rear_lon=lon, heading_deg=0.0, pose_valid=True,
      intersection_match=im,
    ))
    self.assertEqual(cmd_go.phase, MapTurnPhase.TRACKING)
    self.assertGreater(cmd_go.desired_curvature, 0.0)

  def test_straight_road_no_mapped_turn_stays_100pct_passive_and_yields_on_touch(self):
    ctrl = MapTurnController()
    cmd = ctrl.step(MapTurnObservation(
      dt=0.01, enabled=True, lat_ready=True, v_ego=5.0,
      yaw_rate_rad_s=0.0, current_curvature=0.0,
      left_blinker=True, right_blinker=False,
      left_blindspot=False, right_blindspot=False,
      steering_pressed=False, steering_torque=0.0,
      model_curvature=0.002, model_valid=True,
      rear_lat=self.REF_LAT, rear_lon=self.REF_LON, heading_deg=0.0, pose_valid=True,
      intersection_match=None,
    ))
    self.assertEqual(cmd.phase, MapTurnPhase.IDLE)
    self.assertFalse(cmd.override_active)
    self.assertFalse(cmd.hold_blinker_lat)
    self.assertEqual(cmd.reason, "no_mapped_turn")

    # Opposite touch during TRACKING yields immediately without dropping MADS
    g = _build_synthetic_grid_graph(self.REF_LAT, self.REF_LON)
    lat, lon = enu_to_latlon(1.75, -8.0, self.REF_LAT, self.REF_LON)
    im = g.find_upcoming_intersection(lat, lon, 0.0, +1)
    cmd_tr = ctrl.step(MapTurnObservation(
      dt=0.01, enabled=True, lat_ready=True, v_ego=4.0,
      yaw_rate_rad_s=0.0, current_curvature=0.0,
      left_blinker=False, right_blinker=True,
      left_blindspot=False, right_blindspot=False,
      steering_pressed=False, steering_torque=0.0,
      model_curvature=0.0, model_valid=True,
      rear_lat=lat, rear_lon=lon, heading_deg=0.0, pose_valid=True,
      intersection_match=im,
    ))
    self.assertEqual(cmd_tr.phase, MapTurnPhase.TRACKING)
    # Positive torque (+ left) opposes RIGHT turn -> instant yield at >= 2.5 Nm
    cmd_y = ctrl.step(MapTurnObservation(
      dt=0.01, enabled=True, lat_ready=True, v_ego=4.0,
      yaw_rate_rad_s=0.0, current_curvature=0.0,
      left_blinker=False, right_blinker=True,
      left_blindspot=False, right_blindspot=False,
      steering_pressed=True, steering_torque=+2.6,
      model_curvature=0.0, model_valid=True,
      rear_lat=lat, rear_lon=lon, heading_deg=0.0, pose_valid=True,
      intersection_match=im,
    ))
    self.assertEqual(cmd_y.phase, MapTurnPhase.YIELDED)
    self.assertFalse(cmd_y.override_active)
    self.assertFalse(cmd_y.hold_blinker_lat)

  def test_repeated_route_calibration_records_persists_blends_and_rejects_outliers(self):
    g = _build_synthetic_grid_graph(self.REF_LAT, self.REF_LON)
    with tempfile.TemporaryDirectory() as td:
      cpath = Path(td) / "cal.json"
      store = IntersectionCalibrationStore(cpath, async_io=False)
      rec = TurnCalibrationRecorder(g, store)

      # Synthesize a clean human right turn shifted +1.2 m east of OSM (simulating real asphalt offset!)
      t = 100.0
      e, n, hdg = 2.95, -26.0, 0.0  # +1.2 m right of OSM's +1.75 m lane
      v = 4.0
      cal_res = None
      for step in range(110):
        # Straight until n = -11.75, then 90 deg right arc R = 10 m, then straight east
        if -11.75 <= n and hdg < math.pi / 2.0:
          omega = v / 10.0
        else:
          omega = 0.0
        hdg = min(math.pi / 2.0, hdg + omega * 0.2)
        e += v * math.sin(hdg) * 0.2
        n += v * math.cos(hdg) * 0.2
        t += 0.2
        lat, lon = enu_to_latlon(e, n, self.REF_LAT, self.REF_LON)
        r = rec.update(t, lat, lon, math.degrees(hdg), v, 0.5, True, allow_record=True)
        if r is not None:
          cal_res = r

      self.assertIsNotNone(cal_res, "TurnCalibrationRecorder must capture clean human right turn")
      self.assertEqual(cal_res.count, 1)
      self.assertTrue(cpath.exists())

      # Reload store from disk and verify calibrated trajectory preserves the exact +1.2 m shift!
      store2 = IntersectionCalibrationStore(cpath, async_io=False)
      self.assertEqual(len(store2), 1)
      loaded = store2.get(cal_res.key)
      self.assertIsNotNone(loaded)

      lat0, lon0 = enu_to_latlon(2.95, -24.0, self.REF_LAT, self.REF_LON)
      im = g.find_upcoming_intersection(lat0, lon0, 0.0, +1)
      traj = build_intersection_trajectory(im, loaded)
      self.assertIsNotNone(traj)
      self.assertTrue(traj.calibrated)
      self.assertEqual(traj.cal_count, 1)
      # Trajectory approach point at N=-15m should sit right at E ~= 2.95 m!
      idx_m15 = min(range(len(traj.pts_n)), key=lambda i: abs(traj.pts_n[i] - (-15.0)))
      self.assertAlmostEqual(traj.pts_e[idx_m15], 2.95, delta=0.45)

      # Outlier pass shifted +6.0 m away must be rejected without corrupting calibration!
      outlier_track = [(enu_to_latlon(pe + 6.0, pn, self.REF_LAT, self.REF_LON)[0],
                        enu_to_latlon(pe + 6.0, pn, self.REF_LAT, self.REF_LON)[1],
                        0.0, 0.5) for pe, pn in loaded.path_enu]
      self.assertIsNone(store2.record_pass(im, outlier_track))
      self.assertEqual(store2.get(cal_res.key).count, 1)

  def test_hud_snapshot_atomic_write_and_no_pyray_in_control_lib(self):
    # Safety invariant: controlsd/map_turn_trajectory must NEVER pull in pyray/raylib!
    self.assertNotIn("pyray", sys.modules)
    with tempfile.TemporaryDirectory() as td:
      hpath = Path(td) / "hud.json"
      write_map_turn_hud_snapshot({"t": time.monotonic(), "phase": "APPROACH", "side": "LEFT", "pts": [[2.0, 0.0], [10.0, -3.0]]}, hpath)
      loaded = json.loads(hpath.read_text(encoding="utf-8"))
      self.assertEqual(loaded["phase"], "APPROACH")
      self.assertEqual(len(loaded["pts"]), 2)

  def test_approach_trajectory_cached_across_ticks_and_rebuilds_only_on_bias_shift(self):
    g = _build_synthetic_grid_graph(self.REF_LAT, self.REF_LON)
    ctrl = MapTurnController()
    lat0, lon0 = enu_to_latlon(1.75, -30.0, self.REF_LAT, self.REF_LON)
    im = g.find_upcoming_intersection(lat0, lon0, 0.0, +1)
    self.assertIsNotNone(im)

    with mock.patch(
      "openpilot.sunnypilot.selfdrive.controls.lib.map_turn_trajectory.build_intersection_trajectory",
      wraps=build_intersection_trajectory,
    ) as spy_build:
      # 100 ticks (1.0 s) approaching steadily along OSM right lane -> must build ONCE, not 100x!
      for i in range(100):
        n_pos = -30.0 + 0.04 * i
        lat, lon = enu_to_latlon(1.75, n_pos, self.REF_LAT, self.REF_LON)
        cmd = ctrl.step(MapTurnObservation(
          dt=0.01, enabled=True, lat_ready=True, v_ego=4.0,
          yaw_rate_rad_s=0.0, current_curvature=0.0,
          left_blinker=False, right_blinker=True,
          left_blindspot=False, right_blindspot=False,
          steering_pressed=False, steering_torque=0.0,
          model_curvature=0.0, model_valid=True,
          rear_lat=lat, rear_lon=lon, heading_deg=0.0, pose_valid=True,
          intersection_match=im,
        ))
        self.assertEqual(cmd.phase, MapTurnPhase.APPROACH)
        self.assertGreater(len(cmd.hud_ego_pts), 5)
      self.assertEqual(spy_build.call_count, 1, "Cached APPROACH trajectory must not rebuild when bias is steady")

      # Shift lateral error by +1.0 m (simulating real road offset settling) over 0.65 s -> at most 1-2 paced rebuilds
      im_shifted = replace(im, ego_lat_err_m=im.ego_lat_err_m + 1.0)
      for i in range(65):
        n_pos = -26.0 + 0.04 * i
        lat, lon = enu_to_latlon(2.75, n_pos, self.REF_LAT, self.REF_LON)
        cmd = ctrl.step(MapTurnObservation(
          dt=0.01, enabled=True, lat_ready=True, v_ego=4.0,
          yaw_rate_rad_s=0.0, current_curvature=0.0,
          left_blinker=False, right_blinker=True,
          left_blindspot=False, right_blindspot=False,
          steering_pressed=False, steering_torque=0.0,
          model_curvature=0.0, model_valid=True,
          rear_lat=lat, rear_lon=lon, heading_deg=0.0, pose_valid=True,
          intersection_match=im_shifted,
        ))
      self.assertLessEqual(spy_build.call_count, 3, "Rebuilds during bias shift must stay paced <= 2 Hz")
      self.assertGreaterEqual(spy_build.call_count, 2, "Must rebuild once bias shifts >= 0.25 m")

  def test_wide_divided_road_offset_and_boulevard_left_turn_radius(self):
    # Way 500: residential side street; Way 600: wide divided tertiary boulevard
    w_res = _make_way(500, [(0.0, -60.0), (0.0, 0.0)], self.REF_LAT, self.REF_LON, hcls="residential")
    w_blvd = _make_way(600, [(-70.0, 0.0), (0.0, 0.0), (70.0, 0.0)], self.REF_LAT, self.REF_LON, hcls="tertiary")
    w_exit = _make_way(700, [(0.0, 0.0), (0.0, -60.0)], self.REF_LAT, self.REF_LON, hcls="residential")
    tile = RoadGraphTile("boulevard", [w_res, w_blvd, w_exit])
    g = MapRoadGraph(async_load=False, preloaded_tile=tile)

    # Case 1: Approaching along wide divided boulevard at +8.24 m lateral offset (like Muscat way 334938205!)
    # Heading East (+90 deg): right of East is South (-N), so +8.24 m right of centerline is N = -8.24 m
    lat_w, lon_w = enu_to_latlon(-25.0, -8.24, self.REF_LAT, self.REF_LON)
    im_r = g.find_upcoming_intersection(lat_w, lon_w, 90.0, +1)
    self.assertIsNotNone(im_r, "Wide divided boulevard at +8.24 m OSM offset must match within 14 m")
    self.assertGreater(im_r.ego_lat_err_m, 6.0)
    traj_r = build_intersection_trajectory(im_r, approach_lat_bias_m=im_r.ego_lat_err_m)
    self.assertIsNotNone(traj_r)
    self.assertAlmostEqual(traj_r.applied_lat_bias_m, im_r.ego_lat_err_m, delta=0.1)

    # Case 2: Left turn FROM wide tertiary boulevard onto residential uses R_left = 13.0 m (like 0000026f 1390->3349)
    # Westbound (270 deg) at E=+25.0, N=+1.75 (right-hand lane of tertiary w_blvd) turning left (south) onto w_exit
    lat_from_blvd, lon_from_blvd = enu_to_latlon(25.0, 1.75, self.REF_LAT, self.REF_LON)
    im_from_blvd = g.find_upcoming_intersection(lat_from_blvd, lon_from_blvd, 270.0, -1)
    self.assertIsNotNone(im_from_blvd)
    self.assertEqual(im_from_blvd.in_highway_class, "tertiary")
    traj_from_blvd = build_intersection_trajectory(im_from_blvd)
    self.assertIsNotNone(traj_from_blvd)
    peak_k_blvd = max(abs(k) for k in traj_from_blvd.pts_kappa)
    self.assertLess(peak_k_blvd, 0.095, f"Boulevard left turn curvature too tight: {peak_k_blvd:.4f}")

    # Case 3 (00000270 #6 & #8/#9 regression): residential -> tertiary AND residential -> residential with +5.25 m bias
    # must stay on R_left = 8.4 m so corner setback does not trigger ~14.6 m early!
    lat_l, lon_l = enu_to_latlon(1.75, -25.0, self.REF_LAT, self.REF_LON)
    im_res_to_tert = g.find_upcoming_intersection(lat_l, lon_l, 0.0, -1)
    self.assertIsNotNone(im_res_to_tert)
    self.assertEqual(im_res_to_tert.in_highway_class, "residential")
    self.assertEqual(im_res_to_tert.out_highway_class, "tertiary")
    traj_res_to_tert = build_intersection_trajectory(im_res_to_tert)
    self.assertIsNotNone(traj_res_to_tert)
    peak_k_r2t = max(abs(k) for k in traj_res_to_tert.pts_kappa)
    self.assertGreater(peak_k_r2t, 0.105, f"residential->tertiary must stay tight R=8.4m, got k={peak_k_r2t:.4f}")
    self.assertLess(
      traj_res_to_tert.s_exit - traj_res_to_tert.s_entry,
      traj_from_blvd.s_exit - traj_from_blvd.s_entry - 4.0,
    )

    g_res = _build_synthetic_grid_graph(self.REF_LAT, self.REF_LON)
    lat_bias, lon_bias = enu_to_latlon(1.75 + 5.25, -25.0, self.REF_LAT, self.REF_LON)
    im_res_bias = g_res.find_upcoming_intersection(lat_bias, lon_bias, 0.0, -1)
    self.assertIsNotNone(im_res_bias)
    traj_res_bias = build_intersection_trajectory(im_res_bias, approach_lat_bias_m=im_res_bias.ego_lat_err_m)
    self.assertIsNotNone(traj_res_bias)
    peak_k_bias = max(abs(k) for k in traj_res_bias.pts_kappa)
    self.assertGreater(peak_k_bias, 0.105, f"+5.25m offset residential left turn must stay R=8.4m, got k={peak_k_bias:.4f}")

  def test_transient_lat_not_ready_during_approach_recovers_without_latching_yield(self):
    g = _build_synthetic_grid_graph(self.REF_LAT, self.REF_LON)
    ctrl = MapTurnController()
    lat, lon = enu_to_latlon(1.75, -25.0, self.REF_LAT, self.REF_LON)
    im = g.find_upcoming_intersection(lat, lon, 0.0, +1)

    def _obs(lat_ready: bool, n_pos: float) -> MapTurnObservation:
      la, lo = enu_to_latlon(1.75, n_pos, self.REF_LAT, self.REF_LON)
      return MapTurnObservation(
        dt=0.01, enabled=True, lat_ready=lat_ready, v_ego=4.0,
        yaw_rate_rad_s=0.0, current_curvature=0.0,
        left_blinker=False, right_blinker=True,
        left_blindspot=False, right_blindspot=False,
        steering_pressed=False, steering_torque=0.0,
        model_curvature=0.0, model_valid=True,
        rear_lat=la, rear_lon=lo, heading_deg=0.0, pose_valid=True,
        intersection_match=im,
      )

    # Enter APPROACH
    cmd1 = ctrl.step(_obs(True, -25.0))
    self.assertEqual(cmd1.phase, MapTurnPhase.APPROACH)

    # Transient lat_ready=False during APPROACH -> must reset to passive IDLE (NOT latch YIELDED!)
    for _ in range(15):
      cmd_drop = ctrl.step(_obs(False, -24.0))
      self.assertEqual(cmd_drop.phase, MapTurnPhase.IDLE)
      self.assertEqual(cmd_drop.reason, "lat_not_ready")
      self.assertFalse(cmd_drop.override_active)
      self.assertFalse(cmd_drop.hold_blinker_lat)

    # When lat_ready recovers while still approaching -> must seamlessly re-enter APPROACH
    cmd_rec = ctrl.step(_obs(True, -23.0))
    self.assertEqual(cmd_rec.phase, MapTurnPhase.APPROACH)
    self.assertEqual(cmd_rec.reason, "map_approach_r")

    # Contrast: dropping lat_ready DURING active TRACKING must permanently latch YIELDED!
    cmd_tr = ctrl.step(_obs(True, -8.0))
    self.assertEqual(cmd_tr.phase, MapTurnPhase.TRACKING)
    cmd_y = ctrl.step(_obs(False, -8.0))
    self.assertEqual(cmd_y.phase, MapTurnPhase.YIELDED)
    cmd_still_y = ctrl.step(_obs(True, -8.0))
    self.assertEqual(cmd_still_y.phase, MapTurnPhase.YIELDED)


if __name__ == "__main__":
  unittest.main()
