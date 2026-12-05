"""Comprehensive unit & Gate 2 closed-loop simulation tests for GPS + SE(2) + Desire Route Replay."""
from pathlib import Path
import json
import math
import tempfile
import unittest

from openpilot.cereal import custom
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_desire import LaneTurnController
from openpilot.sunnypilot.selfdrive.controls.lib.map_road_graph import (
  bearing_deg_enu,
  enu_to_latlon,
  latlon_to_enu,
  wrap_deg,
)
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import (
  RecordedRoute,
  RouteRecorder,
  RouteReplayConfig,
  RouteReplayController,
  RouteReplayObservation,
  RouteReplayPhase,
  RouteReplaySide,
  build_recorded_route,
  delete_saved_route,
  list_saved_routes,
  load_replay_state,
  load_saved_route,
  read_replay_desire_direction,
  save_replay_state,
  write_replay_desire_snapshot,
)

TurnDirection = custom.ModelDataV2SP.TurnDirection


def _simulate_commute_samples(ref_lat: float = 23.5800, ref_lon: float = 58.1900) -> list[dict]:
  """Simulate a smooth Home -> Work commute trajectory (North -> R90 -> East -> L90 -> North) @ 100 Hz."""
  dt = 0.05  # 20 Hz dense stream
  e, n, hdg = 0.0, 0.0, 0.0
  oe, on, oh = 0.0, 0.0, 0.0
  samples: list[dict] = []

  def _run(dur_s: float, v: float, curvature: float, lane_y0: float | None = 0.0,
           r_edge: float = 2.0, l_edge: float = -4.0, r_std: float = 0.6, l_std: float = 0.6):
    nonlocal e, n, hdg, oe, on, oh
    steps = int(round(dur_s / dt))
    for _ in range(steps):
      yr = v * curvature
      mid = hdg + 0.5 * yr * dt
      e += v * math.sin(mid) * dt
      n += v * math.cos(mid) * dt
      hdg = (hdg + yr * dt) % (2.0 * math.pi)
      omid = oh + 0.5 * yr * dt
      oe += v * math.sin(omid) * dt
      on += v * math.cos(omid) * dt
      oh = (oh + yr * dt) % (2.0 * math.pi)
      lat, lon = enu_to_latlon(e, n, ref_lat, ref_lon)
      samples.append({
        "lat": lat,
        "lon": lon,
        "heading_deg": math.degrees(hdg) % 360.0,
        "v_ego": v,
        "hacc_m": 0.4,
        "odom_e": oe,
        "odom_n": on,
        "odom_hdg_rad": oh,
        "lane_y0_m": lane_y0,
        "right_edge_y5": r_edge,
        "left_edge_y5": l_edge,
        "right_edge_std": r_std,
        "left_edge_std": l_std,
      })

  # 1. Straight approach North: 50 m @ 10 m/s -> decel
  _run(5.0, 10.0, 0.0)
  _run(2.0, 5.0, 0.0)
  # 2. Smooth 90 deg RIGHT turn (R = 9 m -> k = +1/9 = 0.1111, arc = pi/2 * 9 = 14.14 m)
  k_r = 1.0 / 9.0
  _run((0.5 * math.pi * 9.0) / 4.0, 4.0, k_r, lane_y0=None, r_std=3.0, l_std=3.0)
  # 3. Straight East: 55 m
  _run(4.0, 8.0, 0.0)
  _run(2.5, 5.0, 0.0)
  # 4. Smooth 90 deg LEFT turn (R = 11 m -> k = -1/11 = -0.0909, arc = pi/2 * 11 = 17.28 m)
  k_l = -1.0 / 11.0
  _run((0.5 * math.pi * 11.0) / 4.2, 4.2, k_l, lane_y0=None, r_std=3.0, l_std=3.0)
  # 5. Straight exit North: 45 m
  _run(5.0, 9.0, 0.0)
  return samples


def _sample_ground_truth_at(route: RecordedRoute, s: float) -> tuple[float, float, float]:
  """Interpolate true world (e, n, hdg_deg) relative to route.origin along ground-truth route polyline."""
  idx = 0
  while idx + 1 < len(route.pts_s) - 1 and route.pts_s[idx + 1] < s:
    idx += 1
  return route.pts_e[idx], route.pts_n[idx], route.pts_hdg_deg[idx]


class TestRouteReplaySystem(unittest.TestCase):
  REF_LAT = 23.5800
  REF_LON = 58.1900

  def test_record_segment_persist_and_state_roundtrip(self):
    with tempfile.TemporaryDirectory() as tmp:
      rdir = Path(tmp) / "routes"
      spath = Path(tmp) / "state.json"

      st = save_replay_state({"mode": "blinker", "recording": False, "recording_name": "home -> work", "selected_route_id": ""}, spath)
      assert load_replay_state(spath) == st

      rec = RouteRecorder(rdir, async_io=False)
      rec.start("home -> work")
      raw = _simulate_commute_samples(self.REF_LAT, self.REF_LON)
      # Inject a noisy GPS outlier (hacc=12 m) which must be ignored
      rec.step(0.05, self.REF_LAT + 0.01, self.REF_LON + 0.01, 180.0, True, 12.0, 5.0, 0.0, 0.0)
      for s in raw:
        rec.step(0.05, s["lat"], s["lon"], s["heading_deg"], True, s["hacc_m"], s["v_ego"],
                 s["v_ego"] * 0.0, 0.0, lane_y0_m=s["lane_y0_m"],
                 left_edge_y5=s["left_edge_y5"], right_edge_y5=s["right_edge_y5"],
                 left_edge_std=s["left_edge_std"], right_edge_std=s["right_edge_std"])
      # Use build_recorded_route directly to verify SE(2) segmentation as well
      route = build_recorded_route(raw, name="home -> work")
      assert route is not None
      assert len(route.turns) == 2, f"Expected 2 turns, got {len(route.turns)}"
      assert route.turns[0].side == 1 and route.turns[0].desire == "turnRight"
      assert 75.0 <= route.turns[0].delta_heading_deg <= 105.0
      assert route.turns[1].side == -1 and route.turns[1].desire == "turnLeft"
      assert -105.0 <= route.turns[1].delta_heading_deg <= -75.0
      assert route.turns[0].approach_lane_y0_m == 0.0
      assert route.turns[0].approach_edge_side_y5_m == 2.0

      saved_rec = rec.stop_and_save()
      assert saved_rec is not None
      metas = list_saved_routes(rdir)
      assert len(metas) == 1
      loaded = load_saved_route(metas[0]["route_id"], rdir)
      assert loaded is not None and loaded.total_distance_m > 100.0
      assert delete_saved_route(metas[0]["route_id"], rdir) is True
      assert list_saved_routes(rdir) == []

      # Tight parking wiggle inside first 10 m must be filtered out while keeping real road turns
      wiggle = [{"lat": raw[0]["lat"], "lon": raw[0]["lon"], "heading_deg": 270.0, "v_ego": 2.0, "hacc_m": 0.4}] * 4
      with_park = wiggle + raw
      filtered_route = build_recorded_route(with_park, name="parking filter")
      assert filtered_route is not None and len(filtered_route.turns) == 2

  def _run_closed_loop_commute(
    self,
    mode: str = "auto",
    gps_bias_east_m: float = 0.0,
    gps_bias_north_m: float = 0.0,
    gps_glitch_turn0: bool = False,
    standstill_turn0: bool = False,
    unmarked_approach: bool = False,
    trigger_driver_override_turn0: bool = False,
    blindspot_turn0: bool = False,
    speed_abort_turn0: bool = False,
  ) -> dict:
    raw = _simulate_commute_samples(self.REF_LAT, self.REF_LON)
    route = build_recorded_route(raw, name="home -> work")
    assert route is not None and len(route.turns) == 2

    with tempfile.TemporaryDirectory() as tmp:
      ctrl = RouteReplayController(routes_dir=Path(tmp) / "routes", state_path=Path(tmp) / "state.json", async_io=False)
      ctrl.mode = mode
      ctrl.set_route(route)

      # True vehicle state started on incoming Northbound road at s=10 m (10 m/s)
      e, n = route.pts_e[10], route.pts_n[10]
      hdg = math.radians(route.pts_hdg_deg[10])
      kappa_act = 0.0
      dt = 0.02  # 50 Hz closed-loop sim

      tracked_turns: set[int] = set()
      done_turns: set[int] = set()
      desires_seen: set[int] = set()
      yielded_reasons: list[str] = []
      max_cte_during_tracking = 0.0
      per_turn_cte: dict[int, float] = {0: 0.0, 1: 0.0}
      shadow_actuated = False

      turn0 = route.turns[0]
      turn1 = route.turns[1]
      wait_timer = 0.0
      did_wait = False
      override_fired = False
      # Anchor ENU reference of route origin
      for step in range(4200):
        # Measure ground truth distance to turn0 & turn1 along world route
        d_t0 = math.hypot(e - route.pts_e[min(len(route.pts_e) - 1, int(round(turn0.s_route_entry)))],
                          n - route.pts_n[min(len(route.pts_n) - 1, int(round(turn0.s_route_entry)))])
        d_t1 = math.hypot(e - route.pts_e[min(len(route.pts_e) - 1, int(round(turn1.s_route_entry)))],
                          n - route.pts_n[min(len(route.pts_n) - 1, int(round(turn1.s_route_entry)))])

        # Speed profile: cruise ~8.5 m/s straight, slow to 4.0 m/s in corners unless speed_abort test
        near_corner = (ctrl.phase in (RouteReplayPhase.APPROACH, RouteReplayPhase.TRACKING)) and (d_t0 < 22.0 or d_t1 < 22.0)
        v = 4.0 if near_corner else 8.2
        if speed_abort_turn0 and ctrl.phase == RouteReplayPhase.TRACKING and ctrl._active_turn and ctrl._active_turn.turn_id == 0:
          v = 10.5
        if standstill_turn0 and ctrl.phase == RouteReplayPhase.TRACKING and not did_wait and ctrl._total_yaw_deg >= 35.0:
          wait_timer += dt
          v = 0.0
          if wait_timer >= 3.0:
            did_wait = True

        # Reported GPS = true rear axle + day-to-day GNSS drift (+ optional mid-turn 4m glitch)
        rep_e = e + gps_bias_east_m
        rep_n = n + gps_bias_north_m
        if gps_glitch_turn0 and ctrl.phase == RouteReplayPhase.TRACKING and 1.0 <= ctrl._tracking_time_s <= 3.0:
          rep_e += 4.0
          rep_n -= 2.5

        lat, lon = enu_to_latlon(rep_e, rep_n, route.origin_lat, route.origin_lon)
        brg = math.degrees(hdg) % 360.0

        # Blinkers for blinker mode
        lb = False
        rb = False
        if mode == "blinker":
          if ctrl.phase == RouteReplayPhase.APPROACH and ctrl._active_turn is not None:
            rb = (ctrl._active_turn.side == 1)
            lb = (ctrl._active_turn.side == -1)

        # True cross-track error relative to current route segment / active turn road
        m_true = route.match_pose(*enu_to_latlon(e, n, route.origin_lat, route.origin_lon), brg, max_dist_m=20.0, max_hdg_deg=90.0)
        true_cte = m_true[3] if m_true is not None else 0.0

        # Simple realistic vision fallback:
        # - On straight approach before turn-in: camera sees lane center (+true_cte!) OR right road edge = 2.0 - true_cte
        # - Inside corner (tracking): camera is blind (mc = malicious straight/opposite noise, edge std = 5.0 m)
        # - Near exit (|hdg - out_hdg| < 22 deg): vision re-acquires exit lane
        if ctrl.phase == RouteReplayPhase.TRACKING and ctrl._active_turn is not None:
          oh = ctrl._active_turn.out_heading_deg
          h_err = wrap_deg(oh - brg)
          if abs(h_err) < 22.0:
            mc = max(-0.04, min(0.04, 0.008 * h_err - 0.02 * true_cte))
          else:
            mc = -ctrl._active_turn.side * 0.04  # blind/noisy vision inside apex!
          lane_y0 = None
          r_edge, r_std = 10.0, 5.0
          l_edge, l_std = -10.0, 5.0
        else:
          # Follow true street when not in TRACKING
          if m_true is not None:
            ref_idx = m_true[0]
            h_err = wrap_deg(route.pts_hdg_deg[ref_idx] - brg)
            mc = max(-0.08, min(0.08, 0.025 * math.radians(h_err) * 5.0 + 0.015 * (-true_cte) + route.pts_kappa[ref_idx]))
          else:
            mc = 0.0
          lane_y0 = None if unmarked_approach else max(-1.0, min(1.0, true_cte))
          r_edge, r_std = 2.0 - true_cte, 0.6
          l_edge, l_std = -4.0 - true_cte, 0.6

        drv_ov = False
        if trigger_driver_override_turn0 and ctrl.phase == RouteReplayPhase.TRACKING and ctrl._total_yaw_deg >= 25.0 and not override_fired:
          drv_ov = True
          override_fired = True

        bsm_r = bool(blindspot_turn0 and ctrl.phase == RouteReplayPhase.APPROACH and ctrl._active_turn and ctrl._active_turn.turn_id == 0)

        cmd = ctrl.step(RouteReplayObservation(
          dt=dt, mode=mode, lat_ready=True, v_ego=v,
          yaw_rate_rad_s=v * kappa_act, current_curvature=kappa_act,
          steering_angle_deg=kappa_act * 1800.0,
          left_blinker=lb, right_blinker=rb,
          left_blindspot=False, right_blindspot=bsm_r,
          driver_override=drv_ov,
          model_curvature=mc, model_valid=True,
          rear_lat=lat, rear_lon=lon, heading_deg=brg,
          hacc_m=0.4, gps_fused=True, pose_valid=True,
          lane_y0_m=lane_y0,
          left_road_edge_y5=l_edge, right_road_edge_y5=r_edge,
          left_road_edge_std=l_std, right_road_edge_std=r_std,
        ))
        if mode == "shadow" and (cmd.override_active or cmd.hold_blinker_lat):
          shadow_actuated = True
        if cmd.phase == RouteReplayPhase.TRACKING:
          tracked_turns.add(cmd.turn_id)
          # Measure TRUE world CTE against the ground-truth turn curve (unshifted)
          t_obj = route.turns[cmd.turn_id]
          te, tn = latlon_to_enu(enu_to_latlon(e, n, route.origin_lat, route.origin_lon)[0],
                                 enu_to_latlon(e, n, route.origin_lat, route.origin_lon)[1],
                                 t_obj.anchor_lat, t_obj.anchor_lon)
          ti = t_obj.closest_index(te, tn, start_idx=0, window=len(t_obj.pts_e))
          rth = t_obj.pts_theta_rad[ti]
          w_cte = abs((te - t_obj.pts_e[ti]) * math.cos(rth) - (tn - t_obj.pts_n[ti]) * math.sin(rth))
          max_cte_during_tracking = max(max_cte_during_tracking, w_cte)
          per_turn_cte[cmd.turn_id] = max(per_turn_cte.get(cmd.turn_id, 0.0), w_cte)
        elif cmd.phase == RouteReplayPhase.DONE:
          done_turns.add(cmd.turn_id)
        elif cmd.phase == RouteReplayPhase.YIELDED:
          yielded_reasons.append(cmd.reason)
        if cmd.desire_dir != TurnDirection.none and cmd.turn_id >= 0:
          desires_seen.add(cmd.turn_id)

        # Actuate real plant: Tesla 1.14x curvature gain + 0.30s EPAS lag
        target_c = cmd.desired_curvature if (cmd.override_active or not trigger_driver_override_turn0) else mc
        kappa_act += (dt / 0.30) * (1.14 * target_c - kappa_act)
        mid = hdg + 0.5 * v * kappa_act * dt
        e += v * math.sin(mid) * dt
        n += v * math.cos(mid) * dt
        hdg = (hdg + v * kappa_act * dt) % (2.0 * math.pi)

        if len(done_turns) == 2 and cmd.phase == RouteReplayPhase.FOLLOWING_ROUTE:
          break

      return {
        "tracked": tracked_turns,
        "done": done_turns,
        "desires": desires_seen,
        "yielded": yielded_reasons,
        "max_world_cte_m": max_cte_during_tracking,
        "per_turn_cte": per_turn_cte,
        "shadow_actuated": shadow_actuated,
        "did_wait": did_wait,
      }

  def test_gate2_nominal_auto_and_blinker_modes(self):
    res_auto = self._run_closed_loop_commute(mode="auto")
    assert res_auto["tracked"] == {0, 1}
    assert res_auto["done"] == {0, 1}
    assert res_auto["desires"] == {0, 1}
    assert res_auto["max_world_cte_m"] < 0.40, res_auto

    res_blink = self._run_closed_loop_commute(mode="blinker")
    assert res_blink["tracked"] == {0, 1}
    assert res_blink["done"] == {0, 1}
    assert res_blink["max_world_cte_m"] < 0.40, res_blink

  def test_gate2_gnss_bias_cancellation_lane_and_unmarked_edge(self):
    # +2.2 m East GPS drift is cross-track on Northbound turn 0 -> cancelled via lane center (< 0.35 m CTE!)
    res_p = self._run_closed_loop_commute(mode="auto", gps_bias_east_m=2.2, gps_bias_north_m=0.0)
    assert res_p["done"] == {0, 1}
    assert res_p["per_turn_cte"][0] < 0.35, res_p

    # -2.2 m West GPS drift on unmarked road (lane_y0=None -> right_road_edge_y5 fallback!)
    res_u = self._run_closed_loop_commute(mode="auto", gps_bias_east_m=-2.2, gps_bias_north_m=0.0, unmarked_approach=True)
    assert res_u["done"] == {0, 1}
    assert res_u["per_turn_cte"][0] < 0.35, res_u

    # -1.8 m North GPS drift is cross-track on Eastbound turn 1 -> cancelled cleanly (< 0.35 m CTE!)
    res_n = self._run_closed_loop_commute(mode="auto", gps_bias_east_m=0.0, gps_bias_north_m=-1.8)
    assert res_n["done"] == {0, 1}
    assert res_n["per_turn_cte"][1] < 0.35, res_n

  def test_gate2_midturn_gps_glitch_and_standstill_wait(self):
    # 4.0 m GPS jump during right turn rejected cleanly by anchor-locked SE(2)
    res_g = self._run_closed_loop_commute(mode="auto", gps_glitch_turn0=True)
    assert res_g["done"] == {0, 1}
    assert res_g["max_world_cte_m"] < 0.45, res_g

    # 3.0 s full stop at mid-turn yield, then resume
    res_s = self._run_closed_loop_commute(mode="auto", standstill_turn0=True)
    assert res_s["did_wait"] is True
    assert res_s["done"] == {0, 1}
    assert res_s["max_world_cte_m"] < 0.45, res_s

  def test_gate2_shadow_zero_actuation_and_safety_aborts(self):
    res_sh = self._run_closed_loop_commute(mode="shadow")
    assert res_sh["shadow_actuated"] is False
    assert res_sh["tracked"] == {0, 1}
    assert res_sh["desires"] == {0, 1}

    res_ov = self._run_closed_loop_commute(mode="auto", trigger_driver_override_turn0=True)
    assert "driver_override" in res_ov["yielded"]
    assert 0 not in res_ov["done"]

    res_spd = self._run_closed_loop_commute(mode="auto", speed_abort_turn0=True)
    assert "speed_exceeded" in res_spd["yielded"]

    res_bsm = self._run_closed_loop_commute(mode="auto", blindspot_turn0=True)
    assert 0 not in res_bsm["tracked"] and 0 not in res_bsm["done"]

  def test_blinker_mode_never_turns_without_blinker_and_off_route_safe(self):
    raw = _simulate_commute_samples(self.REF_LAT, self.REF_LON)
    route = build_recorded_route(raw, name="home -> work")
    assert route is not None

    with tempfile.TemporaryDirectory() as tmp:
      ctrl = RouteReplayController(routes_dir=Path(tmp) / "routes", state_path=Path(tmp) / "state.json", async_io=False)
      ctrl.mode = "blinker"
      ctrl.set_route(route)
      t0 = route.turns[0]
      # Right at entry of right turn WITHOUT blinker -> must NOT enter TRACKING!
      cmd = ctrl.step(RouteReplayObservation(
        dt=0.02, mode="blinker", lat_ready=True, v_ego=4.0,
        yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
        left_blinker=False, right_blinker=False,
        left_blindspot=False, right_blindspot=False,
        driver_override=False, model_curvature=0.0, model_valid=True,
        rear_lat=t0.anchor_lat, rear_lon=t0.anchor_lon, heading_deg=t0.in_heading_deg,
        hacc_m=0.5, gps_fused=True, pose_valid=True,
      ))
      assert cmd.phase == RouteReplayPhase.APPROACH
      assert cmd.override_active is False

      # 500 m off route -> OFF_ROUTE
      far_lat, far_lon = enu_to_latlon(500.0, 500.0, route.origin_lat, route.origin_lon)
      cmd_far = ctrl.step(RouteReplayObservation(
        dt=0.02, mode="auto", lat_ready=True, v_ego=8.0,
        yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
        left_blinker=False, right_blinker=False,
        left_blindspot=False, right_blindspot=False,
        driver_override=False, model_curvature=0.0, model_valid=True,
        rear_lat=far_lat, rear_lon=far_lon, heading_deg=0.0,
        hacc_m=0.5, gps_fused=True, pose_valid=True,
      ))
      assert cmd_far.phase == RouteReplayPhase.OFF_ROUTE
      assert cmd_far.override_active is False

  def test_desire_ipc_and_lane_turn_controller_integration(self):
    with tempfile.TemporaryDirectory() as tmp:
      dpath = Path(tmp) / "route_replay_desire.json"
      write_replay_desire_snapshot(TurnDirection.turnRight, True, now=100.0, path=dpath)
      assert read_replay_desire_direction(dpath, max_age_s=0.75, now=100.2) == TurnDirection.turnRight
      assert read_replay_desire_direction(dpath, max_age_s=0.75, now=101.0) == TurnDirection.none

      # Fresh snapshot wires cleanly through LaneTurnController even with no blinkers (auto mode)
      write_replay_desire_snapshot(TurnDirection.turnLeft, True, path=dpath)
      dh = DesireHelper()
      ctrl = LaneTurnController(dh, replay_desire_path=dpath)
      ctrl.enabled = True
      ctrl.lane_turn_value = 8.9
      ctrl.update_lane_turn(blindspot_left=False, blindspot_right=False, left_blinker=False, right_blinker=False, v_ego=5.0)
      assert ctrl.get_turn_direction() == TurnDirection.turnLeft

      # Blindspot on replay side or high speed >= cap still fails closed
      ctrl.update_lane_turn(blindspot_left=True, blindspot_right=False, left_blinker=False, right_blinker=False, v_ego=5.0)
      assert ctrl.get_turn_direction() == TurnDirection.none
      ctrl.update_lane_turn(blindspot_left=False, blindspot_right=False, left_blinker=False, right_blinker=False, v_ego=9.0)
      assert ctrl.get_turn_direction() == TurnDirection.none


if __name__ == "__main__":
  unittest.main()
