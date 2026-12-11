"""Comprehensive unit & Gate 2 closed-loop simulation tests for GPS + SE(2) + Desire Route Replay."""
from dataclasses import replace
from pathlib import Path
import json
import math
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from openpilot.cereal import custom
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt
from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_desire import LaneTurnController
from openpilot.sunnypilot.selfdrive.controls.lib.map_road_graph import (
  bearing_deg_enu,
  bearing_rad_enu,
  enu_to_latlon,
  latlon_to_enu,
  wrap_deg,
  wrap_rad,
)
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import (
  RecordedRoute,
  RouteRecorder,
  RouteReplayConfig,
  RouteReplayController,
  RouteReplayObservation,
  RouteReplayPhase,
  RouteReplaySide,
  _align_se2_segment_to_enu,
  _interp_route_xy,
  build_recorded_route,
  calibrate_route_se2_graph,
  delete_saved_route,
  list_saved_routes,
  load_replay_state,
  load_saved_route,
  read_replay_desire_direction,
  read_replay_desire_state,
  refine_turn_from_pass,
  repair_recorded_route_turns,
  save_replay_state,
  save_route_atomic,
  write_replay_desire_snapshot,
)
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay_vision import (
  VisionFingerprintPublisher,
  compress_vision_hidden_state,
  cosine_similarity_int8,
  match_edge_opening_profile,
  match_vision_keyframes,
  match_vision_sequence,
  read_replay_vision_fp,
  vision_bank_contrast,
)

TurnDirection = custom.ModelDataV2SP.TurnDirection


def _spatial_vision_fp(e: float, n: float) -> tuple[int, ...]:
  """Deterministic location-dependent scene embedding varying cleanly over ~2 m spatial wavelength."""
  vec = np.zeros(256, dtype=np.float32)
  # Smooth spatial Fourier basis + localized landmark bumps so nearby 1 m keyframes are distinct
  for k in range(32):
    fe = 0.09 + 0.041 * (k % 8)
    fn = 0.07 + 0.053 * (k // 8)
    phase = 0.37 * k
    vec[8 * k:(8 * k + 8)] = math.sin(e * fe + n * fn + phase) + 0.5 * math.cos(0.18 * (e - n) * (k % 5 + 1))
  fp = compress_vision_hidden_state(vec)
  assert fp is not None
  return fp


def _corner_edge_open_delta(e: float, n: float) -> float:
  """Realistic Muscat curb opening flare curve (y(x=18m) - y(x=3m)) peaking at corners (60, 0) & (124, 55)."""
  # Turn 0 entry is around (e=0, n=60) heading North; Turn 1 entry is around (e=64, n=69) heading East
  d_t0 = 60.0 - n  # distance remaining before turn 0 while approaching North (60 -> 0)
  flare = 0.6
  if abs(e) < 12.0 and -4.0 <= d_t0 <= 22.0:
    # Curb visibly flares from +0.6 m (20m out) -> +4.8 m at turn lead-in (d_t0=5m)
    flare = 0.6 + 4.2 / (1.0 + math.exp((d_t0 - 9.0) / 2.2))
  return float(flare)


def _simulate_commute_samples(ref_lat: float = 23.5800, ref_lon: float = 58.1900,
                              include_vision: bool = False) -> list[dict]:
  """Simulate a smooth Home -> Work commute trajectory (North -> R90 -> East -> L90 -> North) @ 20 Hz."""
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
        "edge_open_r": _corner_edge_open_delta(e, n) if (include_vision and abs(curvature) < 0.02) else None,
        "edge_open_l": 0.5 if (include_vision and abs(curvature) < 0.02) else None,
        "vis_fp": _spatial_vision_fp(e, n) if include_vision else None,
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
    use_vision_fp: bool = False,
    use_edge_open: bool = False,
    auto_calibrate: bool = False,
  ) -> dict:
    raw = _simulate_commute_samples(self.REF_LAT, self.REF_LON, include_vision=(use_vision_fp or use_edge_open))
    route = build_recorded_route(raw, name="home -> work")
    assert route is not None and len(route.turns) == 2

    with tempfile.TemporaryDirectory() as tmp:
      ctrl = RouteReplayController(routes_dir=Path(tmp) / "routes", state_path=Path(tmp) / "state.json", async_io=False)
      ctrl.mode = mode
      ctrl.auto_calibrate = auto_calibrate
      ctrl.set_route(route)

      # True vehicle state started on incoming Northbound road at s=10 m (10 m/s)
      e, n = route.pts_e[10], route.pts_n[10]
      hdg = math.radians(route.pts_hdg_deg[10])
      kappa_act = 0.0
      dt = 0.02  # 50 Hz closed-loop sim

      tracked_turns: set[int] = set()
      done_turns: set[int] = set()
      desires_seen: set[int] = set()
      approach_desires_seen: set[int] = set()
      suppress_always = True
      yielded_reasons: list[str] = []
      max_cte_during_tracking = 0.0
      per_turn_cte: dict[int, float] = {0: 0.0, 1: 0.0}
      lat_bias_hist: dict[int, float] = {}
      lon_bias_hist: dict[int, float] = {}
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

        world_e, world_n = latlon_to_enu(
          *enu_to_latlon(e, n, route.origin_lat, route.origin_lon),
          self.REF_LAT, self.REF_LON,
        )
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
          left_road_edge_open_delta=0.5 if use_edge_open else None,
          right_road_edge_open_delta=_corner_edge_open_delta(world_e, world_n) if use_edge_open else None,
          vision_fp=_spatial_vision_fp(world_e, world_n) if use_vision_fp else None,
        ))
        if mode != "off" and not cmd.suppress_stage2:
          suppress_always = False
        if mode == "shadow" and (cmd.override_active or cmd.hold_blinker_lat):
          shadow_actuated = True
        if cmd.phase == RouteReplayPhase.APPROACH and cmd.desire_dir != TurnDirection.none:
          approach_desires_seen.add(cmd.turn_id)
        if cmd.phase == RouteReplayPhase.TRACKING:
          tracked_turns.add(cmd.turn_id)
          lat_bias_hist[cmd.turn_id] = cmd.lat_bias_m
          lon_bias_hist[cmd.turn_id] = cmd.lon_bias_m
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
        "approach_desires": approach_desires_seen,
        "suppress_always": suppress_always,
        "yielded": yielded_reasons,
        "max_world_cte_m": max_cte_during_tracking,
        "per_turn_cte": per_turn_cte,
        "lat_bias": lat_bias_hist,
        "lon_bias": lon_bias_hist,
        "final_route": ctrl.route,
        "shadow_actuated": shadow_actuated,
        "did_wait": did_wait,
      }

  def test_gate2_nominal_auto_and_blinker_modes(self):
    res_auto = self._run_closed_loop_commute(mode="auto")
    assert res_auto["tracked"] == {0, 1}
    assert res_auto["done"] == {0, 1}
    assert res_auto["desires"] == set()
    assert res_auto["max_world_cte_m"] < 0.40, res_auto

    res_blink = self._run_closed_loop_commute(mode="blinker")
    assert res_blink["tracked"] == {0, 1}
    assert res_blink["done"] == {0, 1}
    assert res_blink["desires"] == set()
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
    assert res_sh["desires"] == set()
    assert res_sh["approach_desires"] == set()
    assert res_sh["suppress_always"] is True

    res_ov = self._run_closed_loop_commute(mode="auto", trigger_driver_override_turn0=True)
    assert "driver_override" in res_ov["yielded"]
    assert 0 not in res_ov["done"]

    res_spd = self._run_closed_loop_commute(mode="auto", speed_abort_turn0=True)
    assert "speed_exceeded" in res_spd["yielded"]

    res_bsm = self._run_closed_loop_commute(mode="auto", blindspot_turn0=True)
    assert 0 not in res_bsm["tracked"] and 0 not in res_bsm["done"]

  def test_phase1_no_desire_leak_and_stage2_suppression(self):
    for m in ("shadow", "blinker", "auto"):
      res = self._run_closed_loop_commute(mode=m)
      assert res["approach_desires"] == set(), f"{m} leaked Desire during APPROACH"
      assert res["suppress_always"] is True

    with tempfile.TemporaryDirectory() as tmp:
      dpath = Path(tmp) / "route_replay_desire.json"
      # Even with stage2 enabled, suppress_stage2=True keeps Stage 2 blinker turns silent
      write_replay_desire_snapshot(TurnDirection.none, False, now=100.0, path=dpath, suppress_stage2=True)
      d_dir, sup = read_replay_desire_state(dpath, max_age_s=0.75, now=100.1)
      assert d_dir == TurnDirection.none and sup is True

      dh = DesireHelper()
      ctrl = LaneTurnController(dh, replay_desire_path=dpath)
      ctrl.enabled = True
      ctrl.stage2_desire_enabled = True
      ctrl.lane_turn_value = 8.9
      with mock.patch("time.monotonic", return_value=100.1):
        ctrl.update_lane_turn(blindspot_left=False, blindspot_right=False, left_blinker=False, right_blinker=True, v_ego=5.0)
      assert ctrl.get_turn_direction() == TurnDirection.none

      # Once Replay turns off (suppress_stage2=False), Stage 2 can emit normally
      write_replay_desire_snapshot(TurnDirection.none, False, now=101.0, path=dpath, suppress_stage2=False)
      with mock.patch("time.monotonic", return_value=101.1):
        ctrl.update_lane_turn(blindspot_left=False, blindspot_right=False, left_blinker=False, right_blinker=True, v_ego=5.0)
      assert ctrl.get_turn_direction() == TurnDirection.turnRight

  def test_phase2_camera_vision_fp_2d_bias_cancellation(self):
    # Simultaneous lateral (+2.0 m E) AND longitudinal (+2.5 m N on Turn 0 -> GPS is 2.5 m ahead of car!) drift
    res_pos = self._run_closed_loop_commute(
      mode="auto", gps_bias_east_m=2.0, gps_bias_north_m=2.5, use_vision_fp=True,
    )
    assert res_pos["done"] == {0, 1}, res_pos
    assert res_pos["lon_bias"][0] > 1.5, res_pos["lon_bias"]
    assert res_pos["lat_bias"][0] > 1.4, res_pos["lat_bias"]
    assert res_pos["per_turn_cte"][0] < 0.35, res_pos

    # Negative simultaneous drift (-1.8 m lateral N & -2.5 m longitudinal E on Turn 1!)
    res_neg = self._run_closed_loop_commute(
      mode="auto", gps_bias_east_m=-2.5, gps_bias_north_m=-1.8, use_vision_fp=True,
    )
    assert res_neg["done"] == {0, 1}, res_neg
    assert res_neg["lon_bias"][1] < -1.5, res_neg["lon_bias"]
    assert res_neg["per_turn_cte"][1] < 0.35, res_neg

  def test_phase2_road_edge_opening_fallback_longitudinal_bias(self):
    # +2.0 m longitudinal North drift on Turn 0 without vision keyframes -> roadEdges corner opening catches it!
    res = self._run_closed_loop_commute(
      mode="auto", gps_bias_east_m=0.0, gps_bias_north_m=2.0,
      use_vision_fp=False, use_edge_open=True, unmarked_approach=True,
    )
    assert res["done"] == {0, 1}, res
    assert res["lon_bias"][0] > 1.0, res["lon_bias"]
    assert res["per_turn_cte"][0] < 0.45, res

  def test_phase2_multipass_refinement_and_se2_perpendicular_graph(self):
    raw = _simulate_commute_samples(self.REF_LAT, self.REF_LON, include_vision=True)
    route = build_recorded_route(raw, name="home -> work")
    assert route is not None and len(route.turns) == 2

    # 1. Single-turn pass refinement converges biased Turn 0 anchor & rejects >3 m outlier
    t0 = route.turns[0]
    bad_lat, bad_lon = enu_to_latlon(-2.0, +1.5, t0.anchor_lat, t0.anchor_lon)
    biased_t0 = build_recorded_route(raw, name="tmp")
    assert biased_t0 is not None
    # Synthesize shifted Turn 0 at (-2.0, +1.5) relative to truth -> true pass sees shift=(+2.0, -1.5)
    t0_bad = type(t0)(**{**t0.__dict__, "anchor_lat": bad_lat, "anchor_lon": bad_lon})
    clean_samples = []
    for k in range(25):
      clean_samples.append({
        "phase": "APPROACH",
        "ego_e": 2.0, "ego_n": -1.5,
        "shift_e": 2.0, "shift_n": -1.5,
        "s_rel_cal": -10.0 + 0.5 * k,
        "heading_deg": t0.in_heading_deg if k < 15 else (t0.in_heading_deg + 9.0 * (k - 14)),
        "hacc_m": 0.4,
        "lane_y0_m": 0.0,
        "edge_side_y5_m": 2.0,
        "edge_std": 0.6,
        "vis_fp": t0.approach_vis_fps[len(t0.approach_vis_fps) // 2] if t0.approach_vis_fps else None,
      })
    refined = refine_turn_from_pass(t0_bad, clean_samples)
    assert refined is not None and refined.cal_passes == 2
    rem_e, rem_n = latlon_to_enu(refined.anchor_lat, refined.anchor_lon, t0.anchor_lat, t0.anchor_lon)
    assert math.hypot(rem_e, rem_n) < 1.35  # moved halfway (-2.0, +1.5) -> (-1.0, +0.75)

    # Outlier pass (> 3.0 m) rejected safely
    bad_samples = [{**s, "shift_e": 6.0, "shift_n": -4.0} for s in clean_samples]
    assert refine_turn_from_pass(t0_bad, bad_samples) is None

    # 2. Perpendicular-leg SE(2) pose-graph refinement:
    # Turn 0 goes North (0 deg), Turn 1 goes East (90 deg). Inject +1.5 m North longitudinal error on Turn 0 ONLY.
    # Unbiased odometry + Turn 1 lateral lock pulls Turn 0 South by -1.5 m (< 0.25 m residual!).
    err_lat0, err_lon0 = enu_to_latlon(0.0, 1.5, route.turns[0].anchor_lat, route.turns[0].anchor_lon)
    t0_lon_err = type(t0)(**{**route.turns[0].__dict__, "anchor_lat": err_lat0, "anchor_lon": err_lon0})
    corrupted_route = type(route)(**{**route.__dict__, "turns": (t0_lon_err, route.turns[1])})
    true_de, true_dn = latlon_to_enu(route.turns[1].anchor_lat, route.turns[1].anchor_lon, t0_lon_err.anchor_lat, t0_lon_err.anchor_lon)
    true_world_delta_e, true_world_delta_n = latlon_to_enu(route.turns[1].anchor_lat, route.turns[1].anchor_lon, route.turns[0].anchor_lat, route.turns[0].anchor_lon)
    # odom_delta - map_delta = true_world_delta - current_corrupted_map_delta = (0, +1.5)
    solved = calibrate_route_se2_graph(
      corrupted_route,
      leg_lat_obs={0: (0.0, 0.35), 1: (0.0, 0.25)},
      inter_turn_odom_deltas={(0, 1): (true_world_delta_e - true_de, true_world_delta_n - true_dn, 0.25)},
      gps_prior_sigma_m=5.0,
    )
    res_e, res_n = latlon_to_enu(solved.turns[0].anchor_lat, solved.turns[0].anchor_lon, route.turns[0].anchor_lat, route.turns[0].anchor_lon)
    assert math.hypot(res_e, res_n) < 0.25, (res_e, res_n)

  def test_vision_fp_compression_and_publisher_gate(self):
    v = np.linspace(-1.0, 1.0, 512, dtype=np.float32)
    fp1 = compress_vision_hidden_state(v)
    fp2 = compress_vision_hidden_state(v * 2.5)
    assert fp1 is not None and fp2 is not None and len(fp1) == 32
    assert cosine_similarity_int8(fp1, fp2) > 0.999

    v_orth = np.sin(np.arange(512, dtype=np.float32) * 0.7)
    fp_o = compress_vision_hidden_state(v_orth)
    assert fp_o is not None and abs(cosine_similarity_int8(fp1, fp_o)) < 0.45

    with tempfile.TemporaryDirectory() as tmp:
      spath = Path(tmp) / "state.json"
      fpath = Path(tmp) / "fp.json"
      save_replay_state({"mode": "off", "recording": False, "auto_learn": False}, spath)
      pub = VisionFingerprintPublisher(fp_path=fpath, state_path=spath, period_s=0.05, state_poll_s=0.0)
      assert pub.maybe_publish(v, now=10.0) is False
      assert not fpath.exists()

      save_replay_state({"mode": "shadow", "recording": False}, spath)
      assert pub.maybe_publish(v, now=11.0) is True
      got = read_replay_vision_fp(fpath, max_age_s=1.0, now=11.2)
      assert got == fp1

    # Featureless uniform wall keys must be rejected by match_vision_keyframes
    uniform_fp = tuple([12] * 32)
    m_s, _ = match_vision_keyframes(uniform_fp, -10.0, [-15.0, -13.0, -11.0, -9.0, -7.0], [uniform_fp] * 5)
    assert m_s is None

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

  def test_drive_0000029e_regressions_entry_smoothness_edge_freeze_seq_vision_loop_wrap(self):
    # 1. Lateral road-edge bias freezes at s_rel <= -8 m before corner curb flare (no +0.4..0.6 m inflation)
    raw = _simulate_commute_samples(self.REF_LAT, self.REF_LON, include_vision=True)
    route = build_recorded_route(raw, name="home -> work")
    assert route is not None and len(route.turns) == 2
    t0 = route.turns[0]
    assert t0.approach_edge_side_y5_m is not None
    # Strip lane_y0 & vision keys so edge-based lateral freeze and no-false-lon-bias are isolated cleanly
    t0_edge_only = type(t0)(**{
      **t0.__dict__,
      "approach_lane_y0_m": None,
      "approach_edge_side_y5_m": 3.2,
      "approach_vis_s": (),
      "approach_vis_fps": (),
      "approach_edge_s": (),
      "approach_edge_delta": (),
    })
    route_edge = type(route)(**{**route.__dict__, "turns": (t0_edge_only, route.turns[1])})

    with tempfile.TemporaryDirectory() as tmp:
      ctrl = RouteReplayController(routes_dir=Path(tmp) / "routes", state_path=Path(tmp) / "state.json", async_io=False)
      ctrl.mode = "shadow"
      ctrl.set_route(route_edge)
      # Approach with +0.80 m right GPS drift; right curb sits at 3.2 m up to -8 m then flares to 5.0 m in -7.5..-1 m
      lat_bias_at_minus8 = 0.0
      lat_bias_near_entry = 0.0
      for k in range(120):
        s_true = -24.0 + 0.19 * k  # -24.0 -> -1.4 m at ~9.5 m/s (dt=0.02s)
        if s_true > -1.0:
          break
        re_y5 = 3.2 if s_true <= -8.0 else (3.2 + 1.8 * min(1.0, (s_true + 8.0) / 6.0))
        lat_k, lon_k = enu_to_latlon(0.80, s_true, t0.anchor_lat, t0.anchor_lon)
        cmd = ctrl.step(RouteReplayObservation(
          dt=0.02, mode="shadow", lat_ready=True, v_ego=9.5,
          yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
          left_blinker=False, right_blinker=False,
          left_blindspot=False, right_blindspot=False,
          driver_override=False, model_curvature=0.0, model_valid=True,
          rear_lat=lat_k, rear_lon=lon_k, heading_deg=t0.in_heading_deg,
          hacc_m=0.35, gps_fused=True, pose_valid=True,
          lane_y0_m=None, left_road_edge_y5=-3.5, right_road_edge_y5=re_y5,
          left_road_edge_std=0.5, right_road_edge_std=0.5,
        ))
        if s_true <= -8.0:
          lat_bias_at_minus8 = cmd.lat_bias_m
        lat_bias_near_entry = cmd.lat_bias_m
      assert abs(lat_bias_at_minus8 - 0.80) < 0.12, lat_bias_at_minus8
      assert abs(lat_bias_near_entry - 0.80) < 0.12, (lat_bias_at_minus8, lat_bias_near_entry)

    # 2. Low-contrast residential vision sequence abstains; high-contrast sequence recovers +2.0 m shift
    base_vec = np.cos(np.arange(256, dtype=np.float32) * 0.31)
    delta_vec = np.sin(np.arange(256, dtype=np.float32) * 0.47)
    rec_s = [float(x) for x in range(-23, -1)]
    low_fps = []
    for s in rec_s:
      vec = base_vec + 0.03 * (s + 12.0) * delta_vec
      fp = compress_vision_hidden_state(vec)
      assert fp is not None
      low_fps.append(fp)
    assert vision_bank_contrast(rec_s, low_fps) < 0.16
    assert match_vision_sequence(rec_s[2:14], low_fps[2:14], rec_s, low_fps) == (None, 0.0)

    # High-contrast spatial sequence with GPS +2.0 m ahead of true position -> recovers ~ +2.0 m
    ae, an = latlon_to_enu(t0.anchor_lat, t0.anchor_lon, self.REF_LAT, self.REF_LON)
    hi_fps = [_spatial_vision_fp(ae, an + s) for s in rec_s]
    live_s_shifted = [s + 2.0 for s in range(-19, -5)]
    live_fps = [_spatial_vision_fp(ae, an + (ls - 2.0)) for ls in live_s_shifted]
    seq_shift, seq_sim = match_vision_sequence(live_s_shifted, live_fps, rec_s, hi_fps)
    assert seq_shift is not None and abs(seq_shift - 2.0) < 0.25 and seq_sim > 0.90, (seq_shift, seq_sim)

    # 3. Entry curvature stays smooth with +0.85 m lateral entry offset (no -270/-290 deg slam or 0-kappa pump)
    with tempfile.TemporaryDirectory() as tmp:
      ctrl = RouteReplayController(routes_dir=Path(tmp) / "routes", state_path=Path(tmp) / "state.json", async_io=False)
      ctrl.mode = "auto"
      ctrl.set_route(route)
      # Start at entry with 0.85 m right offset relative to anchor -> pure auto TRACKING over first 2.0 s
      e_off = 0.85
      n_pos = 0.0
      hdg = math.radians(t0.in_heading_deg)
      k_act = 0.0
      k_cmds: list[float] = []
      for _ in range(100):
        lat_k, lon_k = enu_to_latlon(e_off, n_pos, t0.anchor_lat, t0.anchor_lon)
        cmd = ctrl.step(RouteReplayObservation(
          dt=0.02, mode="auto", lat_ready=True, v_ego=4.0,
          yaw_rate_rad_s=4.0 * k_act, current_curvature=k_act,
          steering_angle_deg=-k_act * 2200.0,
          left_blinker=False, right_blinker=True,
          left_blindspot=False, right_blindspot=False,
          driver_override=False, model_curvature=0.01, model_valid=True,
          rear_lat=lat_k, rear_lon=lon_k, heading_deg=math.degrees(hdg) % 360.0,
          hacc_m=0.35, gps_fused=True, pose_valid=True,
        ))
        if cmd.phase == RouteReplayPhase.TRACKING:
          k_cmds.append(cmd.desired_curvature)
          k_act += (0.02 / 0.30) * (1.14 * cmd.desired_curvature - k_act)
        mid = hdg + 0.5 * 4.0 * k_act * 0.02
        e_off += 4.0 * math.sin(mid) * 0.02
        n_pos += 4.0 * math.cos(mid) * 0.02
        hdg = (hdg + 4.0 * k_act * 0.02) % (2.0 * math.pi)
      assert len(k_cmds) >= 50
      assert max(k_cmds[:30]) <= 0.095, f"Initial entry slammed too hard: {max(k_cmds[:30]):.4f}"
      assert max(k_cmds) <= max(t0.pts_kappa) + 0.025, f"Curvature overshot recorded turn: {max(k_cmds):.4f} vs {max(t0.pts_kappa):.4f}"
      assert min(k_cmds[10:]) > 0.008, f"Unwound mid-turn: {min(k_cmds[10:]):.4f}"

    # 4. refine_turn_from_pass syncs s_route_entry along anchor shift & match_pose wraps cleanly around closed loop
    samples_ref = [
      {
        "phase": "APPROACH",
        "heading_deg": t0.in_heading_deg,
        "hacc_m": 0.4,
        "shift_e": 0.0,
        "shift_n": +1.6,
        "s_rel_cal": -12.0 + 0.5 * k,
        "edge_side_y5_m": 3.2,
        "edge_std": 0.5,
      }
      for k in range(15)
    ] + [
      {
        "phase": "TRACKING",
        "heading_deg": t0.in_heading_deg + 9.0 * k,
        "hacc_m": 0.4,
        "track_err_e": 0.0,
        "track_err_n": +1.6,
      }
      for k in range(11)
    ]
    refined = refine_turn_from_pass(t0, samples_ref)
    assert refined is not None
    assert (refined.s_route_entry - t0.s_route_entry) > 0.70, (refined.s_route_entry, t0.s_route_entry)

    # Closed Northbound loop segment: end coincides with start -> match_pose wraps without global fallback
    loop_n = [float(i) for i in range(80)]
    loop_pts_e = tuple(0.0 for _ in loop_n)
    loop_pts_n = tuple(loop_n)
    loop_ll = [enu_to_latlon(e_, n_, self.REF_LAT, self.REF_LON) for e_, n_ in zip(loop_pts_e, loop_pts_n)]
    loop_route = RecordedRoute(
      version=2, route_id="loop", name="loop", created_at=0.0, total_distance_m=79.0,
      origin_lat=self.REF_LAT, origin_lon=self.REF_LON,
      pts_lat=tuple(p[0] for p in loop_ll), pts_lon=tuple(p[1] for p in loop_ll),
      pts_e=loop_pts_e, pts_n=loop_pts_n, pts_s=tuple(loop_n),
      pts_hdg_deg=tuple(0.0 for _ in loop_n), pts_kappa=tuple(0.0 for _ in loop_n),
      pts_v_ms=tuple(5.0 for _ in loop_n), turns=(),
    )
    # Near end of route (prev_idx=77) with ego wrapping back to n=1.5 m -> wraps cleanly to idx < 10
    w_lat, w_lon = enu_to_latlon(0.0, 1.5, self.REF_LAT, self.REF_LON)
    m_wrap = loop_route.match_pose(w_lat, w_lon, 0.0, prev_idx=77, allow_global_fallback=False)
    assert m_wrap is not None and m_wrap[0] < 10 and abs(m_wrap[1] - 1.5) < 0.25, m_wrap

  def test_imu_lock_and_exit_camera_handoff_gate(self):
    # 1. Pure IMU + wheel-distance lock: continuous +1.2 m mid-turn GNSS shift is completely ignored (gnss_corr_gain == 0.0)
    raw = _simulate_commute_samples(self.REF_LAT, self.REF_LON, include_vision=True)
    route = build_recorded_route(raw, name="home -> work")
    assert route is not None and len(route.turns) == 2
    t0 = route.turns[0]
    assert RouteReplayConfig().gnss_corr_gain == 0.0

    # Helper to run Turn 0 standalone from entry with configurable IMU/GPS/modelV2 conditions
    def _run_turn0(
      *,
      gnss_midturn_shift_e: float = 0.0,
      yaw_rate_scale: float = 1.0,
      use_20hz_ekf_yaw: bool = False,
      inject_ekf_glitch_at_step: int = -1,
      mc_fn=None,
      blend_spike_once: bool = False,
    ) -> dict:
      dt = 0.02
      e_pos, n_pos = 0.0, -0.2
      hdg = math.radians(t0.in_heading_deg)
      k_act = 0.0
      ctrl = RouteReplayController(routes_dir=Path(tmp_dir) / "routes", state_path=Path(tmp_dir) / "state.json", async_io=False)
      ctrl.mode = "auto"
      ctrl.auto_calibrate = False
      ctrl.set_route(route)
      ctrl._route_idx = max(0, int(round(t0.s_route_entry)) - 2)

      max_world_cte = 0.0
      max_track_hdg_err_deg = 0.0
      exit_reasons: list[str] = []
      saw_blend_cancel = False
      blend_spiked = False
      entered = False
      done = False
      done_s_ego = 0.0
      done_ex_err = 999.0
      done_str_deg = 999.0
      final_22_k: list[float] = []
      ekf_zoh = hdg

      for step in range(900):
        v = 4.2
        ti = t0.closest_index(e_pos, n_pos, start_idx=0, window=len(t0.pts_e))
        rth = t0.pts_theta_rad[ti]
        w_cte = abs((e_pos - t0.pts_e[ti]) * math.cos(rth) - (n_pos - t0.pts_n[ti]) * math.sin(rth))
        s_local = t0.pts_s[ti]
        if ti == len(t0.pts_s) - 1:
          ext = (e_pos - t0.pts_e[-1]) * math.sin(rth) + (n_pos - t0.pts_n[-1]) * math.cos(rth)
          if ext > 0.0:
            s_local = t0.pts_s[-1] + ext

        brg = math.degrees(hdg) % 360.0
        ex_err_true = abs(wrap_deg(t0.out_heading_deg - brg))
        shift_e = gnss_midturn_shift_e if (ctrl.phase == RouteReplayPhase.TRACKING) else 0.0
        rlat, rlon = enu_to_latlon(e_pos + shift_e, n_pos, t0.anchor_lat, t0.anchor_lon)

        if use_20hz_ekf_yaw:
          if step % 3 == 0:
            ekf_zoh = hdg
          imu_yaw = ekf_zoh + (math.radians(30.0) if step == inject_ekf_glitch_at_step else 0.0)
        else:
          imu_yaw = None

        if blend_spike_once and ctrl.phase == RouteReplayPhase.TRACKING and ctrl._exit_blend_active and not blend_spiked and ctrl._exit_blend_elapsed_s >= 0.18:
          mc = 0.08
          blend_spiked = True
        elif mc_fn is not None:
          mc = float(mc_fn(s_local, ex_err_true, w_cte, brg))
        else:
          mc = 0.002 if ex_err_true < 12.0 else 0.04

        was_blend = bool(ctrl.phase == RouteReplayPhase.TRACKING and ctrl._exit_blend_active)
        cmd = ctrl.step(RouteReplayObservation(
          dt=dt, mode="auto", lat_ready=True, v_ego=v,
          yaw_rate_rad_s=yaw_rate_scale * v * k_act, current_curvature=k_act,
          steering_angle_deg=-k_act * 2200.0,
          left_blinker=False, right_blinker=True,
          left_blindspot=False, right_blindspot=False,
          driver_override=False, model_curvature=mc, model_valid=True,
          rear_lat=rlat, rear_lon=rlon, heading_deg=brg,
          hacc_m=0.35, gps_fused=True, pose_valid=True,
          imu_yaw_rad=imu_yaw,
        ))
        assert cmd.desire_dir == TurnDirection.none
        if was_blend and cmd.phase == RouteReplayPhase.TRACKING and not ctrl._exit_blend_active:
          saw_blend_cancel = True

        if cmd.phase == RouteReplayPhase.TRACKING:
          entered = True
          max_world_cte = max(max_world_cte, w_cte)
          max_track_hdg_err_deg = max(max_track_hdg_err_deg, abs(wrap_deg(brg - math.degrees(ctrl._track_hdg_rad))))
          if 2.0 <= ex_err_true <= 22.0 and s_local <= t0.s_exit_local + 1.0:
            final_22_k.append(cmd.desired_curvature)
          exit_reasons.append(cmd.reason)
          k_act += (dt / 0.30) * (1.14 * cmd.desired_curvature - k_act)
        elif cmd.phase == RouteReplayPhase.DONE:
          done = True
          done_s_ego = s_local
          done_ex_err = ex_err_true
          done_str_deg = abs(-k_act * 2200.0)
          break

        mid = hdg + 0.5 * v * k_act * dt
        e_pos += v * math.sin(mid) * dt
        n_pos += v * math.cos(mid) * dt
        hdg = (hdg + v * k_act * dt) % (2.0 * math.pi)

      return {
        "entered": entered,
        "done": done,
        "max_world_cte": max_world_cte,
        "max_track_hdg_err_deg": max_track_hdg_err_deg,
        "exit_reasons": exit_reasons,
        "saw_blend_cancel": saw_blend_cancel,
        "done_s_ego": done_s_ego,
        "done_ex_err": done_ex_err,
        "done_str_deg": done_str_deg,
        "final_22_k": final_22_k,
      }

    with tempfile.TemporaryDirectory() as tmp_dir:
      res_gps_shift = _run_turn0(gnss_midturn_shift_e=1.2)
      assert res_gps_shift["entered"] and res_gps_shift["done"], res_gps_shift
      assert res_gps_shift["max_world_cte"] < 0.35, res_gps_shift

      # 2. 20 Hz EKF imu_yaw_rad anchor corrects 5% gyro under-read AND rejects 30 deg glitch spike
      res_ekf = _run_turn0(yaw_rate_scale=0.95, use_20hz_ekf_yaw=True, inject_ekf_glitch_at_step=120)
      assert res_ekf["done"], res_ekf
      assert res_ekf["max_track_hdg_err_deg"] < 1.5, res_ekf
      assert res_ekf["max_world_cte"] < 0.35, res_ekf

      # 3. No premature 22 deg re-crank & Camera Exit-Readiness Gate (mc = +0.08..+0.18 until s_exit + 7.5 m, then +0.002)
      def _phantom_right_exit(s_loc: float, ex_err: float, _cte: float, _brg: float) -> float:
        if ex_err <= 25.0 and s_loc < t0.s_exit_local + 7.5:
          return 0.14
        return 0.002

      res_gate = _run_turn0(mc_fn=_phantom_right_exit)
      assert res_gate["done"], res_gate
      assert res_gate["max_world_cte"] < 0.35, res_gate
      # No re-crank jump inside the final 22 deg (monotonically bounded unwind toward straight)
      if len(res_gate["final_22_k"]) >= 3:
        assert max(res_gate["final_22_k"][1:]) <= res_gate["final_22_k"][0] + 0.004, res_gate["final_22_k"]
      assert "replay_exit_blend" in res_gate["exit_reasons"], res_gate["exit_reasons"][-15:]
      assert res_gate["done_s_ego"] >= t0.s_exit_local + 7.5, (res_gate["done_s_ego"], t0.s_exit_local)
      assert res_gate["done_ex_err"] <= 6.0, res_gate
      assert res_gate["done_str_deg"] <= 20.0, res_gate

      # Mid-blend spike cancellation: spike to +0.08 halfway through blend -> cancels cleanly, re-settles & completes
      res_cancel = _run_turn0(mc_fn=_phantom_right_exit, blend_spike_once=True)
      assert res_cancel["done"] and res_cancel["saw_blend_cancel"], res_cancel

      # 4. Tangent extrapolation beyond pts_s[-1] & max-distance cap (14 m) when modelV2 stays permanently blind
      pe, pn, pth, pkap, _ = t0.point_at_s(t0.pts_s[-1] + 5.0)
      assert abs(pkap) < 1e-9
      assert abs(pe - (t0.pts_e[-1] + 5.0 * math.sin(t0.pts_theta_rad[-1]))) < 1e-6
      assert abs(pn - (t0.pts_n[-1] + 5.0 * math.cos(t0.pts_theta_rad[-1]))) < 1e-6

      res_cap = _run_turn0(mc_fn=lambda *_args: 0.12)
      assert res_cap["done"], res_cap
      assert res_cap["max_world_cte"] < 0.35, res_cap
      assert res_cap["done_str_deg"] <= 20.0, res_cap
      assert res_cap["done_ex_err"] <= 6.0, res_cap
      assert (t0.s_exit_local + 13.8) <= res_cap["done_s_ego"] <= (t0.s_exit_local + 15.5), (res_cap["done_s_ego"], t0.s_exit_local)

    # 5. ControlsExt._imu_yaw_rad helper validation
    sm_ok = {"deviceMotion": SimpleNamespace(orientationNED=SimpleNamespace(valid=True))}
    sm_bad = {"deviceMotion": SimpleNamespace(orientationNED=SimpleNamespace(valid=False))}
    pose_ok = SimpleNamespace(orientation=SimpleNamespace(yaw=1.234))
    pose_nan = SimpleNamespace(orientation=SimpleNamespace(yaw=float("nan")))
    assert ControlsExt._imu_yaw_rad(sm_ok, pose_ok) == 1.234
    assert ControlsExt._imu_yaw_rad(sm_bad, pose_ok) is None
    assert ControlsExt._imu_yaw_rad(sm_ok, pose_nan) is None
    assert ControlsExt._imu_yaw_rad(sm_ok, None) is None

  def test_part0_se2_recording_closure_and_saved_route_repair(self):
    def _measure_turn_closure(route_obj: RecordedRoute, t_idx: int) -> tuple[float, float, float, float]:
      t = route_obj.turns[t_idx]
      n_pts = len(t.pts_e)
      en_i = min(range(n_pts), key=lambda k: math.hypot(t.pts_e[k], t.pts_n[k]))
      ex_i = min(range(en_i, n_pts), key=lambda k: abs(t.pts_s[k] - t.s_exit_local))

      i_b = min(range(0, en_i + 1), key=lambda k: abs(t.pts_s[k] - (t.pts_s[en_i] - 1.0)))
      i_a = min(range(0, i_b + 1), key=lambda k: abs(t.pts_s[k] - (t.pts_s[en_i] - 5.0)))
      th_in = bearing_rad_enu(t.pts_e[i_b] - t.pts_e[i_a], t.pts_n[i_b] - t.pts_n[i_a])
      d_in = abs(math.degrees(wrap_rad(math.radians(t.in_heading_deg) - th_in)))

      o_a = min(range(ex_i, n_pts), key=lambda k: abs(t.pts_s[k] - (t.pts_s[ex_i] + 1.0)))
      o_b = min(range(o_a, n_pts), key=lambda k: abs(t.pts_s[k] - (t.pts_s[ex_i] + 6.0)))
      th_out = bearing_rad_enu(t.pts_e[o_b] - t.pts_e[o_a], t.pts_n[o_b] - t.pts_n[o_a])
      out_rad = math.radians(t.out_heading_deg)
      d_out = abs(math.degrees(wrap_rad(out_rad - th_out)))

      en_e, en_n = _interp_route_xy(route_obj, t.s_route_entry)
      ex_e, ex_n = _interp_route_xy(route_obj, t.s_route_exit)
      ex_dx, ex_dy = ex_e - en_e, ex_n - en_n
      cte_ex = (t.pts_e[ex_i] - ex_dx) * math.cos(out_rad) - (t.pts_n[ex_i] - ex_dy) * math.sin(out_rad)
      e10, n10, _, _, _ = t.point_at_s(t.s_exit_local + 10.0)
      ex10_dx = ex_dx + 10.0 * math.sin(out_rad)
      ex10_dy = ex_dy + 10.0 * math.cos(out_rad)
      cte_ex10 = (e10 - ex10_dx) * math.cos(out_rad) - (n10 - ex10_dy) * math.sin(out_rad)
      return d_in, d_out, cte_ex, cte_ex10

    # 1. Direct _align_se2_segment_to_enu with 45 deg odom offset, -5 deg gyro under-sweep, and +4% scale error
    odom_raw: list[tuple[float, float]] = []
    cx, cy, ch = 0.0, 0.0, math.radians(45.0)
    ds = 0.5
    e_idx, x_idx = -1, -1
    # 20 m straight (40 steps)
    for k in range(41):
      odom_raw.append((cx, cy))
      if k == 40:
        e_idx = len(odom_raw) - 1
        break
      cx += (ds * 1.04) * math.sin(ch)
      cy += (ds * 1.04) * math.cos(ch)
    # 90 deg turn under-swept to 85 deg over R=12 m (~38 steps)
    n_turn = 38
    d_th = math.radians(85.0) / n_turn
    for _ in range(n_turn):
      ch += d_th
      cx += (ds * 1.04) * math.sin(ch)
      cy += (ds * 1.04) * math.cos(ch)
      odom_raw.append((cx, cy))
    x_idx = len(odom_raw) - 1
    # 20 m straight exit
    for _ in range(40):
      cx += (ds * 1.04) * math.sin(ch)
      cy += (ds * 1.04) * math.cos(ch)
      odom_raw.append((cx, cy))

    closed = _align_se2_segment_to_enu(
      odom_raw,
      gps_anchor_xy=(0.0, 20.0),
      gps_in_hdg_rad=0.0,
      gps_exit_xy=(12.0, 32.0),
      entry_idx_in_seg=e_idx,
      exit_idx_in_seg=x_idx,
      gps_out_hdg_rad=math.pi / 2.0,
    )
    assert math.hypot(closed[e_idx][0] - 0.0, closed[e_idx][1] - 20.0) < 1e-6
    assert math.hypot(closed[x_idx][0] - 12.0, closed[x_idx][1] - 32.0) < 0.05
    out_brg = bearing_rad_enu(closed[x_idx + 12][0] - closed[x_idx + 2][0],
                              closed[x_idx + 12][1] - closed[x_idx + 2][1])
    assert abs(math.degrees(wrap_rad(math.pi / 2.0 - out_brg))) <= 1.5
    p_tail = closed[x_idx + 20]
    cte_tail = (p_tail[0] - 22.0) * math.cos(math.pi / 2.0) - (p_tail[1] - 32.0) * math.sin(math.pi / 2.0)
    assert abs(cte_tail) <= 0.25, cte_tail

    # 2. End-to-end RouteRecorder with 120 deg standstill initial heading error, 0.95x gyro under-read, 20 Hz imu_yaw_rad
    with tempfile.TemporaryDirectory() as tmp_dir:
      rec = RouteRecorder(routes_dir=Path(tmp_dir), async_io=False)
      rec.start("part0_recorder_test")
      e_t, n_t, h_t = 0.0, 0.0, 0.0
      v_t, dt = 5.0, 0.02
      ekf_yaw = h_t
      # 40 m straight -> 90 deg right turn (R=12 m) -> 40 m straight
      segs = [(40.0 / v_t, 0.0), ((0.5 * math.pi * 12.0) / v_t, 1.0 / 12.0), (40.0 / v_t, 0.0)]
      tick = 0
      for dur_s, kap in segs:
        n_steps = int(round(dur_s / dt))
        for _ in range(n_steps):
          rlat, rlon = enu_to_latlon(e_t, n_t, self.REF_LAT, self.REF_LON)
          true_brg = math.degrees(h_t) % 360.0
          obs_brg = (true_brg + 120.0) % 360.0 if tick == 0 else true_brg
          if tick % 3 == 0:
            ekf_yaw = h_t
          rec.step(
            dt, rlat, rlon, obs_brg, True, 0.35, v_t,
            0.95 * v_t * kap, kap, imu_yaw_rad=ekf_yaw,
          )
          mid = h_t + 0.5 * v_t * kap * dt
          e_t += v_t * math.sin(mid) * dt
          n_t += v_t * math.cos(mid) * dt
          h_t = (h_t + v_t * kap * dt) % (2.0 * math.pi)
          tick += 1

      rec_route = build_recorded_route(rec._samples, name="part0_recorder_test")
      assert rec_route is not None and len(rec_route.turns) == 1
      d_in, d_out, cte_ex, cte_ex10 = _measure_turn_closure(rec_route, 0)
      assert d_in <= 3.5, d_in
      assert d_out <= 1.5, d_out
      assert abs(cte_ex) <= 0.20, cte_ex
      assert abs(cte_ex10) <= 0.30, cte_ex10

      # 3. repair_recorded_route_turns + load_saved_route auto-repair & idempotency
      raw_clean = _simulate_commute_samples(self.REF_LAT, self.REF_LON, include_vision=True)
      clean_route = build_recorded_route(raw_clean, name="part0_repair_test")
      assert clean_route is not None and len(clean_route.turns) >= 1
      t0 = clean_route.turns[0]
      rot_err = math.radians(-6.5)  # rotate counter-clockwise (wide left exit, reproducing commute 1 failure)
      cr, sr = math.cos(rot_err), math.sin(rot_err)
      bad_e = tuple(e_ * cr + n_ * sr for e_, n_ in zip(t0.pts_e, t0.pts_n))
      bad_n = tuple(-e_ * sr + n_ * cr for e_, n_ in zip(t0.pts_e, t0.pts_n))
      bad_t0 = replace(
        t0,
        pts_e=bad_e,
        pts_n=bad_n,
        pts_theta_rad=tuple(wrap_rad(th + rot_err) for th in t0.pts_theta_rad),
        cal_passes=5,
      )
      corrupt_route = replace(
        clean_route,
        turns=(bad_t0,) + clean_route.turns[1:],
        cal_passes=5,
      )
      _, bad_d_out, _, bad_cte10 = _measure_turn_closure(corrupt_route, 0)
      assert bad_d_out > 5.0 and abs(bad_cte10) > 1.5, (bad_d_out, bad_cte10)

      rep_route, n_rep = repair_recorded_route_turns(corrupt_route)
      assert n_rep == 1, n_rep
      rep_t0 = rep_route.turns[0]
      assert rep_t0.cal_passes == 5
      assert rep_t0.anchor_lat == t0.anchor_lat and rep_t0.anchor_lon == t0.anchor_lon
      assert rep_t0.approach_vis_fps == t0.approach_vis_fps
      _, rep_d_out, rep_cte_ex, rep_cte10 = _measure_turn_closure(rep_route, 0)
      assert rep_d_out <= 1.5, rep_d_out
      assert abs(rep_cte_ex) <= 0.10, rep_cte_ex
      assert abs(rep_cte10) <= 0.25, rep_cte10

      rep_again, n_rep2 = repair_recorded_route_turns(rep_route)
      assert n_rep2 == 0 and rep_again is rep_route, n_rep2

      save_route_atomic(corrupt_route, Path(tmp_dir))
      loaded = load_saved_route(corrupt_route.route_id, Path(tmp_dir))
      assert loaded is not None
      assert repair_recorded_route_turns(loaded)[1] == 0
      _, load_d_out, _, load_cte10 = _measure_turn_closure(loaded, 0)
      assert load_d_out <= 1.5 and abs(load_cte10) <= 0.25, (load_d_out, load_cte10)

  def test_part05_gyro_scale_hdg_fusion_5m_leadin_and_straight_tail(self):
    # 1. Verify Part 0.5 config defaults
    cfg = RouteReplayConfig()
    assert cfg.entry_lead_m == 5.0
    assert cfg.exit_min_dist_m == 6.5
    assert cfg.exit_max_dist_m == 14.0
    assert cfg.gnss_corr_gain == 0.0
    assert cfg.gnss_hdg_corr_gain == 1.0

    # 2. Verify match_edge_opening_profile rejects DEC7_T2 widening ramp while accepting flat-baseline opening
    lon_ramp, _ = match_edge_opening_profile(
      live_s=[-14.0, -12.0, -10.0, -8.0, -6.0],
      live_delta=[1.5, 1.8, 2.1, 2.4, 2.7],
      rec_s=[-20.0, -18.0, -16.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0],
      rec_delta=[0.8, 1.3, 1.7, 2.0, 2.2, 2.5, 2.8, 3.0, 3.2],
    )
    assert lon_ramp is None, lon_ramp

    lon_flare, _ = match_edge_opening_profile(
      live_s=[-12.0, -10.0, -8.0, -6.0, -4.0],
      live_delta=[0.65, 0.9, 1.6, 2.9, 4.1],
      rec_s=[-20.0, -17.0, -14.0, -11.0, -8.0, -6.0, -4.0, -2.0],
      rec_delta=[0.6, 0.65, 0.62, 0.7, 1.2, 2.4, 3.8, 4.6],
    )
    assert lon_flare is not None, lon_flare

    # 3. Verify repair_recorded_route_turns refreshes stale out_heading_deg from route [rs+5..rs+15]
    raw_clean = _simulate_commute_samples(self.REF_LAT, self.REF_LON, include_vision=True)
    clean_route = build_recorded_route(raw_clean, name="part05_repair_test")
    assert clean_route is not None and len(clean_route.turns) >= 1
    t0 = clean_route.turns[0]
    rot_err = math.radians(-3.0)
    cr, sr = math.cos(rot_err), math.sin(rot_err)
    bad_t0 = replace(
      t0,
      out_heading_deg=(t0.out_heading_deg + 0.8) % 360.0,
      pts_e=tuple(e_ * cr + n_ * sr for e_, n_ in zip(t0.pts_e, t0.pts_n)),
      pts_n=tuple(-e_ * sr + n_ * cr for e_, n_ in zip(t0.pts_e, t0.pts_n)),
      pts_theta_rad=tuple(wrap_rad(th + rot_err) for th in t0.pts_theta_rad),
    )
    stale_route = replace(clean_route, turns=(bad_t0,) + clean_route.turns[1:])
    rep_route, n_rep = repair_recorded_route_turns(stale_route)
    assert n_rep >= 1, n_rep
    rt0 = rep_route.turns[0]
    assert abs(wrap_deg(rt0.out_heading_deg - t0.out_heading_deg)) <= 0.15, (rt0.out_heading_deg, t0.out_heading_deg)
    ex_i = min(range(len(rt0.pts_s)), key=lambda k: abs(rt0.pts_s[k] - rt0.s_exit_local))
    oa5 = min(range(ex_i, len(rt0.pts_s)), key=lambda k: abs(rt0.pts_s[k] - (rt0.s_exit_local + 5.0)))
    ob13 = min(range(oa5, len(rt0.pts_s)), key=lambda k: abs(rt0.pts_s[k] - (rt0.s_exit_local + 13.0)))
    th_out = bearing_rad_enu(rt0.pts_e[ob13] - rt0.pts_e[oa5], rt0.pts_n[ob13] - rt0.pts_n[oa5])
    assert abs(math.degrees(wrap_rad(math.radians(rt0.out_heading_deg) - th_out))) <= 0.30
    rep2, n_rep2 = repair_recorded_route_turns(rep_route)
    assert n_rep2 == 0 and rep2 is rep_route, n_rep2

    # 4. Closed-loop Tesla 1.14x / 0.30s lag turn with 0.965x IMU+gyro scale error, +1.2 m GPS lat drift,
    #    heading-only GNSS fusion verification, and 5 m lead-in pre-entry blinker drift recovery
    def _run_part05_sim(*, hdg_gain: float, preentry_drift: bool) -> dict[str, float | bool | None]:
      with tempfile.TemporaryDirectory() as tmp_dir:
        ctrl = RouteReplayController(
          cfg=RouteReplayConfig(gnss_hdg_corr_gain=hdg_gain),
          routes_dir=Path(tmp_dir) / "routes",
          state_path=Path(tmp_dir) / "state.json",
          async_io=False,
        )
        ctrl.mode = "blinker"
        ctrl.auto_calibrate = False
        ctrl.set_route(clean_route)
        ctrl._route_idx = max(0, int(round(t0.s_route_entry)) - 26)

        in_rad = math.radians(t0.in_heading_deg)
        out_rad = math.radians(t0.out_heading_deg)
        e = -26.0 * math.sin(in_rad)
        n = -26.0 * math.cos(in_rad)
        hdg = in_rad
        dt = 0.02
        ekf_yaw = hdg
        ekf_zoh = hdg
        kappa_act = 0.0
        entered = False
        done = False
        entry_s_rel = None
        max_entry_k = 0.0
        max_world_cte = 0.0
        max_arc_cte = 0.0
        done_ex_err = 999.0
        done_str_deg = 999.0
        done_s_over_exit = -999.0
        drift_e = 1.2 * math.cos(in_rad)
        drift_n = -1.2 * math.sin(in_rad)

        for step in range(2200):
          rlat, rlon = enu_to_latlon(e + drift_e, n + drift_n, t0.anchor_lat, t0.anchor_lon)
          fwd_rel = e * math.sin(in_rad) + n * math.cos(in_rad)
          ti = t0.closest_index(e, n, start_idx=0, window=len(t0.pts_e))
          rth = t0.pts_theta_rad[ti]
          w_cte = abs((e - t0.pts_e[ti]) * math.cos(rth) - (n - t0.pts_n[ti]) * math.sin(rth))
          s_rel = t0.pts_s[ti] - t0.s_entry_local

          v = 5.0 if fwd_rel < -5.0 else 4.2
          if step % 3 == 0:
            ekf_zoh = ekf_yaw

          cmd = ctrl.step(RouteReplayObservation(
            dt=dt,
            mode="blinker",
            lat_ready=True,
            v_ego=v,
            yaw_rate_rad_s=0.965 * v * kappa_act,
            current_curvature=kappa_act,
            steering_angle_deg=-kappa_act * 2145.0,
            left_blinker=False,
            right_blinker=True,
            left_blindspot=False,
            right_blindspot=False,
            driver_override=False,
            model_curvature=0.0 if t0.pts_s[ti] >= t0.s_exit_local else 0.04,
            model_valid=True,
            rear_lat=rlat,
            rear_lon=rlon,
            heading_deg=math.degrees(hdg) % 360.0,
            hacc_m=0.40,
            gps_fused=True,
            pose_valid=True,
            lane_y0_m=0.0 if fwd_rel < -5.0 else None,
            right_road_edge_y5=2.0,
            left_road_edge_y5=-4.0,
            right_road_edge_std=0.6 if fwd_rel < -5.0 else 2.5,
            left_road_edge_std=0.6,
            right_road_edge_open_delta=None,
            vision_fp=None,
            imu_yaw_rad=ekf_zoh,
          ))

          if cmd.phase == RouteReplayPhase.TRACKING:
            if not entered:
              entered = True
              entry_s_rel = s_rel
            if s_rel <= 0.0:
              max_entry_k = max(max_entry_k, abs(cmd.desired_curvature))
            else:
              max_arc_cte = max(max_arc_cte, w_cte)
            max_world_cte = max(max_world_cte, w_cte)
          elif entered and cmd.phase == RouteReplayPhase.DONE:
            done = True
            done_ex_err = math.degrees(wrap_rad(hdg - out_rad))
            done_str_deg = abs(-kappa_act * 2145.0)
            done_s_over_exit = t0.pts_s[ti] - t0.s_exit_local
            break

          target_k = cmd.desired_curvature if cmd.override_active else 0.0
          kappa_act += (dt / 0.30) * (1.14 * target_k - kappa_act)
          mid = hdg + 0.5 * v * kappa_act * dt
          e += v * math.sin(mid) * dt
          n += v * math.cos(mid) * dt
          hdg = (hdg + v * kappa_act * dt) % (2.0 * math.pi)
          ekf_yaw = (ekf_yaw + 0.965 * v * kappa_act * dt) % (2.0 * math.pi)
          if not entered and preentry_drift and -11.0 <= fwd_rel < -5.0:
            fwd_next = e * math.sin(in_rad) + n * math.cos(in_rad)
            frac = max(0.0, min(1.0, (fwd_next + 11.0) / 6.0))
            hdg = (in_rad + math.radians(4.0 * frac)) % (2.0 * math.pi)
            lat_off = -0.40 * frac
            e = fwd_next * math.sin(in_rad) + lat_off * math.cos(in_rad)
            n = fwd_next * math.cos(in_rad) - lat_off * math.sin(in_rad)
            ekf_yaw = hdg

        return {
          "entered": entered,
          "entry_s_rel": entry_s_rel,
          "max_entry_k": max_entry_k,
          "done": done,
          "done_s_over_exit": done_s_over_exit,
          "done_ex_err": done_ex_err,
          "done_str_deg": done_str_deg,
          "max_world_cte": max_world_cte,
          "max_arc_cte": max_arc_cte,
        }

    # 4a. Gyro 0.965x under-read: heading-only GNSS fusion (1.0) eliminates exit overshoot vs control (0.0)
    res_fused = _run_part05_sim(hdg_gain=1.0, preentry_drift=False)
    assert res_fused["entered"] and res_fused["entry_s_rel"] is not None
    assert -6.0 <= float(res_fused["entry_s_rel"]) <= -4.0, res_fused
    assert res_fused["done"] is True
    assert float(res_fused["done_s_over_exit"]) >= 6.5, res_fused
    assert abs(float(res_fused["done_ex_err"])) <= 1.2, res_fused
    assert abs(float(res_fused["done_str_deg"])) <= 10.0, res_fused
    assert float(res_fused["max_world_cte"]) < 0.30, res_fused

    res_nofuse = _run_part05_sim(hdg_gain=0.0, preentry_drift=False)
    assert res_nofuse["done"] is True and abs(float(res_nofuse["done_ex_err"])) > 2.5, res_nofuse

    # 4b. 5 m lead-in pre-entry blinker drift (+4 deg, -0.40 m) recovers smoothly before turn-in
    res_drift = _run_part05_sim(hdg_gain=1.0, preentry_drift=True)
    assert res_drift["entered"] and res_drift["entry_s_rel"] is not None
    assert -6.0 <= float(res_drift["entry_s_rel"]) <= -4.0, res_drift
    assert float(res_drift["max_entry_k"]) <= 0.095, res_drift
    assert res_drift["done"] is True
    assert float(res_drift["done_s_over_exit"]) >= 6.5, res_drift
    assert abs(float(res_drift["done_ex_err"])) <= 1.5, res_drift
    assert float(res_drift["max_arc_cte"]) < 0.30, res_drift


if __name__ == "__main__":
  unittest.main()
