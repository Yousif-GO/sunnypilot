"""Unit & Gate 1/2 closed-loop tests for Always-On Global Street-Indexed Turn Bank."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from openpilot.cereal import custom
from openpilot.sunnypilot.selfdrive.controls.lib.map_road_graph import (
  enu_to_latlon,
  wrap_deg,
  wrap_rad,
)
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import (
  RouteReplayConfig,
  RouteReplayController,
  RouteReplayObservation,
  RouteReplayPhase,
  RouteReplaySide,
  build_recorded_route,
  save_replay_state,
  save_route_atomic,
)
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay_vision import (
  VisionFingerprintPublisher,
  compress_vision_hidden_state,
)
from openpilot.sunnypilot.selfdrive.controls.lib.turn_bank import (
  BankTurn,
  PassiveTurnHarvester,
  TurnBankStore,
  cell_key_for_latlon,
  hour_bucket_from_ts,
  merge_bank_turns,
)


def _spatial_fp(seed_e: float, seed_n: float, lighting_shift: float = 0.0) -> tuple[int, ...]:
  idx = np.arange(256, dtype=np.float32)
  vec = (
    np.sin(0.23 * seed_e + 0.19 * seed_n + 0.11 * idx + lighting_shift)
    + 0.6 * np.cos(0.31 * seed_e - 0.17 * seed_n + 0.07 * idx - 0.5 * lighting_shift)
  )
  fp = compress_vision_hidden_state(vec)
  assert fp is not None
  return fp


def _make_turn_samples(
  ref_lat: float,
  ref_lon: float,
  *,
  in_hdg_deg: float = 0.0,
  side: int = 1,
  radius_m: float = 12.0,
  turn_deg: float = 90.0,
  lat_offset_m: float = 0.0,
  lon_offset_m: float = 0.0,
  v_ms: float = 5.0,
  lighting_shift: float = 0.0,
  hacc_m: float = 0.4,
) -> list[dict]:
  """Simulate a clean straight -> circular arc -> straight maneuver in ENU."""
  dt = 0.05
  in_rad = math.radians(in_hdg_deg)
  # Start 35 m before anchor (0, 0) along incoming heading, shifted by (lat_offset_m, lon_offset_m)
  e = (-35.0 + lon_offset_m) * math.sin(in_rad) + lat_offset_m * math.cos(in_rad)
  n = (-35.0 + lon_offset_m) * math.cos(in_rad) - lat_offset_m * math.sin(in_rad)
  hdg = in_rad
  arc_len = abs(math.radians(turn_deg)) * radius_m
  kappa_turn = float(side) / radius_m
  segs = [
    (35.0 / v_ms, 0.0),
    (arc_len / v_ms, kappa_turn),
    (35.0 / v_ms, 0.0),
  ]
  samples: list[dict] = []
  for dur_s, kap in segs:
    steps = max(2, int(round(dur_s / dt)))
    for _ in range(steps):
      lat, lon = enu_to_latlon(e, n, ref_lat, ref_lon)
      samples.append({
        "lat": lat,
        "lon": lon,
        "heading_deg": math.degrees(hdg) % 360.0,
        "v_ego": v_ms,
        "hacc_m": hacc_m,
        "odom_e": e,
        "odom_n": n,
        "odom_hdg_rad": hdg,
        "lane_y0_m": 0.0,
        "left_edge_y5": -3.5,
        "right_edge_y5": 2.2,
        "left_edge_std": 0.5,
        "right_edge_std": 0.5,
        "edge_open_l": 0.2,
        "edge_open_r": 0.2,
        "vis_fp": list(_spatial_fp(e, n, lighting_shift=lighting_shift)),
      })
      mid = hdg + 0.5 * v_ms * kap * dt
      e += v_ms * math.sin(mid) * dt
      n += v_ms * math.cos(mid) * dt
      hdg = (hdg + v_ms * kap * dt) % (2.0 * math.pi)
  return samples


def _make_bank_turn(
  ref_lat: float,
  ref_lon: float,
  *,
  in_hdg_deg: float = 0.0,
  side: int = 1,
  radius_m: float = 12.0,
  turn_deg: float = 90.0,
  lat_offset_m: float = 0.0,
  lon_offset_m: float = 0.0,
  lighting_shift: float = 0.0,
  hour_bucket: str = "day",
  ts: float = 1_796_900_000.0,
) -> BankTurn:
  samples = _make_turn_samples(
    ref_lat, ref_lon,
    in_hdg_deg=in_hdg_deg,
    side=side,
    radius_m=radius_m,
    turn_deg=turn_deg,
    lat_offset_m=lat_offset_m,
    lon_offset_m=lon_offset_m,
    lighting_shift=lighting_shift,
  )
  route = build_recorded_route(samples, name="unit_turn", created_at=ts)
  assert route is not None and len(route.turns) == 1
  return BankTurn.from_recorded_turn(route.turns[0], hour_bucket=hour_bucket, ts=ts)


class TestTurnBank(unittest.TestCase):
  REF_LAT = 23.581000
  REF_LON = 58.191000

  def test_bank_turn_persistence_sharding_and_corrupt_json_resilience(self):
    with tempfile.TemporaryDirectory() as tmp:
      bank_dir = Path(tmp) / "turn_bank"
      store_a = TurnBankStore(bank_dir=bank_dir)
      store_b = TurnBankStore(bank_dir=bank_dir)

      t_r = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0)
      saved, action = store_a.upsert_turn(t_r)
      assert saved is not None and action == "saved_new"
      assert saved.cell_key == cell_key_for_latlon(saved.anchor_lat, saved.anchor_lon)
      assert (bank_dir / "index.json").exists()
      assert (bank_dir / f"{saved.cell_key}.json").exists()

      # Cross-process / second store instance picks up updates via index.json invalidation
      assert store_b.stats()["turns"] == 1
      assert store_b.stats()["cells"] == 1
      loaded = store_b.get_turn(saved.turn_uid)
      assert loaded is not None and loaded.turn_uid == saved.turn_uid
      assert len(loaded.pts_e) == len(saved.pts_e)

      # Corrupt a cell JSON file -> store fails soft (no exception)
      corrupt_cell = bank_dir / f"{saved.cell_key}.json"
      corrupt_cell.write_text("{corrupt json", encoding="utf-8")
      store_c = TurnBankStore(bank_dir=bank_dir)
      r_slot, l_slot = store_c.query_upcoming_turns(self.REF_LAT, self.REF_LON, 0.0)
      assert r_slot is None and l_slot is None

  def test_se2_merge_curve_averaging_and_heading_wraparound(self):
    # Two normal passes straddling 0/360 deg (358 deg and 2 deg) -> circular mean must be ~0 deg, NEVER ~180 deg!
    t1 = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=358.0, side=1, radius_m=12.5, ts=1000.0)
    t2 = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=2.0, side=1, radius_m=10.5, ts=2000.0)
    merged = merge_bank_turns(t1, t2, weight=0.5, is_override=False, median_hacc_m=0.5)
    assert merged is not None
    assert abs(wrap_deg(merged.in_heading_deg - 0.0)) < 2.0, merged.in_heading_deg
    assert abs(wrap_deg(merged.out_heading_deg - 90.0)) < 2.5, merged.out_heading_deg
    # Peak curvature moves between R=12.5 (0.080) and R=10.5 (0.095)
    k1 = max(t1.pts_kappa)
    k2 = max(t2.pts_kappa)
    km = max(merged.pts_kappa)
    assert min(k1, k2) < km < max(k1, k2), (k1, km, k2)

    # Normal outlier (> 3.5 m lateral diff across arc) is rejected when is_override=False
    t_far = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=22.0, ts=3000.0)
    assert merge_bank_turns(t1, t_far, weight=0.5, is_override=False, median_hacc_m=0.5) is None

    # Explicit driver interruption replacement (w=0.65) succeeds, stores prev_backup, and rollback restores t1
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "turn_bank")
      s1, _ = store.upsert_turn(t1)
      assert s1 is not None
      s2, act = store.upsert_turn(t2, weight_override=0.65, is_override=True, median_hacc_m=0.5)
      assert s2 is not None and act == "updated_override"
      assert s2.override_updates == 1
      assert s2.prev_backup is not None
      assert max(s2.pts_kappa) > km  # w=0.65 shifts closer to tighter t2 than w=0.50

      rolled = store.rollback_last_update()
      assert rolled is not None and rolled.turn_uid == s1.turn_uid
      assert abs(max(rolled.pts_kappa) - max(s1.pts_kappa)) < 1e-4

  def test_multi_experience_vision_bank_k4_retention(self):
    t_day = _make_bank_turn(self.REF_LAT, self.REF_LON, lighting_shift=0.0, hour_bucket="day", ts=100.0)
    t_dusk = _make_bank_turn(self.REF_LAT, self.REF_LON, lighting_shift=1.4, hour_bucket="dusk", ts=200.0)
    t_night = _make_bank_turn(self.REF_LAT, self.REF_LON, lighting_shift=2.8, hour_bucket="night", ts=300.0)
    t_day2 = _make_bank_turn(self.REF_LAT, self.REF_LON, lighting_shift=2.1, hour_bucket="day", ts=400.0)
    t_night2 = _make_bank_turn(self.REF_LAT, self.REF_LON, lighting_shift=4.2, hour_bucket="night", ts=500.0)

    cur = t_day
    for nxt in (t_dusk, t_night, t_day2):
      cur = merge_bank_turns(cur, nxt, weight=0.25, median_hacc_m=0.5)
      assert cur is not None
    assert len(cur.vis_experiences) == 4
    assert {e.hour_bucket for e in cur.vis_experiences} == {"day", "dusk", "night"}

    # 5th distinct experience evicts oldest while capping at K=4
    cur5 = merge_bank_turns(cur, t_night2, weight=0.2, median_hacc_m=0.5)
    assert cur5 is not None and len(cur5.vis_experiences) == 4
    assert any(e.ts == 500.0 for e in cur5.vis_experiences)
    assert hour_bucket_from_ts is not None

  def test_dual_slot_query_ready_over_shadow_only_and_parallel_rejection(self):
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "turn_bank")
      t_r = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, ts=100.0)
      t_l = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=-1, radius_m=12.0, ts=110.0)
      # A second RIGHT turn 20 m further north along the same street
      t_r_far = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, lon_offset_m=22.0, ts=120.0)
      s_r, _ = store.upsert_turn(t_r)
      s_l, _ = store.upsert_turn(t_l)
      s_r_far, _ = store.upsert_turn(t_r_far)
      assert s_r is not None and s_l is not None and s_r_far is not None
      assert s_r.turn_uid != s_r_far.turn_uid

      # Ego 20 m south of junction heading North -> sees BOTH nearest R and L
      ego_lat, ego_lon = enu_to_latlon(0.0, -20.0, self.REF_LAT, self.REF_LON)
      slot_r, slot_l = store.query_upcoming_turns(ego_lat, ego_lon, 0.0)
      assert slot_r is not None and slot_r[0].turn_uid == s_r.turn_uid
      assert slot_l is not None and slot_l[0].turn_uid == s_l.turn_uid

      # Ego on parallel street 8.0 m east (> 6.5 m corridor) -> neither matches
      par_lat, par_lon = enu_to_latlon(8.0, -20.0, self.REF_LAT, self.REF_LON)
      p_r, p_l = store.query_upcoming_turns(par_lat, par_lon, 0.0)
      assert p_r is None and p_l is None

      # 3 consecutive unresolved overrides downgrade s_r to shadow_only
      for _ in range(3):
        downgraded = store.record_unresolved_override(s_r.turn_uid)
      assert downgraded is not None and downgraded.trust_state == "shadow_only"

      # Now query prefers healthy ready turn s_r_far over closer shadow_only s_r!
      slot_r2, _ = store.query_upcoming_turns(ego_lat, ego_lon, 0.0)
      assert slot_r2 is not None and slot_r2[0].turn_uid == s_r_far.turn_uid

      # Clean manual pass through s_r recovers it to ready with w=0.65 and clean_passes=1
      t_r_fix = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=10.5, ts=500.0)
      rec, act = store.upsert_turn(t_r_fix, median_hacc_m=0.5)
      assert rec is not None and act == "recovered_ready"
      assert rec.trust_state == "ready"
      assert rec.clean_passes == 1
      assert rec.consecutive_overrides == 0

  def test_import_recorded_route_auto_migration(self):
    with tempfile.TemporaryDirectory() as tmp:
      routes_dir = Path(tmp) / "routes"
      bank_dir = Path(tmp) / "turn_bank"
      samples = _make_turn_samples(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0)
      route = build_recorded_route(samples, name="legacy_commute", created_at=1000.0)
      assert route is not None and len(route.turns) == 1
      save_route_atomic(route, routes_dir)

      # First TurnBankStore init auto-migrates existing routes/*.json
      store = TurnBankStore(bank_dir=bank_dir, routes_dir=routes_dir)
      assert store.stats()["turns"] == 1
      ego_lat, ego_lon = enu_to_latlon(0.0, -18.0, self.REF_LAT, self.REF_LON)
      slot_r, slot_l = store.query_upcoming_turns(ego_lat, ego_lon, 0.0)
      assert slot_r is not None and slot_l is None
      assert slot_r[0].trust_state == "ready"

  def _drive_harvester_segments(
    self,
    harvester: PassiveTurnHarvester,
    segs: list[tuple[float, float]],
    *,
    in_hdg_deg: float = 0.0,
    v_ms: float = 5.0,
    lat_active: bool = False,
    replay_actuating: bool = False,
    driver_override: bool = False,
    interrupt_at_seg: tuple[int, str, int, float] | None = None,
    reverse_in_seg: int | None = None,
    hacc_m: float = 0.4,
  ) -> None:
    dt = 0.02
    in_rad = math.radians(in_hdg_deg)
    e = -35.0 * math.sin(in_rad)
    n = -35.0 * math.cos(in_rad)
    hdg = in_rad
    t_now = 100.0
    interrupted_done = False
    for seg_i, (length_m, kap) in enumerate(segs):
      v_seg = -1.0 if reverse_in_seg == seg_i else v_ms
      steps = max(2, int(round(length_m / max(abs(v_seg) * dt, 1e-3))))
      for step_i in range(steps):
        if interrupt_at_seg is not None and not interrupted_done and seg_i == interrupt_at_seg[0] and step_i == steps // 4:
          _, uid, side_i, out_h = interrupt_at_seg
          harvester.mark_interrupted_turn(uid, side_i, out_h, override_s=4.0, now=t_now)
          interrupted_done = True
        lat, lon = enu_to_latlon(e, n, self.REF_LAT, self.REF_LON)
        harvester.step(
          dt=dt,
          rear_lat=lat,
          rear_lon=lon,
          heading_deg=math.degrees(hdg) % 360.0,
          pose_valid=True,
          hacc_m=hacc_m,
          v_ego=v_seg,
          yaw_rate_rad_s=v_seg * kap,
          current_curvature=kap,
          lat_active=lat_active and not interrupted_done,
          replay_actuating=replay_actuating and not interrupted_done,
          driver_override=driver_override or interrupted_done,
          lane_y0_m=0.0,
          left_edge_y5=-3.5,
          right_edge_y5=2.2,
          left_edge_std=0.5,
          right_edge_std=0.5,
          vision_fp=_spatial_fp(e, n),
          imu_yaw_rad=hdg,
          now=t_now,
        )
        mid = hdg + 0.5 * v_seg * kap * dt
        e += v_seg * math.sin(mid) * dt
        n += v_seg * math.cos(mid) * dt
        hdg = (hdg + v_seg * kap * dt) % (2.0 * math.pi)
        t_now += dt

  def test_harvester_captures_clean_manual_turns_and_rejects_mads_uturn_reverse(self):
    arc90 = 0.5 * math.pi * 12.0
    # 1. Clean manual 90 deg right turn -> saved
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "bank")
      harv = PassiveTurnHarvester(store, async_io=False)
      self._drive_harvester_segments(harv, [(35.0, 0.0), (arc90, 1.0 / 12.0), (22.0, 0.0)], lat_active=False)
      assert store.stats()["turns"] == 1
      ev = harv.pop_recent_event()
      assert ev is not None and ev.kind == "saved_new" and ev.side == 1

    # 2. MADS-steered sweeping bend (lat_active=True throughout) -> rejected
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "bank")
      harv = PassiveTurnHarvester(store, async_io=False)
      self._drive_harvester_segments(harv, [(35.0, 0.0), (arc90, 1.0 / 12.0), (22.0, 0.0)], lat_active=True)
      assert store.stats()["turns"] == 0

    # 3. U-turn (> 155 deg) -> rejected
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "bank")
      harv = PassiveTurnHarvester(store, async_io=False)
      self._drive_harvester_segments(harv, [(35.0, 0.0), (math.pi * 8.0, -1.0 / 8.0), (22.0, 0.0)], lat_active=False)
      assert store.stats()["turns"] == 0

    # 4. Shallow bend (< 35 deg) -> rejected
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "bank")
      harv = PassiveTurnHarvester(store, async_io=False)
      self._drive_harvester_segments(harv, [(35.0, 0.0), (math.radians(22.0) * 15.0, 1.0 / 15.0), (22.0, 0.0)], lat_active=False)
      assert store.stats()["turns"] == 0

    # 5. Reverse gear inside window -> rejected
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "bank")
      harv = PassiveTurnHarvester(store, async_io=False)
      self._drive_harvester_segments(harv, [(25.0, 0.0), (3.0, 0.0), (15.0, 0.0), (arc90, 1.0 / 12.0), (22.0, 0.0)], reverse_in_seg=1)
      assert store.stats()["turns"] == 0

  def test_harvester_shadow_harvests_while_autonomous_replay_skips_curve_merge(self):
    arc90 = 0.5 * math.pi * 12.0
    # Autonomous replay_actuating=True without override -> skipped by harvester (no curve collapse)
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "bank")
      harv = PassiveTurnHarvester(store, async_io=False)
      self._drive_harvester_segments(harv, [(35.0, 0.0), (arc90, 1.0 / 12.0), (22.0, 0.0)], lat_active=False, replay_actuating=True)
      assert store.stats()["turns"] == 0

    # Shadow mode (replay_actuating=False, human steering) -> harvested in full
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "bank")
      harv = PassiveTurnHarvester(store, async_io=False)
      self._drive_harvester_segments(harv, [(35.0, 0.0), (arc90, 1.0 / 12.0), (22.0, 0.0)], lat_active=False, replay_actuating=False)
      assert store.stats()["turns"] == 1

  def test_harvester_interruption_cases_replace_abort_and_different_turn(self):
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "bank")
      t0 = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.5, ts=100.0)
      saved0, _ = store.upsert_turn(t0)
      assert saved0 is not None
      orig_k = max(saved0.pts_kappa)

      # Case 1: Driver overrides mid-turn and steers tighter right corner (R=9.5 m) -> updates w=0.65 + backup
      harv1 = PassiveTurnHarvester(store, async_io=False)
      self._drive_harvester_segments(
        harv1,
        [(35.0, 0.0), (0.5 * math.pi * 9.5, 1.0 / 9.5), (22.0, 0.0)],
        replay_actuating=True,
        interrupt_at_seg=(1, saved0.turn_uid, 1, saved0.out_heading_deg),
      )
      after1 = store.get_turn(saved0.turn_uid)
      assert after1 is not None and after1.override_updates == 1 and after1.prev_backup is not None
      assert max(after1.pts_kappa) > orig_k + 0.008
      ev1 = harv1.pop_recent_event()
      assert ev1 is not None and ev1.kind == "updated_override"

      # Case 2: Driver interrupts and drives straight through -> does NOT alter curve, increments consecutive_overrides
      harv2 = PassiveTurnHarvester(store, async_io=False)
      self._drive_harvester_segments(
        harv2,
        [(35.0, 0.0), (25.0, 0.0), (20.0, 0.0)],
        replay_actuating=True,
        interrupt_at_seg=(1, saved0.turn_uid, 1, saved0.out_heading_deg),
      )
      after2 = store.get_turn(saved0.turn_uid)
      assert after2 is not None and after2.consecutive_overrides == 1
      assert abs(max(after2.pts_kappa) - max(after1.pts_kappa)) < 1e-4

      # Case 3: Driver interrupts Right turn and instead turns Left -> Right untouched (+1 override), new Left saved
      harv3 = PassiveTurnHarvester(store, async_io=False)
      self._drive_harvester_segments(
        harv3,
        [(35.0, 0.0), (0.5 * math.pi * 11.0, -1.0 / 11.0), (22.0, 0.0)],
        replay_actuating=True,
        interrupt_at_seg=(1, saved0.turn_uid, 1, saved0.out_heading_deg),
      )
      assert store.stats()["turns"] == 2
      after3 = store.get_turn(saved0.turn_uid)
      assert after3 is not None and after3.consecutive_overrides == 2

  def test_harvester_rapid_s_curve_flushes_cleanly(self):
    # Right 90 deg turn followed 10 m later by a Left 90 deg turn -> BOTH captured cleanly!
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "bank")
      harv = PassiveTurnHarvester(store, async_io=False)
      arc = 0.5 * math.pi * 11.0
      self._drive_harvester_segments(
        harv,
        [(35.0, 0.0), (arc, 1.0 / 11.0), (10.5, 0.0), (arc, -1.0 / 11.0), (22.0, 0.0)],
        lat_active=False,
      )
      assert store.stats()["turns"] == 2

  def test_vision_fp_publisher_enabled_when_auto_learn_true_or_missing_state(self):
    with tempfile.TemporaryDirectory() as tmp:
      fp_path = Path(tmp) / "fp.json"
      st_path = Path(tmp) / "state.json"
      vec = np.sin(np.arange(128, dtype=np.float32) * 0.25)

      # Fresh Comma Four (no state.json yet) -> auto_learn defaults True -> publishes
      pub = VisionFingerprintPublisher(fp_path=fp_path, state_path=st_path, period_s=0.05, state_poll_s=0.0)
      assert pub.maybe_publish(vec, now=1.0) is True

      # Explicit mode=off + recording=False + auto_learn=True -> still publishes
      save_replay_state({"mode": "off", "recording": False, "auto_learn": True}, st_path)
      assert pub.maybe_publish(vec, now=1.2) is True

      # Explicit mode=off + recording=False + auto_learn=False -> disabled
      save_replay_state({"mode": "off", "recording": False, "auto_learn": False}, st_path)
      assert pub.maybe_publish(vec, now=1.4) is False

  def test_dual_slot_bank_blinker_selection_and_blinker_flip_bias_reset(self):
    with tempfile.TemporaryDirectory() as tmp:
      bank_dir = Path(tmp) / "turn_bank"
      store = TurnBankStore(bank_dir=bank_dir)
      t_r = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, ts=100.0)
      t_l = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=-1, radius_m=12.0, ts=110.0)
      store.upsert_turn(t_r)
      store.upsert_turn(t_l)

      ctrl = RouteReplayController(
        routes_dir=Path(tmp) / "routes",
        state_path=Path(tmp) / "state.json",
        bank_dir=bank_dir,
        async_io=False,
      )
      ctrl.mode = "blinker"
      ctrl.source_mode = "bank"
      ctrl.auto_learn = True

      # Approach 20 m south with NO blinker -> both slots exposed in HUD, zero actuation, Desire.none, suppress_stage2=True
      lat_p, lon_p = enu_to_latlon(0.8, -20.0, self.REF_LAT, self.REF_LON)
      cmd0 = ctrl.step(RouteReplayObservation(
        dt=0.02, mode="blinker", lat_ready=True, v_ego=5.0,
        yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
        left_blinker=False, right_blinker=False,
        left_blindspot=False, right_blindspot=False,
        driver_override=False, model_curvature=0.0, model_valid=True,
        rear_lat=lat_p, rear_lon=lon_p, heading_deg=0.0,
        hacc_m=0.4, gps_fused=True, pose_valid=True, lane_y0_m=0.0,
      ))
      assert cmd0.override_active is False
      assert cmd0.hold_blinker_lat is False
      assert cmd0.desire_dir == custom.ModelDataV2SP.TurnDirection.none
      assert cmd0.suppress_stage2 is True
      assert cmd0.avail_right_m is not None and 15.0 <= cmd0.avail_right_m <= 25.0
      assert cmd0.avail_left_m is not None and 15.0 <= cmd0.avail_left_m <= 25.0

      # Flick right blinker -> builds positive lateral bias for RIGHT slot
      for k in range(20):
        lat_k, lon_k = enu_to_latlon(0.8, -19.0 + 0.1 * k, self.REF_LAT, self.REF_LON)
        cmd_r = ctrl.step(RouteReplayObservation(
          dt=0.02, mode="blinker", lat_ready=True, v_ego=5.0,
          yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
          left_blinker=False, right_blinker=True,
          left_blindspot=False, right_blindspot=False,
          driver_override=False, model_curvature=0.0, model_valid=True,
          rear_lat=lat_k, rear_lon=lon_k, heading_deg=0.0,
          hacc_m=0.4, gps_fused=True, pose_valid=True, lane_y0_m=0.0,
        ))
      assert cmd_r.side == RouteReplaySide.RIGHT
      assert cmd_r.hold_blinker_lat is True
      assert cmd_r.lat_bias_m > 0.35

      # Flip blinker from Right to Left mid-approach -> bias MUST reset cleanly (not carry stale Right bias)
      cmd_l = ctrl.step(RouteReplayObservation(
        dt=0.02, mode="blinker", lat_ready=True, v_ego=5.0,
        yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
        left_blinker=True, right_blinker=False,
        left_blindspot=False, right_blindspot=False,
        driver_override=False, model_curvature=0.0, model_valid=True,
        rear_lat=lat_k, rear_lon=lon_k, heading_deg=0.0,
        hacc_m=0.4, gps_fused=True, pose_valid=True, lane_y0_m=0.0,
      ))
      assert cmd_l.side == RouteReplaySide.LEFT
      assert abs(cmd_l.lat_bias_m) < 0.12

  def test_auto_mode_bank_safety_gate_ambiguous_and_single_pass(self):
    with tempfile.TemporaryDirectory() as tmp:
      bank_dir = Path(tmp) / "turn_bank"
      store = TurnBankStore(bank_dir=bank_dir)
      t_r = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, ts=100.0)
      store.upsert_turn(t_r)  # clean_passes == 1

      ctrl = RouteReplayController(
        routes_dir=Path(tmp) / "routes",
        state_path=Path(tmp) / "state.json",
        bank_dir=bank_dir,
        async_io=False,
      )
      ctrl.mode = "auto"
      ctrl.source_mode = "bank"
      ctrl.auto_learn = False

      # 1. Single-pass turn (clean_passes=1 < 2) without blinker -> must NOT enter TRACKING in auto mode
      lat_e, lon_e = enu_to_latlon(0.0, -3.0, self.REF_LAT, self.REF_LON)
      cmd1 = ctrl.step(RouteReplayObservation(
        dt=0.02, mode="auto", lat_ready=True, v_ego=4.5,
        yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
        left_blinker=False, right_blinker=False,
        left_blindspot=False, right_blindspot=False,
        driver_override=False, model_curvature=0.0, model_valid=True,
        rear_lat=lat_e, rear_lon=lon_e, heading_deg=0.0,
        hacc_m=0.4, gps_fused=True, pose_valid=True,
      ))
      assert cmd1.phase != RouteReplayPhase.TRACKING and cmd1.override_active is False

      # 2. Promote right turn to clean_passes == 2 AND add a left turn at same intersection -> ambiguous -> refuses unblinkered auto!
      t_r2 = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, ts=200.0)
      t_l = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=-1, radius_m=12.0, ts=210.0)
      store.upsert_turn(t_r2)
      store.upsert_turn(t_l)
      ctrl._last_bank_query_t = -1e9
      cmd2 = ctrl.step(RouteReplayObservation(
        dt=0.02, mode="auto", lat_ready=True, v_ego=4.5,
        yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
        left_blinker=False, right_blinker=False,
        left_blindspot=False, right_blindspot=False,
        driver_override=False, model_curvature=0.0, model_valid=True,
        rear_lat=lat_e, rear_lon=lon_e, heading_deg=0.0,
        hacc_m=0.4, gps_fused=True, pose_valid=True,
      ))
      assert cmd2.phase != RouteReplayPhase.TRACKING and cmd2.override_active is False

    # 3. Strictly ONE ready turn with clean_passes >= 2 -> auto enters TRACKING without blinker!
    with tempfile.TemporaryDirectory() as tmp:
      bank_dir = Path(tmp) / "turn_bank"
      store = TurnBankStore(bank_dir=bank_dir)
      store.upsert_turn(_make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, ts=100.0))
      store.upsert_turn(_make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, ts=200.0))
      ctrl = RouteReplayController(
        routes_dir=Path(tmp) / "routes",
        state_path=Path(tmp) / "state.json",
        bank_dir=bank_dir,
        async_io=False,
      )
      ctrl.mode = "auto"
      ctrl.source_mode = "bank"
      ctrl.auto_learn = False
      lat_e, lon_e = enu_to_latlon(0.0, -3.0, self.REF_LAT, self.REF_LON)
      cmd3 = ctrl.step(RouteReplayObservation(
        dt=0.02, mode="auto", lat_ready=True, v_ego=4.5,
        yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
        left_blinker=False, right_blinker=False,
        left_blindspot=False, right_blindspot=False,
        driver_override=False, model_curvature=0.0, model_valid=True,
        rear_lat=lat_e, rear_lon=lon_e, heading_deg=0.0,
        hacc_m=0.4, gps_fused=True, pose_valid=True,
      ))
      assert cmd3.phase == RouteReplayPhase.TRACKING and cmd3.override_active is True

  def test_gate2_end_to_end_learn_replay_interrupt_converge(self):
    """Gate 2 closed-loop Tesla dynamics: Pass 1 auto-learn -> Pass 2 blinker replay -> Pass 3 mid-turn tighten -> Pass 4 converged."""
    with tempfile.TemporaryDirectory() as tmp:
      bank_dir = Path(tmp) / "turn_bank"
      routes_dir = Path(tmp) / "routes"
      state_path = Path(tmp) / "state.json"

      def _run_pass(
        ctrl: RouteReplayController,
        *,
        manual_radius: float | None = None,
        override_to_radius: float | None = None,
        gps_lat_drift: float = 0.0,
      ) -> dict:
        dt = 0.02
        e, n, hdg = 0.0, -35.0, 0.0
        ekf_yaw = 0.0
        k_act = 0.0
        entered = False
        done = False
        yielded = False
        saw_toast = ""
        turn_peak_k = 0.0
        manual_arc_done = 0.0
        in_manual_arc = False
        prev_lat_active = False

        for _step in range(2500):
          rlat, rlon = enu_to_latlon(e + gps_lat_drift, n, self.REF_LAT, self.REF_LON)
          v = 5.0 if n < -5.0 else 4.2
          brg = math.degrees(hdg) % 360.0

          # Trigger mid-turn human override once car is 20 deg into the turn
          do_override = False
          if override_to_radius is not None and entered and not yielded and wrap_deg(brg) >= 20.0:
            do_override = True

          in_straight_exit = abs(wrap_deg(brg - 90.0)) < 10.0 and e > 10.0
          cmd = ctrl.step(RouteReplayObservation(
            dt=dt, mode="blinker", lat_ready=True, v_ego=v,
            yaw_rate_rad_s=0.965 * v * k_act, current_curvature=k_act,
            steering_angle_deg=-k_act * 2145.0,
            left_blinker=False, right_blinker=(n >= -28.0 and not in_straight_exit),
            left_blindspot=False, right_blindspot=False,
            driver_override=do_override,
            model_curvature=0.0 if in_straight_exit else 0.03,
            model_valid=True,
            rear_lat=rlat, rear_lon=rlon, heading_deg=brg,
            hacc_m=0.40, gps_fused=True, pose_valid=True,
            lane_y0_m=0.0 if n < -5.0 else None,
            right_road_edge_y5=2.2, left_road_edge_y5=-3.5,
            right_road_edge_std=0.5 if n < -5.0 else 2.5, left_road_edge_std=0.5,
            vision_fp=_spatial_fp(e, n),
            imu_yaw_rad=ekf_yaw,
            lat_active=prev_lat_active,
          ))
          prev_lat_active = bool(cmd.override_active)
          if cmd.toast:
            saw_toast = cmd.toast

          if cmd.phase == RouteReplayPhase.TRACKING:
            entered = True
            turn_peak_k = max(turn_peak_k, abs(cmd.desired_curvature))
          elif cmd.phase == RouteReplayPhase.YIELDED:
            yielded = True
          elif entered and cmd.phase == RouteReplayPhase.DONE:
            done = True

          # Vehicle physics
          if manual_radius is not None:
            arc_len = 0.5 * math.pi * manual_radius
            if n >= 0.0 and not in_manual_arc and manual_arc_done == 0.0:
              in_manual_arc = True
            if in_manual_arc:
              target_k = 1.0 / manual_radius
              manual_arc_done += v * dt
              if manual_arc_done >= arc_len:
                in_manual_arc = False
            else:
              target_k = 0.0
          elif yielded and override_to_radius is not None:
            rem_rad = max(0.0, wrap_rad(math.radians(90.0) - hdg))
            target_k = (1.0 / override_to_radius) if rem_rad > math.radians(3.0) else 0.0
          elif cmd.override_active:
            target_k = cmd.desired_curvature
          else:
            target_k = 0.0

          k_act += (dt / 0.30) * (1.14 * target_k - k_act) if cmd.override_active else (dt / 0.15) * (target_k - k_act)
          mid = hdg + 0.5 * v * k_act * dt
          e += v * math.sin(mid) * dt
          n += v * math.cos(mid) * dt
          hdg = (hdg + v * k_act * dt) % (2.0 * math.pi)
          ekf_yaw = (ekf_yaw + 0.965 * v * k_act * dt) % (2.0 * math.pi)

          if e > 36.0:
            break

        return {
          "entered": entered,
          "done": done,
          "yielded": yielded,
          "saw_toast": saw_toast,
          "turn_peak_k": turn_peak_k,
          "final_hdg": math.degrees(hdg) % 360.0,
        }

      # Pass 1: Brand-new street (empty Turn Bank), human drives 90 deg R=13.0 m turn -> auto-learned!
      ctrl1 = RouteReplayController(routes_dir=routes_dir, state_path=state_path, bank_dir=bank_dir, async_io=False)
      ctrl1.mode = "blinker"
      ctrl1.source_mode = "bank"
      ctrl1.auto_learn = True
      p1 = _run_pass(ctrl1, manual_radius=13.0)
      assert p1["entered"] is False
      assert ctrl1.turn_bank.stats()["turns"] == 1
      assert "SAVED" in p1["saw_toast"]

      # Pass 2: Same street with +1.0 m GPS drift & right blinker -> automatically executes learned turn!
      ctrl2 = RouteReplayController(routes_dir=routes_dir, state_path=state_path, bank_dir=bank_dir, async_io=False)
      ctrl2.mode = "blinker"
      ctrl2.source_mode = "bank"
      ctrl2.auto_learn = True
      p2 = _run_pass(ctrl2, gps_lat_drift=1.0)
      assert p2["entered"] is True and p2["done"] is True
      assert abs(wrap_deg(p2["final_hdg"] - 90.0)) < 5.0

      # Pass 3: Driver interrupts mid-turn and tightens to R=9.0 m -> immediate YIELDED, bank updated!
      ctrl3 = RouteReplayController(routes_dir=routes_dir, state_path=state_path, bank_dir=bank_dir, async_io=False)
      ctrl3.mode = "blinker"
      ctrl3.source_mode = "bank"
      ctrl3.auto_learn = True
      p3 = _run_pass(ctrl3, override_to_radius=9.0)
      assert p3["entered"] is True and p3["yielded"] is True
      assert "UPDATED" in p3["saw_toast"]

      # Pass 4: Next drive replays the tighter corrected curve!
      ctrl4 = RouteReplayController(routes_dir=routes_dir, state_path=state_path, bank_dir=bank_dir, async_io=False)
      ctrl4.mode = "blinker"
      ctrl4.source_mode = "bank"
      ctrl4.auto_learn = True
      p4 = _run_pass(ctrl4)
      assert p4["entered"] is True and p4["done"] is True
      assert p4["turn_peak_k"] > p2["turn_peak_k"] + 0.008

  def test_source_mode_switch_and_multi_experience_vision_approach(self):
    with tempfile.TemporaryDirectory() as tmp:
      bank_dir = Path(tmp) / "turn_bank"
      store = TurnBankStore(bank_dir=bank_dir)
      # Save day + night experiences for the same corner
      t_day = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, lighting_shift=0.0, hour_bucket="day", ts=100.0)
      t_night = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, lighting_shift=3.1, hour_bucket="night", ts=200.0)
      store.upsert_turn(t_day)
      store.upsert_turn(t_night)

      ctrl = RouteReplayController(
        cfg=RouteReplayConfig(),
        routes_dir=Path(tmp) / "routes",
        state_path=Path(tmp) / "state.json",
        bank_dir=bank_dir,
        async_io=False,
      )
      ctrl.mode = "shadow"
      ctrl.source_mode = "bank"
      ctrl.auto_learn = False

      # Drive approach at night with +2.0 m longitudinal GPS drift -> matches night vision experience!
      lon_bias_end = 0.0
      for k in range(30):
        s_true = -21.0 + 0.6 * k
        if s_true > -3.0:
          break
        lat_k, lon_k = enu_to_latlon(0.0, s_true + 2.0, self.REF_LAT, self.REF_LON)
        cmd = ctrl.step(RouteReplayObservation(
          dt=0.10, mode="shadow", lat_ready=True, v_ego=6.0,
          yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
          left_blinker=False, right_blinker=True,
          left_blindspot=False, right_blindspot=False,
          driver_override=False, model_curvature=0.0, model_valid=True,
          rear_lat=lat_k, rear_lon=lon_k, heading_deg=0.0,
          hacc_m=0.4, gps_fused=True, pose_valid=True,
          vision_fp=_spatial_fp(0.0, s_true, lighting_shift=3.1),
        ))
        lon_bias_end = cmd.lon_bias_m
      assert lon_bias_end > 0.7, lon_bias_end

      # Switching source_mode from bank -> route clears active turn cleanly
      ctrl._apply_state({"mode": "shadow", "source_mode": "route", "auto_learn": False, "recording": False})
      assert ctrl.source_mode == "route" and ctrl._active_turn is None

  def test_renderer_bank_preview_and_toast_pills(self):
    from openpilot.sunnypilot.selfdrive.controls.lib.turn_bank import (
      HUD_COL_APPROACH,
      HUD_COL_FOLLOW,
      HUD_COL_REC,
      HUD_COL_SHADOW,
      HUD_COL_TRACK_CORE,
      HUD_COL_WARN,
      format_replay_pill,
      is_replay_hud_visible,
    )

    now = 100.0
    # OFF without toast is hidden; OFF with toast is visible
    assert not is_replay_hud_visible({"t": now, "phase": "OFF", "toast": ""}, now)
    assert is_replay_hud_visible({"t": now, "phase": "OFF", "toast": "SAVED NEW R"}, now)
    # Stale payload is hidden even with toast
    assert not is_replay_hud_visible({"t": now - 2.0, "phase": "OFF", "toast": "SAVED NEW R"}, now)

    # Toast pill formatting
    label, col, dot = format_replay_pill({"phase": "OFF", "toast": "SAVED NEW R"})
    assert label == "SAVED NEW R" and col == HUD_COL_FOLLOW and not dot

    label, col, dot = format_replay_pill({"phase": "FOLLOWING_ROUTE", "source_mode": "bank", "toast": "UPDATED R TURN"})
    assert label == "UPDATED R TURN" and col == HUD_COL_FOLLOW and not dot

    label, col, dot = format_replay_pill({"phase": "FOLLOWING_ROUTE", "source_mode": "bank", "toast": "BANK SHADOW R"})
    assert label == "BANK SHADOW R" and col == HUD_COL_WARN and not dot

    # Toast does NOT override active RECORDING or TRACKING pills
    label, col, dot = format_replay_pill({
      "phase": "RECORDING", "rec_dist_m": 1230.0, "rec_turns": 3, "toast": "SAVED NEW R",
    })
    assert label == "REC  1.23km  3T" and col == HUD_COL_REC and dot

    label, col, dot = format_replay_pill({
      "phase": "TRACKING", "mode": "blinker", "side": "RIGHT", "cte_m": 0.12, "toast": "SAVED NEW R",
    })
    assert label == "TRACK R  c+0.1m" and col == HUD_COL_TRACK_CORE and not dot

    # Dual-slot unarmed bank preview (no ribbon pts)
    label, col, dot = format_replay_pill({
      "phase": "APPROACH", "mode": "blinker", "source_mode": "bank", "side": "RIGHT",
      "dist_m": 28.0, "avail_r_m": 28.0, "avail_l_m": 34.0, "pts": [],
    })
    assert label == "BANK R 28m · L 34m" and col == HUD_COL_FOLLOW and not dot

    # Single-slot unarmed bank previews
    label, col, _ = format_replay_pill({
      "phase": "APPROACH", "mode": "blinker", "source_mode": "bank", "side": "RIGHT",
      "dist_m": 28.0, "avail_r_m": 28.0, "avail_l_m": None, "pts": [],
    })
    assert label == "BANK R 28m" and col == HUD_COL_FOLLOW

    label, col, _ = format_replay_pill({
      "phase": "APPROACH", "mode": "blinker", "source_mode": "bank", "side": "LEFT",
      "dist_m": 34.0, "avail_r_m": None, "avail_l_m": 34.0, "pts": [],
    })
    assert label == "BANK L 34m" and col == HUD_COL_FOLLOW

    # Armed bank approach (ribbon pts present) shows active BLINK / REPLAY pill
    label, col, _ = format_replay_pill({
      "phase": "APPROACH", "mode": "blinker", "source_mode": "bank", "side": "RIGHT",
      "dist_m": 24.0, "avail_r_m": 24.0, "avail_l_m": 30.0, "pts": [[5.0, 0.0], [10.0, 0.5]],
    })
    assert label == "BLINK R  24m" and col == HUD_COL_APPROACH

    # Shadow-only bank turn warns clearly
    label, col, _ = format_replay_pill({
      "phase": "APPROACH", "mode": "blinker", "source_mode": "bank", "side": "RIGHT",
      "dist_m": 22.0, "shadow_only": True, "avail_r_m": 22.0, "pts": [],
    })
    assert label == "BANK SHADOW R  22m" and col == HUD_COL_WARN

    # Bank following status
    label, col, _ = format_replay_pill({
      "phase": "FOLLOWING_ROUTE", "mode": "blinker", "source_mode": "bank", "bank_turns": 12,
    })
    assert label == "BANK  12T READY" and col == HUD_COL_FOLLOW

    # Legacy saved-route pills unchanged
    label, col, _ = format_replay_pill({
      "phase": "APPROACH", "mode": "shadow", "source_mode": "route", "side": "RIGHT",
      "dist_m": 28.0, "bias_m": 0.2, "lon_bias_m": -0.3,
    })
    assert label == "SHADOW R  28m  b+0.2 s-0.3" and col == HUD_COL_SHADOW

    label, col, _ = format_replay_pill({"phase": "FOLLOWING_ROUTE", "mode": "blinker", "source_mode": "route"})
    assert label == "REPLAY  ON ROUTE" and col == HUD_COL_FOLLOW

    label, col, _ = format_replay_pill({"phase": "OFF_ROUTE", "mode": "blinker", "source_mode": "route"})
    assert label == "REPLAY  OFF ROUTE" and col == HUD_COL_WARN

  def test_cli_import_routes_to_turn_bank(self):
    from tools.scripts.import_routes_to_turn_bank import import_routes_dir

    with tempfile.TemporaryDirectory() as tmp:
      routes_dir = Path(tmp) / "routes"
      bank_dir = Path(tmp) / "turn_bank"
      samples_a = _make_turn_samples(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0)
      samples_b = _make_turn_samples(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=11.0)
      samples_c = _make_turn_samples(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=-1, radius_m=12.0)

      ra = build_recorded_route(samples_a, name="commute_a", created_at=100.0)
      rb = build_recorded_route(samples_b, name="commute_b", created_at=200.0)
      rc = build_recorded_route(samples_c, name="commute_c", created_at=300.0)
      assert ra is not None and rb is not None and rc is not None
      save_route_atomic(ra, routes_dir)
      save_route_atomic(rb, routes_dir)
      save_route_atomic(rc, routes_dir)

      summary = import_routes_dir(routes_dir, bank_dir)
      assert summary["routes_processed"] == 3, summary
      assert summary["raw_turns_seen"] == 3, summary
      assert summary["bank_turns"] == 2, summary  # r_a and r_b deduplicated/merged into 1 R turn, r_c is 1 L turn
      assert summary["bank_cells"] >= 1, summary

      store = TurnBankStore(bank_dir=bank_dir)
      ego_lat, ego_lon = enu_to_latlon(0.0, -18.0, self.REF_LAT, self.REF_LON)
      slot_r, slot_l = store.query_upcoming_turns(ego_lat, ego_lon, 0.0)
      assert slot_r is not None and slot_l is not None
      assert slot_r[0].clean_passes >= 2
      assert slot_l[0].clean_passes == 1

  def test_auto_mode_never_steers_opposite_to_blinker_or_during_hazards(self):
    with tempfile.TemporaryDirectory() as tmp:
      bank_dir = Path(tmp) / "turn_bank"
      store = TurnBankStore(bank_dir=bank_dir)
      # Save a ready 2-pass LEFT turn only (no right turn at this junction)
      t_l1 = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=-1, radius_m=12.0, ts=100.0)
      t_l2 = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=-1, radius_m=12.0, ts=200.0)
      store.upsert_turn(t_l1)
      store.upsert_turn(t_l2)

      ctrl = RouteReplayController(
        cfg=RouteReplayConfig(),
        routes_dir=Path(tmp) / "routes",
        state_path=Path(tmp) / "state.json",
        bank_dir=bank_dir,
        async_io=False,
      )
      ctrl.mode = "auto"
      ctrl.source_mode = "bank"
      ctrl.auto_learn = False

      # 1. Right blinker active near entry -> MUST NOT steer left!
      lat_en, lon_en = enu_to_latlon(0.0, -2.0, self.REF_LAT, self.REF_LON)
      cmd_r = ctrl.step(RouteReplayObservation(
        dt=0.01, mode="auto", lat_ready=True, v_ego=5.0,
        yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
        left_blinker=False, right_blinker=True,
        left_blindspot=False, right_blindspot=False,
        driver_override=False, model_curvature=0.0, model_valid=True,
        rear_lat=lat_en, rear_lon=lon_en, heading_deg=0.0,
        hacc_m=0.4, gps_fused=True, pose_valid=True,
      ))
      assert not cmd_r.override_active, cmd_r
      assert cmd_r.phase != RouteReplayPhase.TRACKING, cmd_r

      # 2. Both blinkers (hazards) active near entry -> MUST NOT steer left!
      cmd_haz = ctrl.step(RouteReplayObservation(
        dt=0.01, mode="auto", lat_ready=True, v_ego=5.0,
        yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
        left_blinker=True, right_blinker=True,
        left_blindspot=False, right_blindspot=False,
        driver_override=False, model_curvature=0.0, model_valid=True,
        rear_lat=lat_en, rear_lon=lon_en, heading_deg=0.0,
        hacc_m=0.4, gps_fused=True, pose_valid=True,
      ))
      assert not cmd_haz.override_active, cmd_haz
      assert cmd_haz.phase != RouteReplayPhase.TRACKING, cmd_haz

  def test_rollback_mid_approach_refreshes_active_turn_and_shadow_to_active_fails_closed(self):
    with tempfile.TemporaryDirectory() as tmp:
      bank_dir = Path(tmp) / "turn_bank"
      store = TurnBankStore(bank_dir=bank_dir)
      t1 = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, ts=100.0)
      t2 = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=9.0, ts=200.0)
      saved1, _ = store.upsert_turn(t1)
      assert saved1 is not None
      orig_peak_k = max(abs(k) for k in saved1.pts_kappa)
      saved2, _ = store.upsert_turn(t2, weight_override=0.65, is_override=True)
      assert saved2 is not None
      upd_peak_k = max(abs(k) for k in saved2.pts_kappa)
      assert upd_peak_k > orig_peak_k + 0.008

      ctrl = RouteReplayController(
        cfg=RouteReplayConfig(),
        routes_dir=Path(tmp) / "routes",
        state_path=Path(tmp) / "state.json",
        bank_dir=bank_dir,
        async_io=False,
      )
      ctrl.mode = "blinker"
      ctrl.source_mode = "bank"
      ctrl.auto_learn = False

      lat_app, lon_app = enu_to_latlon(0.0, -18.0, self.REF_LAT, self.REF_LON)
      obs_app = RouteReplayObservation(
        dt=0.01, mode="blinker", lat_ready=True, v_ego=5.0,
        yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
        left_blinker=False, right_blinker=True,
        left_blindspot=False, right_blindspot=False,
        driver_override=False, model_curvature=0.0, model_valid=True,
        rear_lat=lat_app, rear_lon=lon_app, heading_deg=0.0,
        hacc_m=0.4, gps_fused=True, pose_valid=True,
      )
      ctrl.step(obs_app)
      assert ctrl._active_turn is not None
      assert max(abs(k) for k in ctrl._active_turn.pts_kappa) > orig_peak_k + 0.008

      # Simulate UI process performing rollback_last_update mid-approach
      ui_store = TurnBankStore(bank_dir=bank_dir)
      assert ui_store.rollback_last_update() is not None

      # Next sync + step must refresh self._active_turn to the rolled-back geometry!
      ctrl.sync_state_from_disk(now=100.0)
      ctrl.step(obs_app)
      assert ctrl._active_turn is not None
      assert abs(max(abs(k) for k in ctrl._active_turn.pts_kappa) - orig_peak_k) < 1e-3

      # Now downgrade turn to shadow_only, enter TRACKING in shadow, then flip mode -> blinker: must fail closed!
      for _ in range(3):
        ui_store.record_unresolved_override(saved1.turn_uid)
      ctrl.mode = "shadow"
      ctrl.sync_state_from_disk(now=102.0)
      lat_en, lon_en = enu_to_latlon(0.0, -1.5, self.REF_LAT, self.REF_LON)
      cmd_sh = ctrl.step(RouteReplayObservation(
        dt=0.01, mode="shadow", lat_ready=True, v_ego=5.0,
        yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
        left_blinker=False, right_blinker=True,
        left_blindspot=False, right_blindspot=False,
        driver_override=False, model_curvature=0.0, model_valid=True,
        rear_lat=lat_en, rear_lon=lon_en, heading_deg=0.0,
        hacc_m=0.4, gps_fused=True, pose_valid=True,
      ))
      assert cmd_sh.phase == RouteReplayPhase.TRACKING and not cmd_sh.override_active
      ctrl._apply_state({"mode": "blinker", "source_mode": "bank", "auto_learn": False, "recording": False})
      assert ctrl.phase != RouteReplayPhase.TRACKING

  def test_interruption_post_exit_and_single_tick_mads_override_do_not_corrupt(self):
    arc90 = 0.5 * math.pi * 12.0
    # 1. Single-tick driver_override flicker during a 95% MADS-steered ramp must still be rejected!
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "bank")
      harv = PassiveTurnHarvester(store, async_io=False)
      self._drive_harvester_segments(
        harv,
        [(35.0, 0.0), (arc90, 1.0 / 12.0), (22.0, 0.0)],
        lat_active=True,
      )
      assert store.stats()["turns"] == 0
      # Now inject a single driver_override tick mid-bend (no replay interruption context)
      e, n, hdg, t_now, dt = 0.0, -35.0, 0.0, 100.0, 0.05
      for seg_i, (seg_len, kap) in enumerate([(35.0, 0.0), (arc90, 1.0 / 12.0), (22.0, 0.0)]):
        steps = max(1, int(round(seg_len / (5.0 * dt))))
        for k in range(steps):
          lat, lon = enu_to_latlon(e, n, self.REF_LAT, self.REF_LON)
          flicker = (seg_i == 1 and k == 5)
          harv.step(
            dt=dt, rear_lat=lat, rear_lon=lon, heading_deg=math.degrees(hdg) % 360.0,
            pose_valid=True, hacc_m=0.4, v_ego=5.0, yaw_rate_rad_s=5.0 * kap,
            current_curvature=kap, lat_active=True, replay_actuating=False,
            driver_override=flicker, lane_y0_m=0.0, left_edge_y5=-3.5, right_edge_y5=2.2,
            left_edge_std=0.5, right_edge_std=0.5, vision_fp=_spatial_fp(e, n),
            imu_yaw_rad=hdg, now=t_now,
          )
          mid = hdg + 0.5 * 5.0 * kap * dt
          e += 5.0 * math.sin(mid) * dt
          n += 5.0 * math.cos(mid) * dt
          hdg = (hdg + 5.0 * kap * dt) % (2.0 * math.pi)
          t_now += dt
      assert store.stats()["turns"] == 0, "Single-tick steering flicker bypassed MADS rejection!"

    # 2. Rapid S-curve (< 8 m tail) after interruption must NOT leak InterruptionContext to corner 2
    with tempfile.TemporaryDirectory() as tmp:
      store = TurnBankStore(bank_dir=Path(tmp) / "bank")
      t0 = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, ts=100.0)
      saved0, _ = store.upsert_turn(t0)
      assert saved0 is not None
      harv = PassiveTurnHarvester(store, async_io=False)
      harv.mark_interrupted_turn(saved0.turn_uid, 1, saved0.out_heading_deg, 10.0, 50.0)
      # Drive R turn -> 4 m straight (< 8 m) -> L turn -> 20 m straight
      self._drive_harvester_segments(
        harv,
        [(35.0, 0.0), (arc90, 1.0 / 12.0), (4.0, 0.0), (arc90, -1.0 / 12.0), (20.0, 0.0)],
        lat_active=False,
      )
      after0 = store.get_turn(saved0.turn_uid)
      assert after0 is not None
      assert after0.consecutive_overrides == 1, "Short S-curve interruption was not resolved cleanly!"

  def test_async_io_thread_safety_and_cached_main_thread_reads(self):
    import threading

    with tempfile.TemporaryDirectory() as tmp:
      bank_dir = Path(tmp) / "turn_bank"
      store = TurnBankStore(bank_dir=bank_dir)
      t0 = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=12.0, ts=100.0)
      store.upsert_turn(t0)

      # Verify cached_stats() and query_upcoming_turns_cached() exist and work without touching disk
      st_cached = store.cached_stats()
      assert st_cached["turns"] == 1 and st_cached["cells"] == 1

      ctrl = RouteReplayController(
        cfg=RouteReplayConfig(),
        routes_dir=Path(tmp) / "routes",
        state_path=Path(tmp) / "state.json",
        bank_dir=bank_dir,
        async_io=True,
      )
      ctrl.mode = "blinker"
      ctrl.source_mode = "bank"
      ctrl.auto_learn = True

      errors: list[Exception] = []

      def _writer():
        try:
          for i in range(25):
            ti = _make_bank_turn(self.REF_LAT, self.REF_LON, in_hdg_deg=0.0, side=1, radius_m=11.0 + 0.05 * (i % 4), ts=200.0 + i)
            ctrl.turn_bank.upsert_turn(ti, weight_override=0.65, is_override=(i % 3 == 0))
            if i % 5 == 4:
              ctrl.turn_bank.rollback_last_update()
        except Exception as exc:
          errors.append(exc)

      writer = threading.Thread(target=_writer)
      writer.start()
      lat_app, lon_app = enu_to_latlon(0.0, -18.0, self.REF_LAT, self.REF_LON)
      for step_i in range(200):
        try:
          ctrl.step(RouteReplayObservation(
            dt=0.01, mode="blinker", lat_ready=True, v_ego=5.0,
            yaw_rate_rad_s=0.0, current_curvature=0.0, steering_angle_deg=0.0,
            left_blinker=False, right_blinker=(step_i % 2 == 0),
            left_blindspot=False, right_blindspot=False,
            driver_override=False, model_curvature=0.0, model_valid=True,
            rear_lat=lat_app, rear_lon=lon_app, heading_deg=0.0,
            hacc_m=0.4, gps_fused=True, pose_valid=True,
          ))
        except Exception as exc:
          errors.append(exc)
          break
      writer.join(timeout=5.0)
      assert not errors, f"Thread-safety failure under async_io=True: {errors}"


if __name__ == "__main__":
  unittest.main()
