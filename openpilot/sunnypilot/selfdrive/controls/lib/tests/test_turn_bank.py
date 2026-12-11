"""Unit & Gate 1/2 closed-loop tests for Always-On Global Street-Indexed Turn Bank."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from openpilot.sunnypilot.selfdrive.controls.lib.map_road_graph import (
  enu_to_latlon,
  wrap_deg,
)
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import (
  build_recorded_route,
  save_route_atomic,
)
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay_vision import (
  compress_vision_hidden_state,
)
from openpilot.sunnypilot.selfdrive.controls.lib.turn_bank import (
  BankTurn,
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


if __name__ == "__main__":
  unittest.main()
