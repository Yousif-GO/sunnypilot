# Always-On Global Street-Indexed Turn Bank Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evolve `Yousif-GO/sunnypilot` Route Replay into an always-on, map-free, spatial-grid global turn bank with dual-slot (Left + Right) street lookup, multi-pass SE(2) curve averaging, `K=4` multi-experience vision localization, and HG-DAgger mid-turn driver-interruption learning.

**Architecture:** Extract standalone local SE(2) turn submaps (`BankTurn`) from a continuous 100 Hz RAM ring buffer (`PassiveTurnHarvester`), persist them sharded by ~200 m grid cells (`GRID_CELL_DEG = 0.002`) under `/data/media/0/route_replay/turn_bank/` with `fcntl.flock` cross-process safety, and query the 3×3 neighborhood at 5 Hz inside `RouteReplayController` to populate nearest Left/Right turn slots on any previously driven street. Reuse Part 0/0.5 exact SE(2) closure, pure IMU + heading-only GNSS turn tracking, and camera-verified straight exit handoff unchanged.

**Tech Stack:** Python 3.12, NumPy, `fcntl.flock`, atomic JSON persistence, openpilot `cereal` (`custom.ModelDataV2SP.TurnDirection`), `pyray` (`mici` UI / HUD), `pytest`, `ruff`.

**Spec:** `docs/superpowers/specs/2026-12-10-turn-bank-auto-learning-design.md`

## Global Constraints

- Lateral-only MADS (`CC.longActive = False`); `opendbc/safety/` remains 100% unmodified.
- Never inject turn `Desire` into `modeld_v2` during `APPROACH` or `TRACKING` (`desire_dir == TurnDirection.none`).
- `suppress_stage2` remains globally `True` whenever Replay is active (`mode != "off"`) or recording.
- Zero disk I/O or curve merging on the 100 Hz `controlsd` main thread; all persistence runs on a single serialized daemon thread (`async_io=False` in unit tests).
- All bank mutations use `fcntl.flock` + temp-file `os.replace`, with `index.json` `(mtime_ns, size)` cache invalidation across `ui` and `controlsd`.
- `shadow` and `auto_learn`-only modes guarantee `override_active = False` and `hold_blinker_lat = False` on every tick.
- `auto` mode in `"bank"` source requires strictly one ready turn in lookahead AND `clean_passes >= 2`; otherwise requires blinker confirmation.
- Test runner command: `PYTHONPATH="$PWD:$PWD/opendbc_repo:$PWD/msgq_repo:$PWD/rednose_repo:$PWD/panda" "$VENV/bin/pytest" -v ...`

## Review Focus

1. **Heading wraparound across 0°/360°** during circular `SO(2)` mean averaging (`358°` + `2°` must yield `0°`, never `180°`) and candidate matching (`in_heading_deg` / `out_heading_deg`).
2. **Corrupt or half-written JSON / empty `turn_bank/` directory** on startup or reload must fail soft without crashing `controlsd` or `ui`.
3. **Rapid consecutive turns (S-curve / chicane)** where a second corner begins within `< 15 m` of the first exit must flush/close the first corner cleanly (using available `>= 8 m` tail) or reject cleanly without corrupting the second turn's ring buffer.
4. **Switching `source_mode` between `"bank"` and `"route"` mid-drive** (or `rollback_last_update` while `controlsd` has cells cached in LRU) must cleanly reset active turn state and refresh from disk without stale references.
5. **Dual-slot ambiguity when blinker flips from Right to Left mid-approach** must reset `_lat_bias_m`/`_lon_bias_m` and vision buffers immediately rather than carrying Right-slot bias into the Left turn.

---

## File Structure

- **Create:** `openpilot/sunnypilot/selfdrive/controls/lib/turn_bank.py` — `VisionExperience`, `BankTurn`, `BankTurnMeta`, `merge_bank_turns`, `TurnBankStore`, `InterruptionContext`, `HarvesterEvent`, `PassiveTurnHarvester`.
- **Create:** `openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py` — Unit + closed-loop Gate 1/2 tests covering every spec requirement and Review Focus item.
- **Create:** `tools/scripts/import_routes_to_turn_bank.py` — Standalone CLI to migrate saved `routes/*.json` into `turn_bank/`.
- **Modify:** `openpilot/sunnypilot/selfdrive/controls/lib/route_replay_vision.py` — `VisionFingerprintPublisher` enabled when `auto_learn=True` (including fresh device with missing `state.json`).
- **Modify:** `openpilot/sunnypilot/selfdrive/controls/lib/route_replay.py` — Extend state schema (`source_mode`, `auto_learn`), observation (`lat_active`), command (`avail_right_m`, `avail_left_m`, `toast`, `bank_turns_count`, `bank_cells_count`), multi-experience vision matching, and `RouteReplayController` dual-slot bank mode + harvester/interruption wiring.
- **Modify:** `openpilot/sunnypilot/selfdrive/controls/controlsd_ext.py` & `openpilot/selfdrive/controls/controlsd.py` — Pass `lat_active` into `RouteReplayObservation` and publish bank availability/toast to HUD JSON.
- **Modify:** `openpilot/selfdrive/ui/sunnypilot/mici/layouts/replay.py` & `openpilot/selfdrive/ui/sunnypilot/onroad/route_replay_renderer.py` — `mici` controls (`source_toggle`, `auto_learn_toggle`, `rollback last`, `clear bank`, bank stats) and HUD preview/toast pills.
- **Modify:** `openpilot/sunnypilot/selfdrive/controls/lib/tests/test_route_replay.py` — Update `test_vision_fp_compression_and_publisher_gate` to explicitly pass `"auto_learn": False` in its off-gate assertion; all 16 tests stay green.

---

### Task 1: `TurnBankStore`, `BankTurn`, `VisionExperience` & `SE(2)` Curve Averaging

**Files:**
- Create: `openpilot/sunnypilot/selfdrive/controls/lib/turn_bank.py`
- Create: `openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py`

**Interfaces:**
- Consumes: `map_road_graph.{GRID_CELL_DEG, bearing_rad_enu, enu_to_latlon, latlon_to_enu, wrap_deg, wrap_rad}`, `route_replay_vision.{average_vision_fps, match_vision_sequence}`, `route_replay.{RecordedRoute, RecordedTurn, _align_se2_segment_to_enu, _compute_headings_and_kappa, _exit_chord_indices, _resample_enu_with_aux, _smooth_enu_polyline, repair_recorded_route_turns}`
- Produces:
  - `DEFAULT_TURN_BANK_DIR: Path`
  - `cell_coords_for_latlon(lat: float, lon: float) -> tuple[int, int]`
  - `cell_key_for_latlon(lat: float, lon: float) -> str`
  - `hour_bucket_from_ts(ts: float | None = None) -> str` (`"day" | "dusk" | "night"`)
  - `VisionExperience(ts: float, hour_bucket: str, vis_s: tuple[float, ...], vis_fps: tuple[tuple[int, ...], ...])`
  - `BankTurn` (dataclass compatible with `RecordedTurn.closest_index`, `.point_at_s`, `.to_ego_points`, plus `turn_uid`, `cell_key`, `vis_experiences`, `clean_passes`, `manual_passes`, `override_updates`, `consecutive_overrides`, `trust_state`, `created_ts`, `last_updated_ts`, `last_driven_ts`, `prev_backup`)
  - `merge_bank_turns(existing: BankTurn, incoming: BankTurn, *, weight: float, is_override: bool = False, is_shadow_recovery: bool = False, median_hacc_m: float = 1.0) -> BankTurn | None`
  - `TurnBankStore(bank_dir: Path = DEFAULT_TURN_BANK_DIR, routes_dir: Path | None = None)` with `.stats()`, `.query_upcoming_turns(lat, lon, heading_deg, ...)`, `.find_matching_turn(cand)`, `.upsert_turn(cand, *, weight_override=None, is_override=False, median_hacc_m=1.0)`, `.record_unresolved_override(turn_uid)`, `.refine_from_clean_replay(turn_uid, pass_samples)`, `.rollback_last_update()`, `.clear_bank()`, `.import_recorded_route(route)`, `.get_turn(turn_uid)`

- [ ] **Step 1: Write failing tests for Task 1 in `test_turn_bank.py`**
  Tests to include:
  - `test_bank_turn_persistence_sharding_and_corrupt_json_resilience`: roundtrip `upsert_turn`, cell sharding (`cell_<lat>_<lon>.json`), `index.json` generation bump, `fcntl.flock` reload invalidation across two `TurnBankStore` instances, corrupt cell JSON fails soft.
  - `test_se2_merge_curve_averaging_and_heading_wraparound`: merge two passes across `358°`/`2°` heading boundary (`in_heading_deg` averages to `0°`, not `180°`), verify curve shape converges toward weighted average with $C^2$ closure (`d_out <= 1.5°`), verify normal outlier (`> 3.5 m` lateral diff) rejected while explicit `is_override=True` (`w=0.65`) replaces and stores `prev_backup`, and `rollback_last_update()` restores exact previous geometry.
  - `test_multi_experience_vision_bank_k4_retention`: verify day/dusk/night distinct experiences are retained up to `K=4` without overwriting day with night, and oldest is evicted on 5th distinct experience.
  - `test_dual_slot_query_ready_over_shadow_only_and_parallel_rejection`: at a 4-way intersection with both R and L turns, `query_upcoming_turns` returns both slots; parallel street `8 m` away is rejected (`> 6.5 m`); downgraded `shadow_only` turn does not mask a `ready` turn further ahead; 3 consecutive `record_unresolved_override` downgrades to `shadow_only` and clean manual recovery resets `clean_passes=1` with `w=0.65`.
  - `test_import_recorded_route_auto_migration`: auto-imports legacy `routes/*.json` into `TurnBankStore` on first init.

- [ ] **Step 2: Run pytest and verify FAIL (ImportError: `turn_bank` missing)**
  Run: `pytest -v openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py`
  Expected: FAIL (`ModuleNotFoundError: No module named '...turn_bank'`)

- [ ] **Step 3: Implement `turn_bank.py` (Task 1 classes & functions)**
  Implement `VisionExperience`, `BankTurn`, `BankTurnMeta`, `merge_bank_turns`, and `TurnBankStore` per spec Sections 5.3 & 5.4.

- [ ] **Step 4: Run pytest and verify PASS**
  Run: `pytest -v openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py openpilot/sunnypilot/selfdrive/controls/lib/tests/test_route_replay.py`
  Expected: All Task 1 tests + all 16 `test_route_replay.py` tests PASS.

- [ ] **Step 5: Commit**
  `git add docs/superpowers/ openpilot/sunnypilot/selfdrive/controls/lib/turn_bank.py openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py && git commit -m "feat(turn-bank): add spatial-grid TurnBankStore, SE(2) curve averaging, and K=4 vision bank"`

---

### Task 2: `PassiveTurnHarvester` & `VisionFingerprintPublisher` Auto-Learn Gate

**Files:**
- Modify: `openpilot/sunnypilot/selfdrive/controls/lib/turn_bank.py`
- Modify: `openpilot/sunnypilot/selfdrive/controls/lib/route_replay_vision.py:314-331`
- Modify: `openpilot/sunnypilot/selfdrive/controls/lib/tests/test_route_replay.py:568-596`
- Modify: `openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py`

**Interfaces:**
- Consumes: `TurnBankStore`, `route_replay.{_align_se2_segment_to_enu, _compute_headings_and_kappa, _exit_chord_indices, _median_or_none, _resample_enu_with_aux, _smooth_enu_polyline}`
- Produces:
  - `InterruptionContext(turn_uid: str, side: int, out_heading_deg: float, override_s: float, ts: float)`
  - `HarvesterEvent(kind: str, side: int, turn_uid: str, ts: float)` (`kind` in `"saved_new" | "updated_manual" | "updated_override" | "downgraded_shadow" | "recovered_ready"`)
  - `PassiveTurnHarvester(store: TurnBankStore, *, async_io: bool = True)` with `.step(...)`, `.mark_interrupted_turn(turn_uid, side, out_heading_deg, override_s, now)`, `.pop_recent_event()`, `.reset()`

- [ ] **Step 1: Write failing tests in `test_turn_bank.py`**
  Tests to include:
  - `test_harvester_captures_clean_manual_turns_and_rejects_mads_uturn_reverse`: captures clean 90° R/L manual turn after 15 m straight tail; rejects MADS-steered sweeping bend (`lat_active=True` > 50% of arc); rejects U-turn (`> 155°`), shallow bend (`< 35°`), and reverse gear.
  - `test_harvester_shadow_harvests_while_autonomous_replay_skips_curve_merge`: `replay_actuating=True` without override does NOT create/overwrite geometry; `shadow` (`replay_actuating=False`) DOES harvest full SE(2) curve.
  - `test_harvester_interruption_cases_replace_abort_and_different_turn`: Case 1 (same-turn correction) updates with `w=0.65`, stores `prev_backup`, emits `updated_override`; Case 2 (straight abort) does NOT alter turn and increments `consecutive_overrides`; Case 3 (took Left instead of interrupted Right) preserves Right and saves new Left.
  - `test_harvester_rapid_s_curve_flushes_cleanly`: second corner starting 10 m after first exit flushes first turn cleanly with `>= 8 m` tail and still captures second turn.
  - `test_vision_fp_publisher_enabled_when_auto_learn_true_or_missing_state`: fresh device without `state.json` or `state.json` with `mode="off", auto_learn=True` publishes; `auto_learn=False, mode="off", recording=False` stays off.

- [ ] **Step 2: Run pytest and verify FAIL**
  Run: `pytest -v openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py`
  Expected: FAIL (`ImportError: PassiveTurnHarvester` / assertion failure on publisher gate).

- [ ] **Step 3: Implement `PassiveTurnHarvester` in `turn_bank.py`, update `VisionFingerprintPublisher` in `route_replay_vision.py`, and pass `"auto_learn": False` in `test_route_replay.py:582`**

- [ ] **Step 4: Run pytest and verify PASS**
  Run: `pytest -v openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py openpilot/sunnypilot/selfdrive/controls/lib/tests/test_route_replay.py`
  Expected: All tests PASS.

- [ ] **Step 5: Commit**
  `git add openpilot/sunnypilot/selfdrive/controls/lib/turn_bank.py openpilot/sunnypilot/selfdrive/controls/lib/route_replay_vision.py openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py openpilot/sunnypilot/selfdrive/controls/lib/tests/test_route_replay.py && git commit -m "feat(turn-bank): add PassiveTurnHarvester with HG-DAgger interruption learning and auto_learn vision gate"`

---

### Task 3: `RouteReplayController` Dual-Slot Bank Mode & `controlsd` Integration

**Files:**
- Modify: `openpilot/sunnypilot/selfdrive/controls/lib/route_replay.py`
- Modify: `openpilot/sunnypilot/selfdrive/controls/controlsd_ext.py`
- Modify: `openpilot/selfdrive/controls/controlsd.py`
- Modify: `openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py`

**Interfaces:**
- Consumes: `TurnBankStore`, `PassiveTurnHarvester`, `BankTurn`
- Produces:
  - Extended `DEFAULT_STATE` (`"source_mode": "bank"`, `"auto_learn": True`)
  - Extended `RouteReplayObservation` (`lat_active: bool = False`)
  - Extended `RouteReplayCommand` (`avail_right_m: float | None = None`, `avail_left_m: float | None = None`, `toast: str = ""`, `bank_turns_count: int = 0`, `bank_cells_count: int = 0`)
  - `RouteReplayController(cfg=None, routes_dir=..., state_path=..., bank_dir=..., async_io=True)` supporting both `source_mode="bank"` (default) and `source_mode="route"` (auto-set when `set_route(route)` called with non-None `route`).

- [ ] **Step 1: Write failing closed-loop Gate 1/2 tests in `test_turn_bank.py`**
  Tests to include:
  - `test_dual_slot_bank_blinker_selection_and_blinker_flip_bias_reset`: approach 4-way junction with both R & L in bank -> HUD exposes both `avail_right_m` and `avail_left_m` with zero override when no blinker -> flicking right arms R -> flipping to left immediately resets `_lat_bias_m`/`_lon_bias_m` and arms L -> `desire_dir == TurnDirection.none` and `suppress_stage2 == True` throughout.
  - `test_auto_mode_bank_safety_gate_ambiguous_and_single_pass`: `auto` mode refuses unblinkered entry when both L & R exist OR when `clean_passes < 2`, and enters automatically only when strictly 1 ready candidate has `clean_passes >= 2`.
  - `test_gate2_end_to_end_learn_replay_interrupt_converge`: closed-loop Tesla dynamics (`1.14x` gain, `0.30 s` lag, `0.965x` gyro scale, `+1.2 m` GPS drift):
    - Pass 1 (manual, `mode="blinker"`): learns a brand-new 90° right turn automatically into Turn Bank.
    - Pass 2 (`mode="blinker"`, right blinker): automatically populates and executes the learned turn (`max_world_cte < 0.35 m`, `DONE`).
    - Pass 3 (`mode="blinker"`): driver overrides mid-turn and steers a tighter apex (`R=9.5 m` vs `12 m`) -> immediate `YIELDED` (`override_active=False`), harvester records manual completion -> replaces curve (`w=0.65`) and emits `UPDATED R TURN` toast.
    - Pass 4 (`mode="blinker"`): executes updated bank turn and tracks the tighter corrected arc cleanly (`max_world_cte < 0.35 m`).
  - `test_source_mode_switch_and_multi_experience_vision_approach`: switching `"bank"` <-> `"route"` clears active turn cleanly; day/night vision experiences match during `APPROACH`.

- [ ] **Step 2: Run pytest and verify FAIL**
  Run: `pytest -v openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py`
  Expected: FAIL (missing attributes/mode behavior).

- [ ] **Step 3: Wire Turn Bank + `PassiveTurnHarvester` into `route_replay.py`, `controlsd_ext.py`, and `controlsd.py`**
  Also update the stale module docstring at top of `route_replay.py:1-16` to match Part 0.5 + Turn Bank reality.

- [ ] **Step 4: Run full test suite (`test_turn_bank.py` + `test_route_replay.py`) and verify PASS**
  Run: `pytest -v openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py openpilot/sunnypilot/selfdrive/controls/lib/tests/test_route_replay.py`
  Expected: 100% PASS.

- [ ] **Step 5: Commit**
  `git add openpilot/sunnypilot/selfdrive/controls/lib/route_replay.py openpilot/sunnypilot/selfdrive/controls/controlsd_ext.py openpilot/selfdrive/controls/controlsd.py openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py && git commit -m "feat(turn-bank): wire dual-slot Turn Bank lookup, harvester, and interruption learning into RouteReplayController"`

---

### Task 4: `mici` Settings UI & On-Road `RouteReplayRenderer` Bank Preview / Toasts

**Files:**
- Modify: `openpilot/selfdrive/ui/sunnypilot/mici/layouts/replay.py`
- Modify: `openpilot/selfdrive/ui/sunnypilot/onroad/route_replay_renderer.py`
- Modify: `openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py`

**Interfaces:**
- Consumes: `TurnBankStore`, `load_replay_state`, `save_replay_state`, HUD JSON keys (`avail_r_m`, `avail_l_m`, `toast`, `source_mode`, `bank_turns`)
- Produces:
  - `RouteReplayRenderer._pill_style(data)` handling `toast` events (`SAVED NEW R`, `UPDATED R TURN`, etc.), dual-slot bank previews (`BANK R 28m · L 34m`, `BANK R 28m`, `BANK SHADOW R`), and existing route pills unchanged.
  - `ReplayLayoutMici` widgets: `source_toggle` (`turn bank` / `saved route`), `auto_learn_toggle`, `rollback_btn`, `clear_bank_btn`, plus live Turn Bank summary in `ReplayStatusInfo`.

- [ ] **Step 1: Write failing tests in `test_turn_bank.py`**
  - `test_renderer_bank_preview_and_toast_pills`: verify pill labels/colors for dual-slot preview (`BANK R 28m · L 34m`), single-slot (`BANK R 28m`), `BANK SHADOW R`, transient toast (`UPDATED R TURN`), and legacy route pills (mocking `pyray` only if unavailable in headless test env, or testing a pure helper function imported by `RouteReplayRenderer._pill_style`).

- [ ] **Step 2: Run pytest and verify FAIL**

- [ ] **Step 3: Update `route_replay_renderer.py` and `mici/layouts/replay.py`**
  Extract pure `format_replay_pill(data)` in `route_replay_renderer.py` (or `turn_bank.py` / `route_replay_renderer.py`) so pill formatting is tested directly without needing an OpenGL display context.

- [ ] **Step 4: Run pytest + `ruff check` and verify PASS**

- [ ] **Step 5: Commit**
  `git add openpilot/selfdrive/ui/sunnypilot/mici/layouts/replay.py openpilot/selfdrive/ui/sunnypilot/onroad/route_replay_renderer.py openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py && git commit -m "feat(turn-bank): add mici Turn Bank controls and on-road dual-slot HUD preview/toasts"`

---

### Task 5: Offline Route-to-Turn-Bank Importer CLI & Real Muscat Route Verification

**Files:**
- Create: `tools/scripts/import_routes_to_turn_bank.py`
- Modify: `openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py`

- [ ] **Step 1: Write failing test in `test_turn_bank.py`**
  - `test_cli_import_routes_to_turn_bank`: runs `import_routes_dir(routes_dir, bank_dir)` on saved routes and verifies deduplicated turns imported with exact counts and closure.

- [ ] **Step 2: Run pytest and verify FAIL**

- [ ] **Step 3: Implement `tools/scripts/import_routes_to_turn_bank.py`**

- [ ] **Step 4: Run pytest AND dry-run `import_routes_to_turn_bank.py` against the 3 real backed-up Muscat routes (`commute_1`, `test_loop`, `commute_2`) into a scratch directory to verify real-world turn count, closure, deduplication, and storage size!**

- [ ] **Step 5: Commit**
  `git add tools/scripts/import_routes_to_turn_bank.py openpilot/sunnypilot/selfdrive/controls/lib/tests/test_turn_bank.py && git commit -m "feat(turn-bank): add offline routes-to-turn-bank importer CLI"`

---

### Task 6: Whole-Branch Code Review, Lint (`ruff`), & Final Verification

- [ ] **Step 1: Run full `pytest` (`test_route_replay.py` + `test_turn_bank.py`) and `ruff check` across all modified/created files.**
- [ ] **Step 2: Dispatch fresh whole-branch code reviewer subagent checking against spec + Review Focus.**
- [ ] **Step 3: Fix any Critical/Important findings via TDD (RED -> GREEN -> full suite).**
- [ ] **Step 4: Verify `git status` clean, all commits atomic, and report ready for push / deploy to Comma Four.**
