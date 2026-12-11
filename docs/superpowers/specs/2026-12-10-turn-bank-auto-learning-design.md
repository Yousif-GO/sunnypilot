# Design Spec: Always-On Global Street-Indexed Turn Bank & Interruption Learning

**Date:** 2026-12-10  
**Repository:** `Yousif-GO/sunnypilot` (`replay` branch, base `d28d3936c`)  
**Scope:** Project — evolves Route Replay from single-route manual recording into an always-on, map-free, street-indexed global turn memory with multi-pass SE(2) curve averaging, multi-experience vision localization, and mid-turn human-interruption learning.

---

## 1. Intent & The Why

Today on `replay @ d28d3936c`, Route Replay requires the driver to manually tap **Start Record** / **Stop Record**, manually select one saved route (`selected_route_id`), and only refines turns on that single route when completed cleanly — discarding any pass where the driver intervenes mid-turn.

That friction breaks everyday driving:
- Drivers take varying combinations of streets every day, not just one fixed `home -> work` polyline.
- Re-driving a street from a different origin shouldn't require picking a different route file.
- When the driver grabs the wheel mid-turn to tighten or widen an arc, throwing away that pass wastes the highest-signal correction available.

**Goal:** Turn Route Replay into an **always-on personal Roadbook** modeled on proven off-road and on-road architectures:
- **UTIAS Visual Teach & Repeat (`VT&R3`)**: Anchor-referenced local SE(2) submaps + Multi-Experience Localization (multiple lighting/appearance memories per corner).
- **Mobileye REM & XPeng/Huawei/Li Auto Commute NOA**: Always-on passive harvesting of compact geometric/semantic vectors with zero Start/Stop clicks.
- **Agricultural Autosteer Multi-Pass Averaging**: Arc-length aligned manifold averaging on `SE(2)` with $C^2$ closure.
- **Human-Gated DAgger (`HG-DAgger`) / Motional `SpanVLA` NR-RFT**: Treat mid-turn human steering overrides as high-weight corrective demonstrations (while filtering out non-turn aborts and obstacle swerves).

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Always-on passive capture:** Automatically harvest clean turns (`35° <= |Δψ| <= 155°`) during normal driving with zero UI taps.
2. **Global street-indexed dual-slot lookup:** On any previously driven street, automatically populate the nearest saved **Right** and/or **Left** turn independently in `O(1)` time and execute whichever side the driver signals (blinker mode).
3. **Auto-learn new turns:** Any manually driven turn on a new street (or new direction at an existing intersection) is automatically saved and available on the next pass.
4. **Multi-pass `SE(2)` curve averaging + multi-experience vision bank:** Refine both anchor position and full 0.25 m turn curve geometry across clean passes, and store up to `K=4` lighting/appearance vision fingerprint experiences per turn.
5. **Mid-turn interruption learning:** When the driver overrides mid-turn, immediately release steering, continue passively recording the driver's manual completion, and heavily re-weight/replace (`w = 0.65`) that turn's curve if the driver completed the same intersection maneuver (keeping a 1-step rollback backup).
6. **Full backwards compatibility:** Keep existing named-route mode (`source_mode="route"`), Part 0/0.5 turn closure & tracking math, and all 16 existing tests working unchanged, plus auto-import existing saved routes into the Turn Bank.

### Non-Goals
- No cloud upload, remote sync server, or fleet crowdsourcing (100% onboard execution on Comma Four).
- No longitudinal control (`CC.longActive` stays `False`; driver always owns throttle/brake under MADS).
- No OSM/`mapd` tile requirement (must work identically on unmapped Muscat residential lanes, construction detours, driveways, and off-road tracks).
- No `Desire` injection into `modeld_v2` (remains `TurnDirection.none` during both `APPROACH` and `TRACKING`).
- No modifications to `opendbc/safety/` (Red Panda ISO 11270 safety remains 100% untouched).

### Anti-Goals (Failure Modes to Prevent)
- **Never** steer automatically at an intersection where both Left and Right turns exist (or on a 1-pass turn) without blinker confirmation.
- **Never** corrupt a saved turn when a driver overrides to go straight, dodge a parked car, or take a different branch.
- **Never** block the 100 Hz `controlsd` loop with disk I/O, JSON parsing, or curve averaging (must stay `< 0.5 ms` p99 on Snapdragon 845).
- **Never** average day and night vision fingerprints into a single degraded vector.
- **Never** bloat Comma Four's limited disk (`< 20 MB` budget for 1,000+ stored turns).

---

## 3. Constraints & Safety Invariants

- **Compute & Latency (Snapdragon 845 MAX):**
  - 100 Hz `RouteReplayController.step()` must run in `< 0.5 ms` p99; spatial cell queries run at 5 Hz (every 20 ticks or > 2 m movement); all file writes, turn extraction, SE(2) closure, and curve merging run on a single serialized daemon worker thread (`RouteReplayBankIO`).
- **Storage & Atomicity:**
  - All files under `/data/media/0/route_replay/turn_bank/` written atomically via temp file + `os.replace`.
  - Compact per-turn payload (~8–15 KB JSON); 1,000 turns ≈ 10–15 MB total.
- **Hardware & Control Safety (`av-architecture-review` + `av-safety-gate`):**
  - Lateral-only MADS (`CC.longActive = False`); unmodified Red Panda ISO 11270 limits & driver monitoring.
  - Existing fail-closed `TRACKING` aborts remain unchanged: `driver_override` (`1.8 Nm` / `0.15 s` debounce), same-side blindspot, speed `> 9.0 m/s` (`32.4 km/h`), MADS inactive, `|cte| > 3.5 m`, `45 s` timeout, curb guard (`1.05 m` min margin), and camera-verified straight exit handoff gate.
  - Mandatory 4-Gate validation before public-road actuation (Offline unit/rlog replay → Closed-loop sim → On-car `shadow` telemetry → Empty-lot `blinker` + override drill).

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **1. Spatial-Grid Local Turn Submap Bank (`VT&R3` + `REM`-Lite)** | Always-on RAM ring buffer extracts standalone local SE(2) turn submaps sharded into ~200 m spatial grid cells (`GRID_CELL_DEG = 0.002`) with dual L/R street lookup, SE(2) curve averaging, `K=4` vision experiences, and HG-DAgger override replacement. | Zero OSM dependency (works on unmapped roads & off-road), `O(1)` lookup on SD845, clean per-turn averaging & rollback. Slightly looser disambiguation on stacked parallel service roads within 6 m (mitigated by heading + lateral corridor + vision). | **Selected** |
| **2. Hybrid OSM-Keyed + Spatial Fallback** | Keys turns by `map_road_graph.py`'s OSM `intersection_key` when offline `mapd` tiles exist, falling back to Approach 1 off-map. | Better parallel service-road disambiguation and curved-approach lookahead, but adds runtime coupling to `mapd` tile freshness/offsets and dual code paths. | Rejected (OSM `way_id` can be added as an optional metadata hint later without changing architecture) |
| **3. Multi-Route Library Auto-Matcher** | Auto-saves every entire trip as a `RecordedRoute` JSON and runs `match_pose` across all saved routes simultaneously. | Smallest diff from current file schema, but `O(N_routes)` CPU scaling on SD845, duplicates turns across overlapping trips, and makes per-intersection averaging/override replacement fragile. | Rejected |

---

## 5. System Architecture & Component Design

### 5.1 Data Flow Overview

```text
modeld_v2 (10 Hz when auto_learn or replay active)
  └─> /dev/shm/route_replay_vision_fp.json (32-dim int8 hidden_state)

controlsd_ext.py (100 Hz)
  ├─> PassiveTurnHarvester (RAM ring buffer, always on when auto_learn=True)
  │     └─ on straight exit of any clean corner (manual OR post-override):
  │          └─> background worker -> extract + Part 0.5 SE(2) close -> TurnBankStore.upsert()
  │
  └─> RouteReplayController (source_mode="bank" | "route")
        ├─ queries TurnBankStore (5 Hz, 3x3 cells around ego)
        ├─ populates dual slots: _slot_right & _slot_left
        ├─ blinker selects active slot -> APPROACH (2D bias + multi-exp vision) -> TRACKING (Part 0.5 IMU+hdg lock)
        ├─ on driver_override -> immediate YIELDED + tags PassiveTurnHarvester episode with interrupted_turn_uid
        └─ on clean DONE -> updates clean_passes & refines anchor/curve/vision experience
```

### 5.2 Always-On Passive Turn Harvester (`PassiveTurnHarvester`)

Lives in a new module `openpilot/sunnypilot/selfdrive/controls/lib/turn_bank.py` (keeping `route_replay.py` modular and readable).

- **Activation:** Active whenever `auto_learn=True` (default `True` in `DEFAULT_STATE`), regardless of whether replay `mode` is `"off"`, `"shadow"`, `"blinker"`, or `"auto"`, and paused only while legacy manual `RouteRecorder.active` is running or `auto_learn=False`.
- **`VisionFingerprintPublisher` gating (`route_replay_vision.py`):** Enable publishing when `recording or mode != "off" or auto_learn` (defaulting `auto_learn=True` even if `state.json` does not exist yet on a fresh device) so passive capture always records vision fingerprints along approaches (negligible CPU/RAM: 10 Hz tiny atomic write to `/dev/shm`). *(Engineering call: update `test_vision_fp_compression_and_publisher_gate` in `test_route_replay.py` to explicitly pass `"auto_learn": False` when testing the publisher-off gate.)*
- **Ring Buffer:** Stores decimated pose samples at `>= 0.45 m` spacing (same sample fields as `RouteRecorder`: `lat, lon, heading_deg, v_ego, hacc_m, odom_e, odom_n, odom_hdg_rad, lane_y0_m, left/right_edge_y5, left/right_edge_std, edge_open_l/r, vis_fp`, plus `ts_wall`, `lat_active`, `replay_actuating`, `driver_override`), capped to a sliding `240 m` (~530 samples) window.
- **Continuous 100 Hz SE(2) + IMU Odometry:** Uses the exact same midpoint integration + 20 Hz `imu_yaw_rad` anchor (`8°` glitch reject) + straight-line GPS heading pull (`0.02` gain when `|kappa| <= 0.015`, `v >= 2.0`, `hAcc <= 2.5`) already proven in `RouteRecorder`.
- **Online Corner Detection State Machine:**
  - `IDLE`: waits for sustained cornering (`|current_curvature| >= 0.022` and `v_ego >= 0.5 m/s` and `pose_valid`). Records `turn_start_idx` in ring buffer.
  - `IN_CORNER`: accumulates signed yaw change `yaw_accum_deg`. Tracks `replay_actuating` (`override_active == True`, i.e., non-shadow autonomous replay steering) and whether an `interruption_context` was attached.
  - `EXITING`: entered once `|current_curvature| < 0.012` after `|yaw_accum_deg| >= 35°`; waits until ego drives `>= 15.0 m` past exit (so the `[+5 m, +13 m]` straight-tail exit chord is complete!) OR timeouts cleanly if car stops/parks after `>= 8.0 m` exit tail.
  - **Capture Filters (on completion):**
    - `35° <= |delta_heading_deg| <= 155°` (excludes mild lane curves and U-turns/parking spins).
    - `turn_arc_len >= 5.0 m` and `<= 90.0 m`.
    - Incoming straight approach available `>= 14.0 m` before `s_entry` and outgoing tail `>= 8.0 m` after `s_exit`.
    - Median `hAcc <= 4.5 m` (for brand-new turns) and `<= 3.5 m` (for merging into existing turns).
    - No reverse gear (`v_ego >= -0.2 m/s`) during the `[s_entry - 20 m, s_exit + 10 m]` window.
    - **Human-steered ownership filter *(engineering call)*:** Reject corners where openpilot/MADS/Stage 2 owned steering (`lat_active == True` for `> 50%` of the high-curvature arc `[s_entry, s_exit]` without `driver_override` or blinker pause) so sweeping MADS-steered highway ramps/bends never pollute the Turn Bank.
    - **Autonomous replay vs. `shadow` ownership *(engineering call)*:**
      - Pure autonomous replay passes (`replay_actuating == True` without override) are **never** merged back into the 0.25 m curve shape by `PassiveTurnHarvester` (preventing autonomous IMU-lag drift from compounding into the human reference curve). Instead, `RouteReplayController`'s clean `DONE` hook refines **only** anchor consensus, approach lane/edge baselines, and `VisionExperience` (and increments `clean_passes`, resets `consecutive_overrides = 0`).
      - In `shadow` mode (`is_shadow == True`, `override_active == False`), the **human** is steering — `PassiveTurnHarvester` treats it as a full manual human pass (harvesting and merging full SE(2) curve geometry after the 15 m straight tail), while `DONE` skips duplicate bank refinement to avoid double-counting.
- **Extraction:** Copies the `[s_entry - 28 m, s_exit + 18 m]` slice from the ring buffer and hands it to the background `RouteReplayBankIO` worker thread, which builds a closed `BankTurn` using `_align_se2_segment_to_enu` + `_exit_chord_indices` (reusing Part 0 / Part 0.5 math directly) and calls `TurnBankStore.upsert_turn(...)`.

### 5.3 Spatial-Grid Local Turn Submap Bank (`TurnBankStore`)

- **Directory Layout (`/data/media/0/route_replay/turn_bank/`):**
  - `index.json`: lightweight index of all `BankTurnMeta` summaries plus `generation: int` and `last_updated_turn_uid: str` (used for instant startup stats, UI display, rollback targeting, and cross-process cache invalidation).
  - `cell_<lat_bin>_<lon_bin>.json`: all full `BankTurn` objects whose anchor falls in grid cell `(floor(lat / 0.002), floor(lon / 0.002))` (~222 m × ~204 m).
  - **Cross-process safe persistence *(engineering call)*:** All mutations acquire an OS-level advisory file lock (`fcntl.flock` on `/data/media/0/route_replay/turn_bank/.bank.lock`) + atomic temp-file `os.replace`, so mutations from the `ui` process (`ReplayLayoutMici` offroad or live onroad) and `controlsd` (`RouteReplayBankIO`) never race. `controlsd` checks `index.json`'s `(mtime_ns, size)` on its 0.5 s state poll and invalidates its in-memory cell LRU cache immediately whenever the `ui` process modifies the bank.
- **In-Memory Cache:** LRU cache of up to 25 loaded grid cells (~9 active 3×3 neighborhood cells + recent cells). Zero disk reads during steady-state 100 Hz control once the 3×3 cells around ego are cached (background pre-fetch when ego enters a new cell!).
- **`BankTurn` Schema (extends `RecordedTurn` fields):**
  - Identity: `turn_uid: str` (e.g. `tb_<cell>_<side>_<hdg_bucket>_<seq>`), `cell_key: str`, `version: int = 1`.
  - Geometry: `side`, `desire`, `anchor_lat`, `anchor_lon`, `in_heading_deg`, `out_heading_deg`, `delta_heading_deg`, `s_entry_local`, `s_exit_local`, `pts_e/n/s/theta_rad/kappa/v_ms` (0.25 m closed SE(2) polyline).
  - Vision & Approach:
    - `approach_lane_y0_m`, `approach_edge_side_y5_m`, `approach_edge_s`, `approach_edge_delta`.
    - `vis_experiences: tuple[VisionExperience, ...]` (up to `K = 4` entries, each storing `ts: float`, `hour_bucket: str` (`"day"`/`"dusk"`/`"night"`), `vis_s: tuple[float, ...]`, `vis_fps: tuple[tuple[int, ...], ...]`).
  - Learning & Trust Metadata:
    - `clean_passes: int` (total clean manual + clean replay passes),
    - `manual_passes: int`,
    - `override_updates: int`,
    - `consecutive_overrides: int`,
    - `trust_state: str` (`"ready"` | `"shadow_only"`),
    - `created_ts: float`, `last_updated_ts: float`, `last_driven_ts: float`,
    - `prev_backup: dict | None` (compact previous geometry snapshot for 1-step rollback).
- **Turn Matching / Deduplication (`find_matching_turn`):**
  Search the 3×3 cells around the candidate's anchor. A candidate matches an existing `BankTurn` iff:
  1. `cand.side == existing.side`
  2. `|wrap_deg(cand.in_heading_deg - existing.in_heading_deg)| <= 25.0°`
  3. `|wrap_deg(cand.out_heading_deg - existing.out_heading_deg)| <= 25.0°`
  4. Project `(cand.anchor - existing.anchor)` into `existing.in_heading_deg` frame:
     - `|lat_sep| <= 6.0 m` AND `|lon_sep| <= 12.0 m`
  If multiple match (rare), choose minimum `hypot(lat_sep, 0.5 * lon_sep)`.
- **One-Time Migration of Existing Named Routes:**
  On first initialization of `TurnBankStore` (when `index.json` doesn't exist yet), automatically scan `/data/media/0/route_replay/routes/*.json`, run `repair_recorded_route_turns()` on each, and import all their turns into the bank (marking `clean_passes = max(1, turn.cal_passes)` and `trust_state = "ready"`). Also provide a standalone CLI script `tools/scripts/import_routes_to_turn_bank.py` to batch-import historical `routes/*.json` or extracted trajectories offline.

### 5.4 Multi-Pass `SE(2)` Curve Averaging & Multi-Experience Vision Bank

#### Curve Averaging (`merge_bank_turns(existing, incoming, *, weight)`)
- **Weight selection:**
  - Normal clean manual or clean replay pass: `w = 1.0 / min(existing.clean_passes + 1, 8)`.
  - Mid-turn driver-interruption replacement: `w = 0.65` (heavily favors the driver's corrected arc while smoothing single-pass noise).
- **Outlier Gate (normal merge only; skipped for explicit interruption replacement except heading/hAcc checks):**
  - Reject merge if `max_lateral_diff > 3.5 m` across the turn arc `[s_entry, s_exit]`, or median `hAcc > 3.5 m`.
- **Manifold-Safe Blending:**
  1. Compute weighted consensus anchor `(new_anchor_lat, new_anchor_lon)` in ENU (`(1 - w) * 0 + w * (de_anchor, dn_anchor)`).
  2. Compute circular (`SO(2)`) weighted mean for `in_heading_deg` and `out_heading_deg`.
  3. Express both `existing` and `incoming` polylines in the new consensus anchor ENU frame.
  4. Parameterize both curves into 3 aligned normalized segments (`u ∈ [0, 1]`):
     - Incoming approach: `[s_entry - 24 m, s_entry]` (sampled every 0.5 m → 49 samples),
     - Turn arc: `[s_entry, s_exit]` (sampled at `N = max(24, round(avg_arc_len / 0.25))` points),
     - Outgoing tail: `[s_exit, s_exit + 16 m]` (sampled every 0.5 m → 33 samples).
  5. Blend `(e, n, v_ms)` pointwise with weight `w`, run Part 0.5 `_align_se2_segment_to_enu` closure onto `(0, 0, new_in_hdg)` and `(consensus_exit_xy, new_out_hdg)`, resample to uniform 0.25 m, apply 2-pass smoothing, and recompute `pts_theta_rad` and `pts_kappa`.
  6. Update `approach_lane_y0_m`, `approach_edge_side_y5_m`, and `approach_edge_delta` with weight `w`.

#### Multi-Experience Vision Bank (`VT&R3`, `K = 4`)
- On save/merge: compute wall-clock local hour bucket (`day`: 07–16, `dusk`: 17–19 or 05–06, `night`: 20–04).
  - If an existing experience has the same `hour_bucket` **and** sequence similarity `>= 0.78`, blend fingerprints into that experience with weight `w`.
  - Otherwise, append as a new `VisionExperience`; if `len > 4`, evict the oldest experience (preferring keeping distinct `hour_bucket`s).
- On `APPROACH`: run `match_vision_sequence()` across all stored experiences (max 4 × ~22 vectors → `< 0.15 ms`) and pick the experience with the highest valid similarity above `vision_min_sim` and `vision_bank_contrast`.

### 5.5 Dual-Slot Street Lookup & Execution (`RouteReplayController`)

- **State Schema Extension (`state.json`) & Toggle Matrix *(engineering call)*:**
  - Existing keys preserved (`mode`, `recording`, `recording_name`, `selected_route_id`, `save_seq`, `auto_calibrate`).
  - New keys with backwards-compatible defaults:
    - `"source_mode": "bank"` (`"bank"` = Global Turn Bank [default], `"route"` = legacy single named route). Calling `ctrl.set_route(route)` with a non-None route automatically sets `self.source_mode = "route"` so all existing `test_route_replay.py` closed-loop tests and legacy manual `RouteRecorder` saves keep working seamlessly.
    - `"auto_learn": True` — master switch for passive Turn Bank learning (controls saving brand-new turns, manual repeat-pass SE(2) merging, and mid-turn interruption updates into the Turn Bank). When `auto_learn=False`, the Turn Bank is read-only.
    - `"auto_calibrate": True` — controls online multi-pass anchor/baseline refinement on clean completed replay passes (`DONE`) in both `"route"` and `"bank"` modes (while leaving brand-new turn capture governed by `auto_learn`).
- **Dual-Slot Lookup (in `source_mode == "bank"`):**
  - Every `0.20 s` (or when ego moves `>= 2.0 m` while not in `TRACKING`), query `TurnBankStore.query_upcoming_turns(rear_lat, rear_lon, heading_deg)`:
    - Candidate must satisfy: `|wrap_deg(heading_deg - turn.in_heading_deg)| <= 30.0°`.
    - Transform ego `(rear_lat, rear_lon)` into `turn` anchor ENU frame and project onto incoming street vector `in_rad`:
      - `fwd_rel = ego_e * sin(in_rad) + ego_n * cos(in_rad)` → `dist_to_entry = -fwd_rel` must be in `[-4.5 m, +45.0 m]`.
      - `lat_rel = ego_e * cos(in_rad) - ego_n * sin(in_rad)` → `|lat_rel| <= 6.5 m`.
    - Exclude turns in `_completed_uids` (cooldown until ego is `> 25 m` away or `15 s` elapsed) or `_yielded_uids` (until `> 25 m` away).
    - Pick nearest valid RIGHT turn (`_slot_right`) and nearest valid LEFT turn (`_slot_left`), strictly preferring `trust_state == "ready"` over `"shadow_only"` so a downgraded turn never masks a healthy `"ready"` turn further ahead; `"shadow_only"` turns surface only for non-actuating HUD preview (`BANK SHADOW R/L`, `override_active=False`, `hold_blinker_lat=False`).
- **Active Turn Selection & Blinker / Mode Rules:**
  - **`blinker` mode (primary daily mode):**
    - Right blinker ON (left OFF) and `_slot_right` is ready (`trust_state == "ready"`) → select `_active_turn = _slot_right` → run 2D bias calibration (`APPROACH`) → enter `TRACKING` at `dist_to_entry <= 5.0 m` (Part 0.5).
    - Left blinker ON (right OFF) and `_slot_left` is ready → select `_active_turn = _slot_left` → `APPROACH` → `TRACKING`.
    - No blinker → stay in `APPROACH` preview (zero steering override, zero `hold_blinker_lat`, HUD shows available `R` / `L` distances; continuously runs passive 2D lateral bias estimation on the nearest slot so bias is already warm the instant the driver flicks the blinker!).
  - **`shadow` mode:**
    - Zero actuation (`override_active = False`, `hold_blinker_lat = False`, `suppress_stage2 = True`).
    - Previews the signaled slot if blinker is on, else the nearest of `_slot_right`/`_slot_left`, and still logs CTE/bias and feeds `auto_calibrate`.
  - **`auto` mode (strict safety gate in bank mode):**
    - Only auto-triggers without a blinker if **exactly one** ready turn exists in lookahead (`(_slot_right is None) != (_slot_left is None)`) AND `turn.clean_passes >= 2`. If both L and R exist or `clean_passes < 2`, falls back to requiring blinker confirmation!
- **Stage 2 Arbitration (`suppress_stage2`):** Whenever Turn Bank replay is active (`mode != "off"`) or recording, `suppress_stage2` remains **globally `True`** across the entire drive (matching existing `"route"` mode behavior). Unlearned intersections stay 100% manual human turns so `PassiveTurnHarvester` captures clean human trajectories without Stage 2 vision-turn contamination.
- **Tracking & Exit:** Reuses the exact proven Part 0.5 `TRACKING` controller (`gnss_corr_gain = 0.0`, `gnss_hdg_corr_gain = 1.0`, `entry_lead_m = 5.0`, `exit_min_dist_m = 6.5`, 20 Hz EKF yaw anchor, curb guard, camera-verified straight exit handoff gate).

### 5.6 Mid-Turn Interruption Learning (`HG-DAgger` Override Update)

When `TRACKING` yields due to `driver_override`:
1. Controller immediately transitions to `YIELDED` (`override_active = False`, `hold_blinker_lat = False`), identical to today.
2. Controller calls `harvester.mark_interrupted_turn(turn_uid=turn.turn_uid, side=turn.side, out_heading_deg=turn.out_heading_deg, override_s=s_ego)`.
3. `PassiveTurnHarvester` continues recording the driver's manual trajectory through the remainder of the turn and `>= 12 m` of straight exit.
4. When the harvester finishes the corner:
   - **Same-turn correction (`side` matches, `|out_hdg - turn.out_heading_deg| <= 25°`, `35° <= |Δψ| <= 155°`, `median hAcc <= 3.5 m`, no wild steering reversals):**
     - Save current geometry into `prev_backup`.
     - Merge/replace with `w = 0.65`, increment `override_updates`, reset `consecutive_overrides = 0`, keep `trust_state = "ready"`.
     - Emit a 3-second HUD feedback event (`"UPDATED R TURN"` / `"UPDATED L TURN"`).
   - **Abort / straight-through / obstacle dodge (`|Δψ| < 25°` or `|out_hdg - turn.out_heading_deg| > 25°`):**
     - Do **not** alter the existing turn's geometry.
     - Increment `consecutive_overrides` on the interrupted turn; if `consecutive_overrides >= 3`, downgrade its `trust_state = "shadow_only"` until a clean manual pass restores it to `"ready"`.
     - **Recovery from `shadow_only` *(engineering call)*:** When a clean manual pass traverses a `shadow_only` turn, merge with heavy replacement weight **`w = 0.65`**, reset `clean_passes = 1` and `consecutive_overrides = 0`, and restore `trust_state = "ready"` (so stale geometry after road changes is genuinely replaced instead of barely shifted by `w = 1/8`).
     - If the driver actually completed a valid *different* turn (e.g., took Left instead of Right), the harvester saves that as its own turn normally.
5. **Clean Replay Pass (`DONE`):** Completing an autonomous bank turn cleanly (`DONE`, `not is_shadow`, `|cte| <= 2.2 m`, `hAcc <= 2.5 m`) resets `consecutive_overrides = 0`, increments `clean_passes`, and (if `auto_calibrate=True`) refines **anchor + approach lane/edge baselines + `VisionExperience` only** (leaving the 0.25 m curve shape anchored to human passes).

### 5.7 `mici` UI & On-Road HUD

- **`ReplayLayoutMici` (`openpilot/selfdrive/ui/sunnypilot/mici/layouts/replay.py`):**
  - `ReplayStatusInfo`: Displays `turn bank (42 turns · 11 cells)` in `"bank"` mode or active named route in `"route"` mode, plus live status (`auto-learn on · mode: blinker`).
  - `source_toggle` (`BigMultiToggle`): `"turn bank"` vs `"saved route"`.
  - `auto_learn_toggle` (`BigToggle`, default `True`): toggles always-on passive turn harvesting.
  - Existing `mode_toggle` (`off`, `shadow`, `blinker`, `auto`), `auto_cal_toggle`, plus legacy `start/stop record`, `select route`, `route label`, and `delete` controls kept intact.
  - **Bank management scope *(engineering call)*:** Keep the small `mici` screen clean with two direct actions that work both **offroad** and **live onroad** (via `fcntl.flock` + `index.json` cache invalidation):
    1. `rollback last` — restores `prev_backup` on `index.json`'s `last_updated_turn_uid` (slide-to-confirm, disabled if no backup exists).
    2. `clear bank` — wipes `turn_bank/` (red slide-to-confirm).
- **`RouteReplayRenderer` (`openpilot/selfdrive/ui/sunnypilot/onroad/route_replay_renderer.py`):**
  - Extends HUD JSON payload with optional `avail_r_m`, `avail_l_m`, and `toast` (short 3 s event banner).
  - Preview pill when approaching saved bank turns with blinker off: e.g. `BANK R 28m`, `BANK L 35m`, or `BANK R 28m · L 35m` (muted cyan/green, non-intrusive).
  - Transient event pill (3 s): `SAVED NEW R` / `UPDATED R TURN` / `BANK SHADOW R` so the driver gets immediate confirmation that learning worked without taking eyes off the road.

---

## 6. Verification & 4-Gate Safety Plan

1. **Gate 1 (Offline Unit & Rlog Replay):**
   - Preserve all 16 existing tests in `test_route_replay.py` (zero regressions).
   - Add new `test_turn_bank.py` covering:
     - Passive ring-buffer harvesting (clean R/L capture, U-turn & shallow-curve rejection, reverse rejection, straight-tail requirement).
     - Spatial-grid cell sharding, 3×3 neighborhood lookup, dual-slot L+R population at 4-way intersections, parallel-street (`> 6.5 m`) rejection, and existing named-route migration.
     - True SE(2) Fréchet multi-pass curve averaging (verifying shape convergence + $C^2$ closure + heading circular mean across 0°/360° wrap).
     - Multi-experience (`K=4`) vision fingerprint bank matching across simulated day/night appearance shift.
     - All 3 mid-turn interruption scenarios: (a) same-turn human correction replaces curve with `w = 0.65` and stores `prev_backup`, (b) straight-abort / obstacle swerve does NOT corrupt the turn, (c) 3 consecutive unresolved overrides downgrade to `shadow_only` and a clean manual pass restores `"ready"`.
     - Safety gates: `auto` mode refuses unblinkered actuation when both L & R exist or `clean_passes < 2`; `shadow` and `auto_learn`-only modes guarantee `override_active = False` on every tick.
   - Run offline replay against the pulled Dec 10 Muscat `rlog.zst` segments (`000002ea`, `000002e9`, `000002e7`) to verify realistic turn harvesting and CPU timing (`< 0.5 ms`/step).
2. **Gate 2 (Closed-Loop Simulation):**
   - Multi-pass closed-loop Tesla dynamics (`1.14×` gain, `0.30 s` lag, `0.965×` gyro scale, `+1.2 m` GPS drift): Pass 1 learns a new turn manually → Pass 2 executes via `blinker` mode → Pass 3 simulates mid-turn driver tightening the apex → Pass 4 confirms the updated bank curve tracks the driver's corrected line (`max_world_cte < 0.30 m`).
3. **Gate 3 (On-Car Shadow Telemetry):**
   - Deploy with `source_mode="bank"`, `auto_learn=True`, `mode="shadow"`; verify zero steering actuation, real-time turn harvesting into `/data/media/0/route_replay/turn_bank/`, HUD `BANK R/L` preview accuracy, and `< 0.5 ms` `controlsd` step latency.
4. **Gate 4 (Empty-Lot / Neighborhood Blinker & Override Drill):**
   - Test 1-pass learn → blinker replay → mid-turn `1.8 Nm` manual override → next-pass verification that the corrected arc is followed cleanly with unmodified Red Panda ISO 11270 safety.

---

## 7. What's Left to the Builder

- Exact helper decomposition inside `turn_bank.py` vs. shared SE(2) helpers imported from `route_replay.py` (avoid circular imports by placing shared pure geometry helpers cleanly or keeping `turn_bank.py` importing from `map_road_graph` / `route_replay_vision` / a small shared geometry helper).
- Exact JSON key naming for `cell_<lat>_<lon>.json` and `index.json`, plus unit test fixtures.
- Exact `mici` widget ordering and toast fade timing in `RouteReplayRenderer`.
