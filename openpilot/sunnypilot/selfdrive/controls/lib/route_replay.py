"""GPS + SE(2) + Vision Always-On Turn Bank & Commute Route Record/Replay.

Supports two operating sources under lateral-only MADS control (`CC.longActive = False`):
  - Global Street-Indexed Turn Bank (`source_mode="bank"`, default): always-on passive
    ring-buffer harvesting (`auto_learn=True`), ~200 m spatial-grid local SE(2) turn
    submaps, dual-slot nearest Left & Right turn lookup, SE(2) multi-pass curve averaging,
    K=4 multi-experience vision localization, and HG-DAgger mid-turn driver-interruption
    learning (re-weighting/replacing with the driver's corrected arc while rejecting aborts).
  - Named Commute Routes (`source_mode="route"`): manual start/stop route recording with
    Part 0/0.5 exact SE(2) closure and automatic saved-route repair.

Execution & Safety:
  - Never injects turn `Desire` into `modeld_v2` during `APPROACH` or `TRACKING`.
  - Pure IMU + wheel-odometry SE(2) turn lock with heading-only GNSS fusion (`gnss_corr_gain=0.0`,
    `gnss_hdg_corr_gain=1.0`), 5 m pre-entry lead-in, curb guard, and camera-verified straight
    exit handoff gate.
  - Fail-closed monitors: `shadow` / `auto_learn`-only never actuate (`override_active = False`),
    blindspot aborts, runaway speed / off-path / driver override (`>= 1.8 Nm` or `0.15 s` hold)
    yield immediately without fighting the wheel.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

from openpilot.cereal import custom
from openpilot.sunnypilot.selfdrive.controls.lib.map_road_graph import (
  _seg_project,
  bearing_deg_enu,
  bearing_rad_enu,
  enu_to_latlon,
  latlon_to_enu,
  wrap_deg,
  wrap_rad,
)
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay_vision import (
  average_vision_fps,
  match_edge_opening_profile,
  match_vision_keyframes,
  match_vision_sequence,
)
from openpilot.sunnypilot.selfdrive.controls.lib.turn_bank import (
  BankTurn,
  DEFAULT_TURN_BANK_DIR,
  PassiveTurnHarvester,
  TurnBankStore,
)

TurnDirection = custom.ModelDataV2SP.TurnDirection

DEFAULT_REPLAY_DIR = Path("/data/media/0/route_replay")
DEFAULT_ROUTES_DIR = DEFAULT_REPLAY_DIR / "routes"
DEFAULT_STATE_PATH = DEFAULT_REPLAY_DIR / "state.json"

ROUTE_REPLAY_HUD_PATH = Path("/dev/shm/route_replay_hud.json")
ROUTE_REPLAY_DESIRE_PATH = Path("/dev/shm/route_replay_desire.json")

REPLAY_MODES = ("off", "shadow", "blinker", "auto")
REPLAY_SOURCE_MODES = ("bank", "route")
REPLAY_NAME_PRESETS = ("home -> work", "work -> home", "commute 1", "commute 2", "test loop")

DEFAULT_STATE: dict[str, Any] = {
  "mode": "off",
  "source_mode": "bank",
  "auto_learn": True,
  "recording": False,
  "recording_name": "home -> work",
  "selected_route_id": "",
  "save_seq": 0,
  "auto_calibrate": True,
}


class RouteReplayPhase(Enum):
  OFF = 0
  RECORDING = 1
  OFF_ROUTE = 2
  FOLLOWING_ROUTE = 3
  APPROACH = 4
  TRACKING = 5
  DONE = 6
  YIELDED = 7


class RouteReplaySide(Enum):
  NONE = 0
  RIGHT = 1
  LEFT = -1


def _clamp(v: float, lo: float, hi: float) -> float:
  return max(lo, min(hi, v))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
  os.replace(tmp, path)


def write_replay_hud_snapshot(payload: dict[str, Any], path: Path = ROUTE_REPLAY_HUD_PATH) -> None:
  try:
    _atomic_write_json(path, payload)
  except Exception:
    pass


def write_replay_desire_snapshot(direction: TurnDirection, active: bool, now: float | None = None,
                                 path: Path = ROUTE_REPLAY_DESIRE_PATH,
                                 suppress_stage2: bool = False) -> None:
  dir_name = "turnRight" if direction == TurnDirection.turnRight else ("turnLeft" if direction == TurnDirection.turnLeft else "none")
  payload = {
    "t": round(time.monotonic() if now is None else float(now), 3),
    "active": bool(active and dir_name != "none"),
    "direction": dir_name,
    "suppress_stage2": bool(suppress_stage2),
  }
  try:
    _atomic_write_json(path, payload)
  except Exception:
    pass


def read_replay_desire_state(path: Path = ROUTE_REPLAY_DESIRE_PATH,
                             max_age_s: float = 0.75,
                             now: float | None = None) -> tuple[TurnDirection, bool]:
  try:
    if not path.exists():
      return TurnDirection.none, False
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
      return TurnDirection.none, False
    t_pub = float(data.get("t", -math.inf))
    cur_t = time.monotonic() if now is None else float(now)
    if not math.isfinite(t_pub) or (cur_t - t_pub) > max_age_s or (t_pub - cur_t) > 5.0:
      return TurnDirection.none, False
    suppress = bool(data.get("suppress_stage2", False))
    if not data.get("active"):
      return TurnDirection.none, suppress
    d = str(data.get("direction", "none"))
    if d == "turnRight":
      return TurnDirection.turnRight, suppress
    if d == "turnLeft":
      return TurnDirection.turnLeft, suppress
    return TurnDirection.none, suppress
  except Exception:
    pass
  return TurnDirection.none, False


def read_replay_desire_direction(path: Path = ROUTE_REPLAY_DESIRE_PATH,
                                 max_age_s: float = 0.75,
                                 now: float | None = None) -> TurnDirection:
  return read_replay_desire_state(path=path, max_age_s=max_age_s, now=now)[0]


def load_replay_state(state_path: Path = DEFAULT_STATE_PATH) -> dict[str, Any]:
  out = dict(DEFAULT_STATE)
  try:
    if state_path.exists():
      raw = json.loads(state_path.read_text(encoding="utf-8"))
      if isinstance(raw, dict):
        mode = str(raw.get("mode", "off")).strip().lower()
        out["mode"] = mode if mode in REPLAY_MODES else "off"
        src = str(raw.get("source_mode", "bank")).strip().lower()
        out["source_mode"] = src if src in REPLAY_SOURCE_MODES else "bank"
        out["auto_learn"] = bool(raw.get("auto_learn", True))
        out["recording"] = bool(raw.get("recording", False))
        name = str(raw.get("recording_name", "home -> work")).strip()
        out["recording_name"] = name or "home -> work"
        out["selected_route_id"] = str(raw.get("selected_route_id", "")).strip()
        out["save_seq"] = int(raw.get("save_seq", 0))
        out["auto_calibrate"] = bool(raw.get("auto_calibrate", True))
  except Exception:
    pass
  return out


def save_replay_state(state: dict[str, Any], state_path: Path = DEFAULT_STATE_PATH) -> dict[str, Any]:
  clean = dict(DEFAULT_STATE)
  mode = str(state.get("mode", "off")).strip().lower()
  clean["mode"] = mode if mode in REPLAY_MODES else "off"
  src = str(state.get("source_mode", "bank")).strip().lower()
  clean["source_mode"] = src if src in REPLAY_SOURCE_MODES else "bank"
  clean["auto_learn"] = bool(state.get("auto_learn", True))
  clean["recording"] = bool(state.get("recording", False))
  clean["recording_name"] = str(state.get("recording_name", "home -> work")).strip() or "home -> work"
  clean["selected_route_id"] = str(state.get("selected_route_id", "")).strip()
  clean["save_seq"] = int(state.get("save_seq", 0))
  clean["auto_calibrate"] = bool(state.get("auto_calibrate", True))
  _atomic_write_json(state_path, clean)
  return clean


def _sanitize_route_id(name: str, created_at: float) -> str:
  ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(created_at))
  slug = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
  while "__" in slug:
    slug = slug.replace("__", "_")
  slug = slug[:28] or "route"
  return f"{ts}_{slug}"


def list_saved_routes(routes_dir: Path = DEFAULT_ROUTES_DIR) -> list[dict[str, Any]]:
  if not routes_dir.exists():
    return []
  metas: list[dict[str, Any]] = []
  for p in sorted(routes_dir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
    try:
      raw = json.loads(p.read_text(encoding="utf-8"))
      if not isinstance(raw, dict):
        continue
      metas.append({
        "route_id": str(raw.get("route_id", p.stem)),
        "name": str(raw.get("name", p.stem)),
        "created_at": float(raw.get("created_at", p.stat().st_mtime)),
        "total_distance_m": float(raw.get("total_distance_m", 0.0)),
        "n_turns": len(raw.get("turns", [])),
        "cal_passes": max(1, int(raw.get("cal_passes", 1))),
        "path": str(p),
      })
    except Exception:
      continue
  metas.sort(key=lambda m: m["created_at"], reverse=True)
  return metas


def save_route_atomic(route: RecordedRoute, routes_dir: Path = DEFAULT_ROUTES_DIR) -> Path:
  out_path = routes_dir / f"{route.route_id}.json"
  _atomic_write_json(out_path, route.to_dict())
  return out_path


def load_saved_route(route_id: str, routes_dir: Path = DEFAULT_ROUTES_DIR) -> RecordedRoute | None:
  if not route_id:
    return None
  cand = routes_dir / f"{route_id}.json"
  if not cand.exists():
    return None
  try:
    route = RecordedRoute.from_dict(json.loads(cand.read_text(encoding="utf-8")))
    route, _ = repair_recorded_route_turns(route)
    return route
  except Exception:
    return None


def delete_saved_route(route_id: str, routes_dir: Path = DEFAULT_ROUTES_DIR) -> bool:
  if not route_id:
    return False
  p = routes_dir / f"{route_id}.json"
  if p.exists():
    p.unlink()
    return True
  return False


def _smooth_enu_polyline(pts: list[tuple[float, float]], passes: int = 3) -> list[tuple[float, float]]:
  if len(pts) < 5:
    return list(pts)
  cur = list(pts)
  for _ in range(passes):
    nxt = [cur[0]]
    for i in range(1, len(cur) - 1):
      nxt.append((
        0.25 * cur[i - 1][0] + 0.50 * cur[i][0] + 0.25 * cur[i + 1][0],
        0.25 * cur[i - 1][1] + 0.50 * cur[i][1] + 0.25 * cur[i + 1][1],
      ))
    nxt.append(cur[-1])
    cur = nxt
  return cur


def _resample_enu_with_aux(pts_xy: list[tuple[float, float]], aux_vals: list[float],
                           step_m: float) -> tuple[list[tuple[float, float]], list[float], list[float]]:
  """Deduplicate close points and resample polyline + scalar `aux_vals` (e.g. speed) at uniform `step_m`."""
  clean_xy: list[tuple[float, float]] = [pts_xy[0]]
  clean_aux: list[float] = [aux_vals[0]]
  for xy, a in zip(pts_xy[1:], aux_vals[1:], strict=True):
    if math.hypot(xy[0] - clean_xy[-1][0], xy[1] - clean_xy[-1][1]) >= 0.05:
      clean_xy.append(xy)
      clean_aux.append(a)
  if len(clean_xy) < 2:
    return list(clean_xy), list(clean_aux), [0.0]

  s_raw = [0.0]
  for i in range(1, len(clean_xy)):
    s_raw.append(s_raw[-1] + math.hypot(clean_xy[i][0] - clean_xy[i - 1][0], clean_xy[i][1] - clean_xy[i - 1][1]))
  total = s_raw[-1]
  if total < max(step_m, 0.2):
    return list(clean_xy), list(clean_aux), s_raw

  n_out = max(4, int(round(total / step_m)) + 1)
  out_xy: list[tuple[float, float]] = []
  out_aux: list[float] = []
  out_s: list[float] = []
  j = 0
  for k in range(n_out):
    ts = min(total, k * (total / (n_out - 1)))
    while j + 1 < len(s_raw) - 1 and s_raw[j + 1] < ts:
      j += 1
    ds = s_raw[j + 1] - s_raw[j]
    f = 0.0 if ds < 1e-6 else _clamp((ts - s_raw[j]) / ds, 0.0, 1.0)
    out_xy.append((
      clean_xy[j][0] + f * (clean_xy[j + 1][0] - clean_xy[j][0]),
      clean_xy[j][1] + f * (clean_xy[j + 1][1] - clean_xy[j][1]),
    ))
    out_aux.append(clean_aux[j] + f * (clean_aux[j + 1] - clean_aux[j]))
    out_s.append(ts)
  return out_xy, out_aux, out_s


def _compute_headings_and_kappa(pts_xy: list[tuple[float, float]], pts_s: list[float],
                                span: int = 2) -> tuple[list[float], list[float]]:
  n = len(pts_xy)
  thetas: list[float] = []
  for i in range(n):
    i0 = max(0, i - 1)
    i1 = min(n - 1, i + 1)
    thetas.append(bearing_rad_enu(pts_xy[i1][0] - pts_xy[i0][0], pts_xy[i1][1] - pts_xy[i0][1]))

  k_raw: list[float] = []
  for i in range(n):
    i0 = max(0, i - span)
    i1 = min(n - 1, i + span)
    ds = pts_s[i1] - pts_s[i0]
    k_raw.append(0.0 if ds < 1e-3 else wrap_rad(thetas[i1] - thetas[i0]) / ds)

  kappas = list(k_raw)
  for _ in range(2):
    nxt = [kappas[0]]
    for i in range(1, n - 1):
      nxt.append(0.25 * kappas[i - 1] + 0.50 * kappas[i] + 0.25 * kappas[i + 1])
    nxt.append(kappas[-1])
    kappas = nxt
  return thetas, kappas


@dataclass(frozen=True)
class RecordedTurn:
  turn_id: int
  side: int                                   # +1 RIGHT, -1 LEFT
  desire: str                                 # "turnRight" | "turnLeft"
  s_route_start: float
  s_route_entry: float
  s_route_exit: float
  s_route_end: float
  anchor_lat: float
  anchor_lon: float
  in_heading_deg: float
  out_heading_deg: float
  delta_heading_deg: float
  s_entry_local: float
  s_exit_local: float
  pts_e: tuple[float, ...]
  pts_n: tuple[float, ...]
  pts_s: tuple[float, ...]
  pts_theta_rad: tuple[float, ...]
  pts_kappa: tuple[float, ...]
  pts_v_ms: tuple[float, ...]
  approach_lane_y0_m: float | None = None
  approach_edge_side_y5_m: float | None = None
  approach_vis_s: tuple[float, ...] = ()
  approach_vis_fps: tuple[tuple[int, ...], ...] = ()
  approach_edge_s: tuple[float, ...] = ()
  approach_edge_delta: tuple[float, ...] = ()
  cal_passes: int = 1

  def to_dict(self) -> dict[str, Any]:
    return {
      "turn_id": int(self.turn_id),
      "side": int(self.side),
      "desire": str(self.desire),
      "s_route_start": round(self.s_route_start, 2),
      "s_route_entry": round(self.s_route_entry, 2),
      "s_route_exit": round(self.s_route_exit, 2),
      "s_route_end": round(self.s_route_end, 2),
      "anchor_lat": round(self.anchor_lat, 7),
      "anchor_lon": round(self.anchor_lon, 7),
      "in_heading_deg": round(self.in_heading_deg, 2),
      "out_heading_deg": round(self.out_heading_deg, 2),
      "delta_heading_deg": round(self.delta_heading_deg, 2),
      "s_entry_local": round(self.s_entry_local, 2),
      "s_exit_local": round(self.s_exit_local, 2),
      "pts_e": [round(x, 3) for x in self.pts_e],
      "pts_n": [round(x, 3) for x in self.pts_n],
      "pts_s": [round(x, 3) for x in self.pts_s],
      "pts_theta_rad": [round(x, 4) for x in self.pts_theta_rad],
      "pts_kappa": [round(x, 4) for x in self.pts_kappa],
      "pts_v_ms": [round(x, 2) for x in self.pts_v_ms],
      "approach_lane_y0_m": round(self.approach_lane_y0_m, 3) if self.approach_lane_y0_m is not None else None,
      "approach_edge_side_y5_m": round(self.approach_edge_side_y5_m, 3) if self.approach_edge_side_y5_m is not None else None,
      "approach_vis_s": [round(x, 2) for x in self.approach_vis_s],
      "approach_vis_fps": [list(fp) for fp in self.approach_vis_fps],
      "approach_edge_s": [round(x, 2) for x in self.approach_edge_s],
      "approach_edge_delta": [round(x, 3) for x in self.approach_edge_delta],
      "cal_passes": int(self.cal_passes),
    }

  @classmethod
  def from_dict(cls, d: dict[str, Any]) -> RecordedTurn | None:
    try:
      n = len(d["pts_e"])
      if n < 8:
        return None
      raw_vs = d.get("approach_vis_s", ()) or ()
      raw_vf = d.get("approach_vis_fps", ()) or ()
      nv = min(len(raw_vs), len(raw_vf))
      raw_es = d.get("approach_edge_s", ()) or ()
      raw_ed = d.get("approach_edge_delta", ()) or ()
      ne = min(len(raw_es), len(raw_ed))
      return cls(
        turn_id=int(d["turn_id"]),
        side=int(d["side"]),
        desire=str(d["desire"]),
        s_route_start=float(d["s_route_start"]),
        s_route_entry=float(d["s_route_entry"]),
        s_route_exit=float(d["s_route_exit"]),
        s_route_end=float(d["s_route_end"]),
        anchor_lat=float(d["anchor_lat"]),
        anchor_lon=float(d["anchor_lon"]),
        in_heading_deg=float(d["in_heading_deg"]),
        out_heading_deg=float(d["out_heading_deg"]),
        delta_heading_deg=float(d["delta_heading_deg"]),
        s_entry_local=float(d["s_entry_local"]),
        s_exit_local=float(d["s_exit_local"]),
        pts_e=tuple(float(x) for x in d["pts_e"]),
        pts_n=tuple(float(x) for x in d["pts_n"]),
        pts_s=tuple(float(x) for x in d["pts_s"]),
        pts_theta_rad=tuple(float(x) for x in d["pts_theta_rad"]),
        pts_kappa=tuple(float(x) for x in d["pts_kappa"]),
        pts_v_ms=tuple(float(x) for x in d["pts_v_ms"]),
        approach_lane_y0_m=float(d["approach_lane_y0_m"]) if d.get("approach_lane_y0_m") is not None else None,
        approach_edge_side_y5_m=float(d["approach_edge_side_y5_m"]) if d.get("approach_edge_side_y5_m") is not None else None,
        approach_vis_s=tuple(float(raw_vs[i]) for i in range(nv)),
        approach_vis_fps=tuple(tuple(int(v) for v in raw_vf[i]) for i in range(nv)),
        approach_edge_s=tuple(float(raw_es[i]) for i in range(ne)),
        approach_edge_delta=tuple(float(raw_ed[i]) for i in range(ne)),
        cal_passes=max(1, int(d.get("cal_passes", 1))),
      )
    except Exception:
      return None

  def closest_index(self, e: float, n: float, start_idx: int = 0, window: int = 90) -> int:
    num = len(self.pts_e)
    lo = max(0, start_idx - 10)
    hi = min(num - 1, start_idx + window)
    best_i = lo
    best_d2 = math.inf
    for i in range(lo, hi + 1):
      de = e - self.pts_e[i]
      dn = n - self.pts_n[i]
      d2 = de * de + dn * dn
      if d2 < best_d2:
        best_d2 = d2
        best_i = i
    return best_i

  def point_at_s(self, s: float) -> tuple[float, float, float, float, float]:
    n = len(self.pts_s)
    if s <= self.pts_s[0]:
      return self.pts_e[0], self.pts_n[0], self.pts_theta_rad[0], self.pts_kappa[0], self.pts_v_ms[0]
    if s >= self.pts_s[-1]:
      ext = s - self.pts_s[-1]
      th = self.pts_theta_rad[-1]
      return (
        self.pts_e[-1] + ext * math.sin(th),
        self.pts_n[-1] + ext * math.cos(th),
        th,
        0.0,
        self.pts_v_ms[-1],
      )
    lo, hi = 0, n - 1
    while lo + 1 < hi:
      mid = (lo + hi) // 2
      if self.pts_s[mid] <= s:
        lo = mid
      else:
        hi = mid
    ds = self.pts_s[hi] - self.pts_s[lo]
    f = 0.0 if ds < 1e-6 else _clamp((s - self.pts_s[lo]) / ds, 0.0, 1.0)
    th = (self.pts_theta_rad[lo] + f * wrap_rad(self.pts_theta_rad[hi] - self.pts_theta_rad[lo])) % (2.0 * math.pi)
    return (
      self.pts_e[lo] + f * (self.pts_e[hi] - self.pts_e[lo]),
      self.pts_n[lo] + f * (self.pts_n[hi] - self.pts_n[lo]),
      th,
      self.pts_kappa[lo] + f * (self.pts_kappa[hi] - self.pts_kappa[lo]),
      self.pts_v_ms[lo] + f * (self.pts_v_ms[hi] - self.pts_v_ms[lo]),
    )

  def to_ego_points(self, ego_e: float, ego_n: float, ego_hdg_rad: float,
                    start_idx: int = 0, step_pts: int = 2, max_ahead_m: float = 34.0,
                    camera_fwd_offset_m: float = 1.85,
                    shift_e: float = 0.0, shift_n: float = 0.0) -> list[tuple[float, float]]:
    if not self.pts_e:
      return []
    sh, ch = math.sin(ego_hdg_rad), math.cos(ego_hdg_rad)
    cam_e = ego_e + camera_fwd_offset_m * sh
    cam_n = ego_n + camera_fwd_offset_m * ch
    idx = max(0, min(start_idx, len(self.pts_e) - 1))
    s0 = self.pts_s[idx]
    out: list[tuple[float, float]] = []
    n = len(self.pts_e)
    while idx < n:
      if self.pts_s[idx] - s0 > max_ahead_m:
        break
      de = (self.pts_e[idx] + shift_e) - cam_e
      dn = (self.pts_n[idx] + shift_n) - cam_n
      x_fwd = de * sh + dn * ch
      y_right = de * ch - dn * sh
      if x_fwd >= 0.5:
        out.append((round(x_fwd, 2), round(y_right, 2)))
      idx += step_pts
    return out


@dataclass(frozen=True)
class RecordedRoute:
  version: int
  route_id: str
  name: str
  created_at: float
  total_distance_m: float
  origin_lat: float
  origin_lon: float
  pts_lat: tuple[float, ...]
  pts_lon: tuple[float, ...]
  pts_e: tuple[float, ...]
  pts_n: tuple[float, ...]
  pts_s: tuple[float, ...]
  pts_hdg_deg: tuple[float, ...]
  pts_v_ms: tuple[float, ...]
  pts_kappa: tuple[float, ...]
  turns: tuple[RecordedTurn, ...]
  cal_passes: int = 1

  def to_dict(self) -> dict[str, Any]:
    return {
      "version": int(self.version),
      "route_id": str(self.route_id),
      "name": str(self.name),
      "created_at": round(self.created_at, 1),
      "total_distance_m": round(self.total_distance_m, 1),
      "origin_lat": round(self.origin_lat, 7),
      "origin_lon": round(self.origin_lon, 7),
      "pts_lat": [round(x, 7) for x in self.pts_lat],
      "pts_lon": [round(x, 7) for x in self.pts_lon],
      "pts_e": [round(x, 2) for x in self.pts_e],
      "pts_n": [round(x, 2) for x in self.pts_n],
      "pts_s": [round(x, 2) for x in self.pts_s],
      "pts_hdg_deg": [round(x, 2) for x in self.pts_hdg_deg],
      "pts_v_ms": [round(x, 2) for x in self.pts_v_ms],
      "pts_kappa": [round(x, 4) for x in self.pts_kappa],
      "turns": [t.to_dict() for t in self.turns],
      "cal_passes": int(self.cal_passes),
    }

  @classmethod
  def from_dict(cls, d: dict[str, Any]) -> RecordedRoute | None:
    try:
      n = len(d["pts_lat"])
      if n < 5:
        return None
      turns: list[RecordedTurn] = []
      for td in d.get("turns", ()):
        t = RecordedTurn.from_dict(td)
        if t is not None:
          turns.append(t)
      origin_lat = float(d.get("origin_lat", d["pts_lat"][0]))
      origin_lon = float(d.get("origin_lon", d["pts_lon"][0]))
      pts_lat = tuple(float(x) for x in d["pts_lat"])
      pts_lon = tuple(float(x) for x in d["pts_lon"])
      if "pts_e" in d and len(d["pts_e"]) == n:
        pts_e = tuple(float(x) for x in d["pts_e"])
        pts_n = tuple(float(x) for x in d["pts_n"])
      else:
        enu = [latlon_to_enu(la, lo, origin_lat, origin_lon) for la, lo in zip(pts_lat, pts_lon, strict=True)]
        pts_e = tuple(p[0] for p in enu)
        pts_n = tuple(p[1] for p in enu)
      return cls(
        version=int(d.get("version", 1)),
        route_id=str(d["route_id"]),
        name=str(d["name"]),
        created_at=float(d.get("created_at", 0.0)),
        total_distance_m=float(d["total_distance_m"]),
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        pts_lat=pts_lat,
        pts_lon=pts_lon,
        pts_e=pts_e,
        pts_n=pts_n,
        pts_s=tuple(float(x) for x in d["pts_s"]),
        pts_hdg_deg=tuple(float(x) for x in d["pts_hdg_deg"]),
        pts_v_ms=tuple(float(x) for x in d["pts_v_ms"]),
        pts_kappa=tuple(float(x) for x in d["pts_kappa"]),
        turns=tuple(turns),
        cal_passes=max(1, int(d.get("cal_passes", 1))),
      )
    except Exception:
      return None

  def match_pose(self, lat: float, lon: float, heading_deg: float,
                 prev_idx: int | None = None,
                 max_dist_m: float = 15.0,
                 max_hdg_deg: float = 35.0,
                 allow_global_fallback: bool = True) -> tuple[int, float, float, float] | None:
    """Match (lat, lon, heading_deg) onto recorded route polyline with sub-meter s interpolation.

    Returns (idx, s_route, dist_m, signed_cte_m) or None.
    Uses bounded forward hysteresis around `prev_idx` when localized to avoid
    erroneous jumps on self-intersecting commute loops.
    """
    n = len(self.pts_e)
    if n < 2:
      return None
    ego_e, ego_n = latlon_to_enu(lat, lon, self.origin_lat, self.origin_lon)

    def _search_range(lo: int, hi: int) -> tuple[int, float, float, float] | None:
      best_i = -1
      best_d = max_dist_m
      best_cte = 0.0
      best_frac = 0.0
      for i in range(lo, hi):
        dh = abs(wrap_deg(self.pts_hdg_deg[i] - heading_deg))
        if dh > max_hdg_deg:
          continue
        d, t_seg, _, _ = _seg_project(ego_e, ego_n, self.pts_e[i], self.pts_n[i], self.pts_e[i + 1], self.pts_n[i + 1])
        if d < best_d:
          best_d = d
          best_i = i
          best_frac = t_seg
          hr = math.radians(self.pts_hdg_deg[i])
          best_cte = (ego_e - self.pts_e[i]) * math.cos(hr) - (ego_n - self.pts_n[i]) * math.sin(hr)
      if best_i < 0:
        return None
      return best_i, best_d, best_cte, best_frac

    res: tuple[int, float, float, float] | None = None
    if prev_idx is not None:
      lo = max(0, prev_idx - 12)
      hi = min(n - 1, prev_idx + 55)
      res = _search_range(lo, hi)
      if prev_idx >= n - 60 and (res is None or res[0] >= n - 5):
        wrap_res = _search_range(0, min(n - 1, 250))
        if wrap_res is not None and (res is None or wrap_res[1] < res[1]):
          res = wrap_res
      if res is None and allow_global_fallback:
        res = _search_range(0, n - 1)
    else:
      res = _search_range(0, n - 1)

    if res is None:
      return None
    idx, dist_m, cte_m, frac = res
    s_exact = self.pts_s[idx]
    if idx + 1 < len(self.pts_s):
      s_exact = self.pts_s[idx] + frac * (self.pts_s[idx + 1] - self.pts_s[idx])
    return idx, s_exact, dist_m, cte_m


def _median_or_none(vals: list[float | None]) -> float | None:
  clean = sorted(float(v) for v in vals if v is not None and math.isfinite(v))
  if not clean:
    return None
  return clean[len(clean) // 2]


def _exit_chord_indices(pts_s: Sequence[float], ex_i: int) -> tuple[int, int]:
  """Select straight outgoing chord index pair past turn exit."""
  n = len(pts_s)
  tail_len = pts_s[-1] - pts_s[ex_i]
  lo_off, hi_off = (5.0, min(13.0, tail_len)) if tail_len >= 8.0 else (1.0, 6.0)
  o_a = min(range(ex_i, n), key=lambda k: abs(pts_s[k] - (pts_s[ex_i] + lo_off)))
  o_b = min(range(o_a, n), key=lambda k: abs(pts_s[k] - (pts_s[ex_i] + hi_off)))
  return o_a, o_b


def _align_se2_segment_to_enu(
  odom_seg: list[tuple[float, float]],
  gps_anchor_xy: tuple[float, float],
  gps_in_hdg_rad: float,
  gps_exit_xy: tuple[float, float],
  entry_idx_in_seg: int,
  exit_idx_in_seg: int,
  gps_out_hdg_rad: float | None = None,
) -> list[tuple[float, float]]:
  """Align local SE(2) turn arc into ENU frame and close exit heading/position."""
  n = len(odom_seg)
  if n < 2:
    return list(odom_seg)

  e_i = max(0, min(n - 1, entry_idx_in_seg))
  x_i = max(e_i, min(n - 1, exit_idx_in_seg))

  seg_s = [0.0]
  for k in range(1, n):
    seg_s.append(seg_s[-1] + math.hypot(odom_seg[k][0] - odom_seg[k - 1][0],
                                        odom_seg[k][1] - odom_seg[k - 1][1]))

  # Step A: Incoming straight-approach tangent alignment around entry onto gps_anchor_xy
  oe0, on0 = odom_seg[e_i]
  i_b = min(range(0, e_i + 1), key=lambda k: abs(seg_s[k] - (seg_s[e_i] - 1.0)))
  i_a = min(range(0, i_b + 1), key=lambda k: abs(seg_s[k] - (seg_s[e_i] - 5.0)))
  if math.hypot(odom_seg[i_b][0] - odom_seg[i_a][0], odom_seg[i_b][1] - odom_seg[i_a][1]) < 1.0:
    i_b = e_i
    i_a = max(0, e_i - 4)

  in_de = odom_seg[i_b][0] - odom_seg[i_a][0]
  in_dn = odom_seg[i_b][1] - odom_seg[i_a][1]
  if math.hypot(in_de, in_dn) >= 0.5:
    rot_in = wrap_rad(gps_in_hdg_rad - bearing_rad_enu(in_de, in_dn))
  elif e_i + 1 < n and math.hypot(odom_seg[e_i + 1][0] - oe0, odom_seg[e_i + 1][1] - on0) >= 0.2:
    rot_in = wrap_rad(gps_in_hdg_rad - bearing_rad_enu(odom_seg[e_i + 1][0] - oe0,
                                                       odom_seg[e_i + 1][1] - on0))
  else:
    rot_in = 0.0

  # Compass heading clockwise rotation by `rot_in`:
  # e' = e * cos(rot) + n * sin(rot), n' = -e * sin(rot) + n * cos(rot)
  cr, sr = math.cos(rot_in), math.sin(rot_in)
  rot_pts: list[tuple[float, float]] = []
  for oe, on in odom_seg:
    de = oe - oe0
    dn = on - on0
    rot_pts.append((gps_anchor_xy[0] + (de * cr + dn * sr),
                    gps_anchor_xy[1] + (-de * sr + dn * cr)))

  # Step B: Curvature-weighted angular sweep closure onto outgoing GPS heading
  if gps_out_hdg_rad is not None and math.isfinite(gps_out_hdg_rad) and x_i > e_i + 2:
    o_a, o_b = _exit_chord_indices(seg_s, x_i)
    if math.hypot(rot_pts[o_b][0] - rot_pts[o_a][0], rot_pts[o_b][1] - rot_pts[o_a][1]) < 1.0:
      o_a = x_i
      o_b = min(n - 1, x_i + 4)

    ode = rot_pts[o_b][0] - rot_pts[o_a][0]
    odn = rot_pts[o_b][1] - rot_pts[o_a][1]
    if math.hypot(ode, odn) >= 0.8:
      th_out_odom = bearing_rad_enu(ode, odn)
      sweep_err = wrap_rad(gps_out_hdg_rad - th_out_odom)
      if abs(sweep_err) <= math.radians(18.0):
        th_k: list[float] = []
        ds_k: list[float] = []
        last_th = gps_in_hdg_rad
        for k in range(n - 1):
          dx = rot_pts[k + 1][0] - rot_pts[k][0]
          dy = rot_pts[k + 1][1] - rot_pts[k][1]
          ds = math.hypot(dx, dy)
          ds_k.append(ds)
          if ds >= 1e-6:
            last_th = bearing_rad_enu(dx, dy)
          th_k.append(last_th)

        weights = [
          abs(wrap_rad(th_k[k] - th_k[k - 1])) + 1e-4 if k > 0 else 1e-4
          for k in range(e_i, x_i)
        ]
        w_sum = sum(weights)
        if w_sum > 0.0:
          acc = 0.0
          cur = rot_pts[e_i]
          for k in range(e_i, n - 1):
            if k < x_i:
              d_add = sweep_err * (weights[k - e_i] / w_sum)
              acc_mid = acc + 0.5 * d_add
              acc += d_add
            else:
              acc_mid = sweep_err
            th_new = th_k[k] + acc_mid
            cur = (cur[0] + ds_k[k] * math.sin(th_new),
                   cur[1] + ds_k[k] * math.cos(th_new))
            rot_pts[k + 1] = cur

  # Step C: C2 quintic endpoint translation onto gps_exit_xy (zero entry/exit curvature jump)
  s_b = [0.0]
  for k in range(1, n):
    s_b.append(s_b[-1] + math.hypot(rot_pts[k][0] - rot_pts[k - 1][0],
                                    rot_pts[k][1] - rot_pts[k - 1][1]))
  turn_span = s_b[x_i] - s_b[e_i]
  err_e = gps_exit_xy[0] - rot_pts[x_i][0]
  err_n = gps_exit_xy[1] - rot_pts[x_i][1]
  if x_i > e_i and turn_span > 1.0 and math.hypot(err_e, err_n) <= 4.5:
    for k in range(e_i + 1, n):
      if k >= x_i:
        w = 1.0
      else:
        u = (s_b[k] - s_b[e_i]) / turn_span
        w = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
      rot_pts[k] = (rot_pts[k][0] + w * err_e, rot_pts[k][1] + w * err_n)

  return rot_pts


def build_recorded_route(
  raw_samples: list[dict[str, Any]],
  name: str = "home -> work",
  created_at: float | None = None,
  min_turn_deg: float = 35.0,
) -> RecordedRoute | None:
  """Convert raw recorded samples into a uniform 1 m route with segmented 0.25 m turns."""
  created = time.time() if created_at is None else float(created_at)
  filtered: list[dict[str, Any]] = []
  for s in raw_samples:
    try:
      lat = float(s["lat"])
      lon = float(s["lon"])
      hdg = float(s["heading_deg"])
      v_ego = float(s.get("v_ego", 5.0))
      hacc = float(s.get("hacc_m", 1.0))
      if not all(math.isfinite(x) for x in (lat, lon, hdg, v_ego, hacc)):
        continue
      if hacc > 4.5 or v_ego < -0.5:
        continue
      if filtered:
        pe, pn = latlon_to_enu(lat, lon, filtered[0]["lat"], filtered[0]["lon"])
        le, ln = filtered[-1]["_e"], filtered[-1]["_n"]
        if math.hypot(pe - le, pn - ln) < 0.35:
          continue
      else:
        pe, pn = 0.0, 0.0
      item = dict(s)
      item["_e"] = pe
      item["_n"] = pn
      filtered.append(item)
    except Exception:
      continue

  if len(filtered) < 12:
    return None

  origin_lat = float(filtered[0]["lat"])
  origin_lon = float(filtered[0]["lon"])
  raw_xy = [(p["_e"], p["_n"]) for p in filtered]
  raw_v = [float(p.get("v_ego", 5.0)) for p in filtered]

  # Global 1.0 m route polyline
  xy_1m, v_1m, s_1m = _resample_enu_with_aux(raw_xy, raw_v, step_m=1.0)
  if len(xy_1m) < 10 or s_1m[-1] < 15.0:
    return None
  xy_1m = _smooth_enu_polyline(xy_1m, passes=3)
  th_1m, kappa_1m = _compute_headings_and_kappa(xy_1m, s_1m, span=2)
  hdg_1m = [round(math.degrees(th) % 360.0, 2) for th in th_1m]

  pts_lat: list[float] = []
  pts_lon: list[float] = []
  for e, n in xy_1m:
    la, lo = enu_to_latlon(e, n, origin_lat, origin_lon)
    pts_lat.append(la)
    pts_lon.append(lo)

  # Map each filtered sample's cumulative GPS arc length so we can align approach/SE(2) segments
  s_filt = [0.0]
  for i in range(1, len(filtered)):
    s_filt.append(s_filt[-1] + math.hypot(filtered[i]["_e"] - filtered[i - 1]["_e"],
                                           filtered[i]["_n"] - filtered[i - 1]["_n"]))
  has_odom = all("odom_e" in p and "odom_n" in p and math.isfinite(float(p["odom_e"])) and math.isfinite(float(p["odom_n"]))
                 for p in filtered)

  # Segment turns where |kappa_1m| >= 0.025 (R <= 40 m)
  n_1m = len(xy_1m)
  raw_segs: list[tuple[int, int, int]] = []  # (i_start, i_end, sign)
  i = 0
  while i < n_1m:
    if abs(kappa_1m[i]) >= 0.025:
      sign = 1 if kappa_1m[i] > 0 else -1
      j = i
      while j + 1 < n_1m and abs(kappa_1m[j + 1]) >= 0.010 and (kappa_1m[j + 1] * sign) >= 0:
        j += 1
      # Expand left tightly (>= 0.022) so turn anchor matches real steering turn-in
      ls = i
      while ls - 1 >= 0 and abs(kappa_1m[ls - 1]) >= 0.022 and (kappa_1m[ls - 1] * sign) >= 0:
        ls -= 1
      raw_segs.append((ls, j, sign))
      i = j + 1
    else:
      i += 1

  # Merge adjacent same-sign segments within 8 m
  merged_segs: list[tuple[int, int, int]] = []
  for seg in raw_segs:
    if merged_segs and merged_segs[-1][2] == seg[2] and (s_1m[seg[0]] - s_1m[merged_segs[-1][1]]) <= 8.0:
      merged_segs[-1] = (merged_segs[-1][0], seg[1], seg[2])
    else:
      merged_segs.append(seg)

  turns: list[RecordedTurn] = []
  for ls, rs, sign in merged_segs:
    s_entry = s_1m[ls]
    s_exit = s_1m[rs]
    if (s_exit - s_entry) < 5.0 or s_entry < 12.0 or (s_1m[-1] - s_exit) < 12.0:
      continue

    # Integrate signed heading change across [max(0, ls-2), min(n-1, rs+2)]
    h_lo = max(0, ls - 2)
    h_hi = min(n_1m - 1, rs + 2)
    delta_deg = sum(wrap_deg(hdg_1m[k + 1] - hdg_1m[k]) for k in range(h_lo, h_hi))
    if abs(delta_deg) < min_turn_deg:
      continue
    side = 1 if delta_deg > 0 else -1
    desire = "turnRight" if side == 1 else "turnLeft"

    # Incoming / outgoing street headings from straight approach & exit segments
    in_a = max(0, ls - 14)
    in_b = max(1, ls - 2) if ls >= 3 else min(n_1m - 1, ls + 1)
    in_hdg_rad = bearing_rad_enu(xy_1m[in_b][0] - xy_1m[in_a][0], xy_1m[in_b][1] - xy_1m[in_a][1])
    in_hdg_deg = math.degrees(in_hdg_rad) % 360.0

    if rs + 8 < n_1m:
      out_a = rs + 5
    elif rs + 3 < n_1m:
      out_a = min(n_1m - 2, rs + 2)
    else:
      out_a = rs
    out_b = min(n_1m - 1, rs + 15)
    out_hdg_rad = bearing_rad_enu(xy_1m[out_b][0] - xy_1m[out_a][0], xy_1m[out_b][1] - xy_1m[out_a][1])
    out_hdg_deg = math.degrees(out_hdg_rad) % 360.0

    anchor_lat, anchor_lon = pts_lat[ls], pts_lon[ls]
    s_win_start = max(0.0, s_entry - 28.0)
    s_win_end = min(s_1m[-1], s_exit + 18.0)

    # Compute vision approach medians in [-24 m, -6 m] before s_entry
    lane_vals: list[float | None] = []
    edge_vals: list[float | None] = []
    for k, sf in enumerate(s_filt):
      if (s_entry - 24.0) <= sf <= (s_entry - 6.0):
        ly = filtered[k].get("lane_y0_m")
        if ly is not None and math.isfinite(float(ly)) and abs(float(ly)) <= 1.2:
          lane_vals.append(float(ly))
        if sf <= (s_entry - 8.0):
          if side == 1:
            ey, estd = filtered[k].get("right_edge_y5"), filtered[k].get("right_edge_std")
          else:
            ey, estd = filtered[k].get("left_edge_y5"), filtered[k].get("left_edge_std")
          if ey is not None and estd is not None and math.isfinite(float(ey)) and math.isfinite(float(estd)) and float(estd) < 1.5:
            edge_vals.append(float(ey))

    app_lane_y0 = _median_or_none(lane_vals)
    app_edge_y5 = _median_or_none(edge_vals)

    # Bin approach visual scene fingerprints [-24 m, -2 m] and same-side road-edge opening [-16 m, +1 m]
    vis_s_list: list[float] = []
    vis_fps_list: list[tuple[int, ...]] = []
    for target_m in range(-24, -1):
      best_k = -1
      best_dt = 0.65
      for k, sf in enumerate(s_filt):
        s_rel = sf - s_entry
        if abs(s_rel - target_m) < best_dt and filtered[k].get("vis_fp") is not None:
          best_dt = abs(s_rel - target_m)
          best_k = k
      if best_k >= 0:
        vis_s_list.append(round(s_filt[best_k] - s_entry, 2))
        vis_fps_list.append(tuple(int(v) for v in filtered[best_k]["vis_fp"]))

    edge_s_list: list[float] = []
    edge_d_list: list[float] = []
    e_key = "edge_open_r" if side == 1 else "edge_open_l"
    estd_key = "right_edge_std" if side == 1 else "left_edge_std"
    for target_m in range(-16, 2):
      best_k = -1
      best_dt = 0.65
      for k, sf in enumerate(s_filt):
        s_rel = sf - s_entry
        ev = filtered[k].get(e_key)
        estd = filtered[k].get(estd_key, 99.0)
        if abs(s_rel - target_m) < best_dt and ev is not None and estd is not None and float(estd) <= 1.8:
          best_dt = abs(s_rel - target_m)
          best_k = k
      if best_k >= 0:
        edge_s_list.append(round(s_filt[best_k] - s_entry, 2))
        edge_d_list.append(round(float(filtered[best_k][e_key]), 3))

    # Extract dense 0.25 m turn polyline in anchor ENU frame
    ax0, ay0 = xy_1m[ls]
    ex0, ey0 = xy_1m[rs]
    turn_pts_anchor: list[tuple[float, float]] = []
    turn_vs: list[float] = []

    if has_odom:
      # Gather raw samples in [s_win_start, s_win_end] mapped by s_filt
      idx_lo = max(0, next((k for k, sf in enumerate(s_filt) if sf >= s_win_start), 0))
      idx_hi = min(len(filtered) - 1, next((k for k in range(len(s_filt) - 1, -1, -1) if s_filt[k] <= s_win_end), len(filtered) - 1))
      idx_en = min(idx_hi, max(idx_lo, min(range(idx_lo, idx_hi + 1), key=lambda k: abs(s_filt[k] - s_entry))))
      idx_ex = min(idx_hi, max(idx_en, min(range(idx_en, idx_hi + 1), key=lambda k: abs(s_filt[k] - s_exit))))
      if (idx_hi - idx_lo) >= 6 and (idx_ex - idx_en) >= 2:
        odom_seg = [(float(filtered[k]["odom_e"]), float(filtered[k]["odom_n"])) for k in range(idx_lo, idx_hi + 1)]
        aligned_global = _align_se2_segment_to_enu(
          odom_seg,
          gps_anchor_xy=(ax0, ay0),
          gps_in_hdg_rad=in_hdg_rad,
          gps_exit_xy=(ex0, ey0),
          entry_idx_in_seg=idx_en - idx_lo,
          exit_idx_in_seg=idx_ex - idx_lo,
          gps_out_hdg_rad=out_hdg_rad,
        )
        turn_pts_anchor = [(e - ax0, n - ay0) for e, n in aligned_global]
        turn_vs = [float(filtered[k].get("v_ego", 5.0)) for k in range(idx_lo, idx_hi + 1)]

    if len(turn_pts_anchor) < 6:
      # Fallback cleanly to global smoothed ENU window shifted to anchor
      k_lo = max(0, int(round(s_win_start)))
      k_hi = min(n_1m - 1, int(round(s_win_end)))
      turn_pts_anchor = [(xy_1m[k][0] - ax0, xy_1m[k][1] - ay0) for k in range(k_lo, k_hi + 1)]
      turn_vs = [v_1m[k] for k in range(k_lo, k_hi + 1)]

    t_xy, t_v, t_s = _resample_enu_with_aux(turn_pts_anchor, turn_vs, step_m=0.25)
    if len(t_xy) < 12:
      continue
    t_xy = _smooth_enu_polyline(t_xy, passes=4)
    t_th, t_k = _compute_headings_and_kappa(t_xy, t_s, span=4)  # +/- 1.0 m span @ 0.25 m step

    # Locate closest local s for entry (anchor at (0, 0)) and exit (ex0 - ax0, ey0 - ay0)
    en_i = min(range(len(t_xy)), key=lambda idx_: math.hypot(t_xy[idx_][0], t_xy[idx_][1]))
    ex_dx, ex_dy = ex0 - ax0, ey0 - ay0
    ex_i = min(range(en_i, len(t_xy)), key=lambda idx_: math.hypot(t_xy[idx_][0] - ex_dx, t_xy[idx_][1] - ex_dy))
    s_entry_local = t_s[en_i]
    s_exit_local = max(s_entry_local + 3.0, t_s[ex_i])

    turns.append(RecordedTurn(
      turn_id=len(turns),
      side=side,
      desire=desire,
      s_route_start=s_win_start,
      s_route_entry=s_entry,
      s_route_exit=s_exit,
      s_route_end=s_win_end,
      anchor_lat=anchor_lat,
      anchor_lon=anchor_lon,
      in_heading_deg=in_hdg_deg,
      out_heading_deg=out_hdg_deg,
      delta_heading_deg=delta_deg,
      s_entry_local=s_entry_local,
      s_exit_local=s_exit_local,
      pts_e=tuple(p[0] for p in t_xy),
      pts_n=tuple(p[1] for p in t_xy),
      pts_s=tuple(t_s),
      pts_theta_rad=tuple(t_th),
      pts_kappa=tuple(t_k),
      pts_v_ms=tuple(t_v),
      approach_lane_y0_m=app_lane_y0,
      approach_edge_side_y5_m=app_edge_y5,
      approach_vis_s=tuple(vis_s_list),
      approach_vis_fps=tuple(vis_fps_list),
      approach_edge_s=tuple(edge_s_list),
      approach_edge_delta=tuple(edge_d_list),
      cal_passes=1,
    ))

  route_id = _sanitize_route_id(name, created)
  return RecordedRoute(
    version=2,
    route_id=route_id,
    name=name,
    created_at=created,
    total_distance_m=float(s_1m[-1]),
    origin_lat=origin_lat,
    origin_lon=origin_lon,
    pts_lat=tuple(pts_lat),
    pts_lon=tuple(pts_lon),
    pts_e=tuple(p[0] for p in xy_1m),
    pts_n=tuple(p[1] for p in xy_1m),
    pts_s=tuple(s_1m),
    pts_hdg_deg=tuple(hdg_1m),
    pts_v_ms=tuple(v_1m),
    pts_kappa=tuple(kappa_1m),
    turns=tuple(turns),
    cal_passes=1,
  )


def _interp_route_xy(route: RecordedRoute, s_target: float) -> tuple[float, float]:
  """Linearly interpolate global 1 m ENU (e, n) along route.pts_s, clamped to endpoints."""
  s_arr = route.pts_s
  if not s_arr or not route.pts_e or not route.pts_n:
    return 0.0, 0.0
  n = min(len(s_arr), len(route.pts_e), len(route.pts_n))
  if s_target <= s_arr[0] or n == 1:
    return float(route.pts_e[0]), float(route.pts_n[0])
  if s_target >= s_arr[n - 1]:
    return float(route.pts_e[n - 1]), float(route.pts_n[n - 1])
  lo, hi = 0, n - 1
  while hi - lo > 1:
    mid = (lo + hi) // 2
    if s_arr[mid] <= s_target:
      lo = mid
    else:
      hi = mid
  ds = s_arr[hi] - s_arr[lo]
  f = 0.0 if ds < 1e-6 else _clamp((s_target - s_arr[lo]) / ds, 0.0, 1.0)
  e = route.pts_e[lo] + f * (route.pts_e[hi] - route.pts_e[lo])
  nn = route.pts_n[lo] + f * (route.pts_n[hi] - route.pts_n[lo])
  return float(e), float(nn)


def repair_recorded_route_turns(route: RecordedRoute) -> tuple[RecordedRoute, int]:
  """Idempotently repair saved turn polylines whose exit heading/position remained unclosed."""
  if len(route.pts_e) < 4 or not route.turns:
    return route, 0

  new_turns: list[RecordedTurn] = []
  repaired_count = 0

  for turn in route.turns:
    n_pts = len(turn.pts_e)
    if n_pts < 12 or len(turn.pts_n) != n_pts or len(turn.pts_s) != n_pts:
      new_turns.append(turn)
      continue

    en_e, en_n = _interp_route_xy(route, turn.s_route_entry)
    ex_e, ex_n = _interp_route_xy(route, turn.s_route_exit)
    ex_dx, ex_dy = ex_e - en_e, ex_n - en_n
    if math.hypot(ex_dx, ex_dy) < 3.0:
      new_turns.append(turn)
      continue

    en_i = min(range(n_pts), key=lambda k: math.hypot(turn.pts_e[k], turn.pts_n[k]))
    ex_i = min(range(en_i, n_pts), key=lambda k: abs(turn.pts_s[k] - turn.s_exit_local))

    in_rad = math.radians(turn.in_heading_deg)
    i_b = min(range(0, en_i + 1), key=lambda k: abs(turn.pts_s[k] - (turn.pts_s[en_i] - 1.0)))
    i_a = min(range(0, i_b + 1), key=lambda k: abs(turn.pts_s[k] - (turn.pts_s[en_i] - 5.0)))
    ide = turn.pts_e[i_b] - turn.pts_e[i_a]
    idn = turn.pts_n[i_b] - turn.pts_n[i_a]
    th_in_turn = bearing_rad_enu(ide, idn) if math.hypot(ide, idn) >= 0.8 else in_rad
    d_in_deg = abs(math.degrees(wrap_rad(in_rad - th_in_turn)))

    o_a, o_b = _exit_chord_indices(turn.pts_s, ex_i)
    ode = turn.pts_e[o_b] - turn.pts_e[o_a]
    odn = turn.pts_n[o_b] - turn.pts_n[o_a]

    out_deg = turn.out_heading_deg
    out_rad = math.radians(out_deg)
    n_r = len(route.pts_s)
    if len(route.pts_e) == n_r and len(route.pts_n) == n_r and (route.pts_s[-1] - turn.s_route_exit) >= 8.0:
      ex_r = min(range(n_r), key=lambda k: abs(route.pts_s[k] - turn.s_route_exit))
      r_oa = min(range(ex_r, n_r), key=lambda k: abs(route.pts_s[k] - (turn.s_route_exit + 5.0)))
      r_hi = min(route.pts_s[-1], turn.s_route_exit + 15.0)
      r_ob = min(range(r_oa, n_r), key=lambda k: abs(route.pts_s[k] - r_hi))
      r_de = route.pts_e[r_ob] - route.pts_e[r_oa]
      r_dn = route.pts_n[r_ob] - route.pts_n[r_oa]
      if math.hypot(r_de, r_dn) >= 1.0:
        out_rad = bearing_rad_enu(r_de, r_dn)
        out_deg = math.degrees(out_rad) % 360.0

    if math.hypot(ode, odn) >= 0.8:
      th_out_turn = bearing_rad_enu(ode, odn)
    else:
      th_out_turn = turn.pts_theta_rad[ex_i] if len(turn.pts_theta_rad) == n_pts else out_rad

    d_out_hdg_deg = abs(wrap_deg(out_deg - turn.out_heading_deg))
    d_out_deg = abs(math.degrees(wrap_rad(out_rad - th_out_turn)))
    cte_ex = (turn.pts_e[ex_i] - ex_dx) * math.cos(out_rad) - (turn.pts_n[ex_i] - ex_dy) * math.sin(out_rad)

    e10, n10, _, _, _ = turn.point_at_s(turn.s_exit_local + 10.0)
    ex10_dx = ex_dx + 10.0 * math.sin(out_rad)
    ex10_dy = ex_dy + 10.0 * math.cos(out_rad)
    cte_ex10 = (e10 - ex10_dx) * math.cos(out_rad) - (n10 - ex10_dy) * math.sin(out_rad)

    if d_in_deg <= 2.5 and d_out_hdg_deg <= 0.25 and d_out_deg <= 0.30 and abs(cte_ex) <= 0.50 and abs(cte_ex10) <= 0.75:
      new_turns.append(turn)
      continue

    closed_xy = _align_se2_segment_to_enu(
      list(zip(turn.pts_e, turn.pts_n)),
      gps_anchor_xy=(0.0, 0.0),
      gps_in_hdg_rad=math.radians(turn.in_heading_deg),
      gps_exit_xy=(ex_dx, ex_dy),
      entry_idx_in_seg=en_i,
      exit_idx_in_seg=ex_i,
      gps_out_hdg_rad=out_rad,
    )
    vs_in = list(turn.pts_v_ms) if len(turn.pts_v_ms) == n_pts else [5.0] * n_pts
    t_xy, t_v, t_s = _resample_enu_with_aux(closed_xy, vs_in, step_m=0.25)
    if len(t_xy) < 12:
      new_turns.append(turn)
      continue
    t_xy = _smooth_enu_polyline(t_xy, passes=2)
    t_th, t_k = _compute_headings_and_kappa(t_xy, t_s, span=4)

    new_en_i = min(range(len(t_xy)), key=lambda idx_: math.hypot(t_xy[idx_][0], t_xy[idx_][1]))
    new_ex_i = min(range(new_en_i, len(t_xy)),
                   key=lambda idx_: math.hypot(t_xy[idx_][0] - ex_dx, t_xy[idx_][1] - ex_dy))
    new_s_entry = t_s[new_en_i]
    new_s_exit = max(new_s_entry + 3.0, t_s[new_ex_i])

    new_turns.append(replace(
      turn,
      out_heading_deg=out_deg,
      s_entry_local=new_s_entry,
      s_exit_local=new_s_exit,
      pts_e=tuple(p[0] for p in t_xy),
      pts_n=tuple(p[1] for p in t_xy),
      pts_s=tuple(t_s),
      pts_theta_rad=tuple(t_th),
      pts_kappa=tuple(t_k),
      pts_v_ms=tuple(t_v),
    ))
    repaired_count += 1

  if repaired_count == 0:
    return route, 0
  return replace(route, turns=tuple(new_turns)), repaired_count


class RouteRecorder:
  """100 Hz RAM route + SE(2) turn recorder with non-blocking atomic save."""

  def __init__(self, routes_dir: Path = DEFAULT_ROUTES_DIR, *, async_io: bool = True) -> None:
    self.routes_dir = Path(routes_dir)
    self.async_io = async_io
    self.active = False
    self.name = "home -> work"
    self._samples: list[dict[str, Any]] = []
    self._odom_e = 0.0
    self._odom_n = 0.0
    self._odom_hdg_rad = 0.0
    self._imu_ref_hdg = 0.0
    self._prev_imu_yaw_rad: float | None = None
    self._imu_yaw_reject_ticks = 0
    self._last_stored_pos: tuple[float, float] | None = None
    self._origin_lat = 0.0
    self._origin_lon = 0.0
    self._est_distance_m = 0.0
    self._est_turns = 0
    self._yaw_accum_deg = 0.0
    self._in_turn_est = False
    self._last_saved_route: RecordedRoute | None = None
    self._saving = False

  def start(self, name: str = "home -> work") -> None:
    self.active = True
    self.name = name.strip() or "home -> work"
    self._samples.clear()
    self._odom_e = 0.0
    self._odom_n = 0.0
    self._odom_hdg_rad = 0.0
    self._imu_ref_hdg = 0.0
    self._prev_imu_yaw_rad = None
    self._imu_yaw_reject_ticks = 0
    self._last_stored_pos = None
    self._origin_lat = 0.0
    self._origin_lon = 0.0
    self._est_distance_m = 0.0
    self._est_turns = 0
    self._yaw_accum_deg = 0.0
    self._in_turn_est = False

  def step(self, dt: float, rear_lat: float, rear_lon: float, heading_deg: float, pose_valid: bool,
           hacc_m: float, v_ego: float, yaw_rate_rad_s: float, current_curvature: float,
           lane_y0_m: float | None = None,
           left_edge_y5: float = -10.0, right_edge_y5: float = 10.0,
           left_edge_std: float = 10.0, right_edge_std: float = 10.0,
           left_edge_open_delta: float | None = None,
           right_edge_open_delta: float | None = None,
           vision_fp: tuple[int, ...] | None = None,
           imu_yaw_rad: float | None = None) -> None:
    if not self.active or not pose_valid or hacc_m > 4.5:
      return
    if not (math.isfinite(rear_lat) and math.isfinite(rear_lon) and math.isfinite(heading_deg)):
      return

    if not self._samples:
      self._origin_lat = rear_lat
      self._origin_lon = rear_lon
      self._odom_hdg_rad = math.radians(heading_deg)
      self._imu_ref_hdg = self._odom_hdg_rad
      self._prev_imu_yaw_rad = imu_yaw_rad if (imu_yaw_rad is not None and math.isfinite(imu_yaw_rad)) else None
      self._imu_yaw_reject_ticks = 0

    # Propagate local SE(2) odometry continuously at 100 Hz
    if 0.0 < dt <= 0.25 and math.isfinite(v_ego) and math.isfinite(yaw_rate_rad_s):
      mid_hdg = self._odom_hdg_rad + 0.5 * yaw_rate_rad_s * dt
      self._odom_e += v_ego * dt * math.sin(mid_hdg)
      self._odom_n += v_ego * dt * math.cos(mid_hdg)
      self._odom_hdg_rad = (self._odom_hdg_rad + yaw_rate_rad_s * dt) % (2.0 * math.pi)
      if imu_yaw_rad is not None and math.isfinite(imu_yaw_rad):
        if self._prev_imu_yaw_rad is None:
          self._prev_imu_yaw_rad = imu_yaw_rad
          self._imu_ref_hdg = self._odom_hdg_rad
          self._imu_yaw_reject_ticks = 0
        else:
          dyaw = wrap_rad(imu_yaw_rad - self._prev_imu_yaw_rad)
          if abs(dyaw) <= math.radians(8.0):
            self._prev_imu_yaw_rad = imu_yaw_rad
            self._imu_yaw_reject_ticks = 0
            if abs(dyaw) > 1e-6:
              self._imu_ref_hdg = (self._imu_ref_hdg + dyaw) % (2.0 * math.pi)
              err = wrap_rad(self._imu_ref_hdg - self._odom_hdg_rad)
              if abs(err) <= math.radians(8.0):
                self._odom_hdg_rad = (self._odom_hdg_rad + 0.5 * err) % (2.0 * math.pi)
              else:
                self._imu_ref_hdg = self._odom_hdg_rad
          else:
            self._imu_yaw_reject_ticks += 1
            if self._imu_yaw_reject_ticks >= 5:
              self._prev_imu_yaw_rad = imu_yaw_rad
              self._imu_ref_hdg = self._odom_hdg_rad
              self._imu_yaw_reject_ticks = 0
      if abs(current_curvature) <= 0.015 and v_ego >= 2.0 and hacc_m <= 2.5:
        corr = 0.02 * wrap_rad(math.radians(heading_deg) - self._odom_hdg_rad)
        self._odom_hdg_rad = (self._odom_hdg_rad + corr) % (2.0 * math.pi)
        self._imu_ref_hdg = (self._imu_ref_hdg + corr) % (2.0 * math.pi)
      ds = max(0.0, v_ego) * dt
      self._est_distance_m += ds
      # Quick live UI turn counter estimate (exact count computed on stop)
      if abs(current_curvature) >= 0.025 and v_ego > 0.4:
        self._yaw_accum_deg += abs(math.degrees(yaw_rate_rad_s * dt))
        if not self._in_turn_est and self._yaw_accum_deg >= 35.0:
          self._est_turns += 1
          self._in_turn_est = True
      elif abs(current_curvature) < 0.012:
        self._yaw_accum_deg = 0.0
        self._in_turn_est = False

    ge, gn = latlon_to_enu(rear_lat, rear_lon, self._origin_lat, self._origin_lon)
    if self._last_stored_pos is None or math.hypot(ge - self._last_stored_pos[0], gn - self._last_stored_pos[1]) >= 0.45:
      self._last_stored_pos = (ge, gn)
      self._samples.append({
        "lat": rear_lat,
        "lon": rear_lon,
        "heading_deg": heading_deg,
        "v_ego": v_ego,
        "hacc_m": hacc_m,
        "odom_e": self._odom_e,
        "odom_n": self._odom_n,
        "odom_hdg_rad": self._odom_hdg_rad,
        "lane_y0_m": lane_y0_m,
        "left_edge_y5": left_edge_y5,
        "right_edge_y5": right_edge_y5,
        "left_edge_std": left_edge_std,
        "right_edge_std": right_edge_std,
        "edge_open_l": left_edge_open_delta,
        "edge_open_r": right_edge_open_delta,
        "vis_fp": list(vision_fp) if vision_fp is not None else None,
      })

  def stop_and_save(self, on_saved: Any = None) -> RecordedRoute | None:
    self.active = False
    samples = list(self._samples)
    name = self.name
    self._samples.clear()
    if len(samples) < 12:
      return None

    def _finish() -> RecordedRoute | None:
      route = build_recorded_route(samples, name=name)
      if route is not None:
        save_route_atomic(route, self.routes_dir)
        self._last_saved_route = route
        if on_saved is not None:
          on_saved(route)
      self._saving = False
      return route

    if self.async_io:
      self._saving = True
      threading.Thread(target=_finish, daemon=True, name="RouteReplaySave").start()
      return None
    return _finish()


@dataclass(frozen=True)
class RouteReplayConfig:
  gps_to_rear_axle_m: float = 1.85
  max_gps_hacc_m: float = 4.5
  max_route_dist_m: float = 15.0
  max_route_hdg_deg: float = 35.0
  approach_lookahead_m: float = 35.0
  entry_lead_m: float = 5.0
  desire_lookahead_m: float = 28.0

  v_approach_max_ms: float = 8.5      # 30.6 km/h
  v_track_entry_max_ms: float = 7.5   # 27.0 km/h
  v_track_abort_ms: float = 9.0       # 32.4 km/h
  v_standstill_ms: float = 0.40       # 1.4 km/h

  # Online 2D GNSS lateral + longitudinal camera calibration during straight approach
  max_lat_bias_m: float = 3.5
  bias_alpha: float = 0.08
  max_lon_bias_m: float = 3.0
  lon_bias_alpha: float = 0.14
  lon_bias_max_step_m: float = 0.35
  vision_search_window_m: float = 5.0
  vision_min_sim: float = 0.72
  vision_min_margin: float = 0.05
  vision_min_bank_contrast: float = 0.16
  vision_seq_min_margin: float = 0.04

  # Pure IMU + wheel-distance lock during TRACKING (zero mid-turn position pull by default;
  # heading-only GNSS fusion absorbs IMU gyro scale factor under-read)
  max_gnss_corr_hacc_m: float = 1.2
  max_gnss_corr_jump_m: float = 1.5
  gnss_corr_gain: float = 0.0
  gnss_hdg_corr_gain: float = 1.0

  # Pure-Pursuit + Feedforward + Stanley tracking gains (with smooth entry blend)
  pp_min_lookahead_m: float = 4.2
  pp_lookahead_gain_s: float = 0.30
  pp_max_lookahead_m: float = 7.5
  entry_pp_blend_m: float = 4.5
  entry_ff_weight: float = 0.78
  ff_preview_m: float = 1.0
  ff_weight: float = 0.62
  steer_gain_ff_comp: float = 1.10
  stanley_k_theta: float = 0.07
  stanley_k_cte: float = 0.035
  entry_fb_cap: float = 0.050

  # Kinematic, curb-guard, and abort limits
  max_kappa_right: float = 0.24
  max_kappa_left: float = 0.21
  max_lat_accel_ms2: float = 2.4
  entry_slew_rate: float = 0.16
  unwind_slew_rate: float = 0.24
  max_offpath_m: float = 3.5
  max_tracking_time_s: float = 45.0
  release_angle_deg: float = 35.0
  curb_guard_max_std_m: float = 1.2
  curb_guard_min_margin_m: float = 1.05
  curb_guard_gain: float = 0.08

  # Camera-verified straight exit handoff thresholds
  exit_min_dist_m: float = 6.5
  exit_max_dist_m: float = 14.0
  exit_aligned_hdg_deg: float = 6.0
  exit_unwound_angle_deg: float = 20.0
  exit_model_max_kappa: float = 0.015
  exit_model_ready_s: float = 0.40
  exit_handoff_blend_s: float = 0.45
  hud_update_period_s: float = 0.10


@dataclass(frozen=True)
class RouteReplayObservation:
  dt: float
  mode: str                                 # "off" | "shadow" | "blinker" | "auto"
  lat_ready: bool
  v_ego: float
  yaw_rate_rad_s: float
  current_curvature: float
  steering_angle_deg: float
  left_blinker: bool
  right_blinker: bool
  left_blindspot: bool
  right_blindspot: bool
  driver_override: bool
  model_curvature: float
  model_valid: bool
  rear_lat: float
  rear_lon: float
  heading_deg: float
  hacc_m: float
  gps_fused: bool
  pose_valid: bool
  lane_y0_m: float | None = None
  left_road_edge_y5: float = -10.0
  right_road_edge_y5: float = 10.0
  left_road_edge_std: float = 10.0
  right_road_edge_std: float = 10.0
  left_road_edge_open_delta: float | None = None
  right_road_edge_open_delta: float | None = None
  vision_fp: tuple[int, ...] | None = None
  imu_yaw_rad: float | None = None
  lat_active: bool = False


@dataclass(frozen=True)
class RouteReplayCommand:
  phase: RouteReplayPhase
  mode: str
  side: RouteReplaySide
  desire_dir: TurnDirection
  override_active: bool
  hold_blinker_lat: bool
  desired_curvature: float
  reason: str
  turn_id: int = -1
  dist_to_entry_m: float = 0.0
  cte_m: float = 0.0
  lat_bias_m: float = 0.0
  lon_bias_m: float = 0.0
  total_yaw_deg: float = 0.0
  hud_ego_pts: tuple[tuple[float, float], ...] = ()
  rec_distance_m: float = 0.0
  rec_turns: int = 0
  route_name: str = ""
  route_id: str = ""
  suppress_stage2: bool = False
  cal_passes: int = 1
  source_mode: str = "bank"
  avail_right_m: float | None = None
  avail_left_m: float | None = None
  toast: str = ""
  bank_turns_count: int = 0
  bank_cells_count: int = 0
  active_shadow_only: bool = False


def _solve_linear_spd(A: list[list[float]], b: list[float]) -> list[float] | None:
  """Solve dense symmetric linear system Ax = b via Gaussian elimination with partial pivoting."""
  n = len(b)
  if n == 0 or len(A) != n:
    return []
  M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]
  for col in range(n):
    piv = max(range(col, n), key=lambda r: abs(M[r][col]))
    if abs(M[piv][col]) < 1e-9 or not math.isfinite(M[piv][col]):
      return None
    if piv != col:
      M[col], M[piv] = M[piv], M[col]
    inv = 1.0 / M[col][col]
    for r in range(col + 1, n):
      factor = M[r][col] * inv
      if factor == 0.0:
        continue
      for c in range(col, n + 1):
        M[r][c] -= factor * M[col][c]

  x = [0.0] * n
  for r in range(n - 1, -1, -1):
    s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
    val = s / M[r][r]
    if not math.isfinite(val):
      return None
    x[r] = val
  return x


def calibrate_route_se2_graph(
  route: RecordedRoute,
  leg_lat_obs: dict[int, tuple[float, float]] | None = None,
  inter_turn_odom_deltas: dict[tuple[int, int], tuple[float, float, float]] | None = None,
  *,
  gps_prior_sigma_m: float = 1.5,
  max_shift_m: float = 2.5,
) -> RecordedRoute:
  """Refine per-turn map anchors globally by fusing perpendicular camera normal constraints + SE(2) odometry."""
  turns = list(route.turns)
  m = len(turns)
  if m == 0:
    return route

  dim = 2 * m
  A = [[0.0] * dim for _ in range(dim)]
  b = [0.0] * dim

  w_gps = 1.0 / max(gps_prior_sigma_m * gps_prior_sigma_m, 1e-4)
  for i in range(dim):
    A[i][i] += w_gps

  if leg_lat_obs:
    for tid, (lat_corr, sigma_lat) in leg_lat_obs.items():
      if not (0 <= tid < m) or not math.isfinite(lat_corr) or not math.isfinite(sigma_lat) or sigma_lat <= 0.0:
        continue
      w = 1.0 / max(sigma_lat * sigma_lat, 1e-4)
      th = math.radians(turns[tid].in_heading_deg)
      ne = math.cos(th)
      nn = -math.sin(th)
      idx = 2 * tid
      A[idx][idx] += w * ne * ne
      A[idx][idx + 1] += w * ne * nn
      A[idx + 1][idx] += w * ne * nn
      A[idx + 1][idx + 1] += w * nn * nn
      b[idx] += w * ne * lat_corr
      b[idx + 1] += w * nn * lat_corr

  if inter_turn_odom_deltas:
    for (ti, tj), (err_e, err_n, sigma_odom) in inter_turn_odom_deltas.items():
      if not (0 <= ti < m and 0 <= tj < m and ti != tj):
        continue
      if not (math.isfinite(err_e) and math.isfinite(err_n) and math.isfinite(sigma_odom)) or sigma_odom <= 0.0:
        continue
      w = 1.0 / max(sigma_odom * sigma_odom, 1e-4)
      for coord, err in ((0, err_e), (1, err_n)):
        ii = 2 * ti + coord
        jj = 2 * tj + coord
        A[ii][ii] += w
        A[jj][jj] += w
        A[ii][jj] -= w
        A[jj][ii] -= w
        b[ii] -= w * err
        b[jj] += w * err

  sol = _solve_linear_spd(A, b)
  if sol is None:
    return route

  updated_turns: list[RecordedTurn] = []
  for tid, turn in enumerate(turns):
    de = float(sol[2 * tid])
    dn = float(sol[2 * tid + 1])
    norm = math.hypot(de, dn)
    if norm > max_shift_m and norm > 1e-6:
      scale = max_shift_m / norm
      de *= scale
      dn *= scale
    if norm < 1e-4:
      updated_turns.append(turn)
      continue
    new_lat, new_lon = enu_to_latlon(de, dn, turn.anchor_lat, turn.anchor_lon)
    in_rad = math.radians(turn.in_heading_deg)
    ds_lon = de * math.sin(in_rad) + dn * math.cos(in_rad)
    s_start = max(0.0, turn.s_route_start + ds_lon)
    s_entry = max(s_start, turn.s_route_entry + ds_lon)
    s_exit = max(s_entry + 1.0, turn.s_route_exit + ds_lon)
    s_end = max(s_exit, turn.s_route_end + ds_lon)
    updated_turns.append(replace(
      turn,
      anchor_lat=new_lat,
      anchor_lon=new_lon,
      s_route_start=s_start,
      s_route_entry=s_entry,
      s_route_exit=s_exit,
      s_route_end=s_end,
    ))

  return replace(route, turns=tuple(updated_turns))


def refine_turn_from_pass(
  turn: RecordedTurn,
  pass_samples: list[dict[str, Any]],
  *,
  max_anchor_shift_m: float = 2.5,
  max_med_hacc_m: float = 2.5,
) -> RecordedTurn | None:
  """Update a RecordedTurn with a clean repeat pass (anchor Consensus, vision keyframes, edge anchors)."""
  if len(pass_samples) < 10:
    return None

  haccs = sorted(float(s["hacc_m"]) for s in pass_samples if s.get("hacc_m") is not None and math.isfinite(float(s["hacc_m"])))
  if not haccs or haccs[len(haccs) // 2] > max_med_hacc_m:
    return None

  hdgs = [float(s["heading_deg"]) for s in pass_samples if s.get("heading_deg") is not None and math.isfinite(float(s["heading_deg"]))]
  if len(hdgs) < 6:
    return None
  hdg_sweep = sum(wrap_deg(hdgs[k] - hdgs[k - 1]) for k in range(1, len(hdgs)))
  if abs(hdg_sweep - turn.delta_heading_deg) > 25.0:
    return None

  # Prefer calibrated approach shift vectors (ego_gps - true_map); fallback to track-vs-path ENU offset
  app_se = [float(s["shift_e"]) for s in pass_samples if s.get("phase") == "APPROACH" and s.get("shift_e") is not None]
  app_sn = [float(s["shift_n"]) for s in pass_samples if s.get("phase") == "APPROACH" and s.get("shift_n") is not None]
  if app_se and app_sn:
    de_raw = sorted(app_se)[len(app_se) // 2]
    dn_raw = sorted(app_sn)[len(app_sn) // 2]
  else:
    track_se = [float(s["track_err_e"]) for s in pass_samples if s.get("track_err_e") is not None]
    track_sn = [float(s["track_err_n"]) for s in pass_samples if s.get("track_err_n") is not None]
    if not track_se or not track_sn:
      return None
    de_raw = sorted(track_se)[len(track_se) // 2]
    dn_raw = sorted(track_sn)[len(track_sn) // 2]

  if not (math.isfinite(de_raw) and math.isfinite(dn_raw)):
    return None
  if math.hypot(de_raw, dn_raw) > max_anchor_shift_m:
    return None

  new_passes = min(turn.cal_passes + 1, 999)
  w = 1.0 / float(min(new_passes, 8))
  de_step, dn_step = w * de_raw, w * dn_raw
  new_lat, new_lon = enu_to_latlon(de_step, dn_step, turn.anchor_lat, turn.anchor_lon)
  in_rad = math.radians(turn.in_heading_deg)
  ds_lon = de_step * math.sin(in_rad) + dn_step * math.cos(in_rad)
  s_start = max(0.0, turn.s_route_start + ds_lon)
  s_entry = max(s_start, turn.s_route_entry + ds_lon)
  s_exit = max(s_entry + 1.0, turn.s_route_exit + ds_lon)
  s_end = max(s_exit, turn.s_route_end + ds_lon)

  # Refine vision lane center & side road-edge approach baselines when valid on straight approach
  app_lanes = [float(s["lane_y0_m"]) for s in pass_samples
               if s.get("phase") == "APPROACH" and s.get("lane_y0_m") is not None and abs(float(s["lane_y0_m"])) <= 1.2]
  new_lane_y0 = turn.approach_lane_y0_m
  if app_lanes:
    med_lane = sorted(app_lanes)[len(app_lanes) // 2]
    new_lane_y0 = med_lane if new_lane_y0 is None else ((1.0 - w) * new_lane_y0 + w * med_lane)

  app_edges = [float(s["edge_side_y5_m"]) for s in pass_samples
               if s.get("phase") == "APPROACH"
               and s.get("edge_side_y5_m") is not None
               and float(s.get("edge_std", 99.0)) < 1.5
               and float(s.get("s_rel_cal", -99.0)) <= -8.0]
  new_edge_y5 = turn.approach_edge_side_y5_m
  if app_edges:
    med_edge = sorted(app_edges)[len(app_edges) // 2]
    new_edge_y5 = med_edge if new_edge_y5 is None else ((1.0 - w) * new_edge_y5 + w * med_edge)

  # Average matched vision fingerprints using calibrated longitudinal offset s_rel_cal
  new_vis_fps = list(turn.approach_vis_fps)
  if turn.approach_vis_s and new_vis_fps:
    vis_cands = [(float(s["s_rel_cal"]), s["vis_fp"]) for s in pass_samples
                 if s.get("vis_fp") is not None and s.get("s_rel_cal") is not None]
    for bi, target_s in enumerate(turn.approach_vis_s):
      best_fp = None
      best_d = 0.75
      for s_cal, fp in vis_cands:
        if abs(s_cal - target_s) < best_d:
          best_d = abs(s_cal - target_s)
          best_fp = fp
      if best_fp is not None:
        new_vis_fps[bi] = average_vision_fps(new_vis_fps[bi], best_fp, w)

  return replace(
    turn,
    s_route_start=s_start,
    s_route_entry=s_entry,
    s_route_exit=s_exit,
    s_route_end=s_end,
    anchor_lat=new_lat,
    anchor_lon=new_lon,
    approach_lane_y0_m=new_lane_y0,
    approach_edge_side_y5_m=new_edge_y5,
    approach_vis_fps=tuple(tuple(int(v) for v in fp) for fp in new_vis_fps),
    cal_passes=new_passes,
  )


class RouteReplayController:
  """100 Hz GPS + SE(2) + Desire Route Replay Controller with Fail-Closed Guards."""

  def __init__(self, cfg: RouteReplayConfig | None = None,
               routes_dir: Path = DEFAULT_ROUTES_DIR,
               state_path: Path = DEFAULT_STATE_PATH,
               bank_dir: Path | None = None,
               *, async_io: bool = True) -> None:
    self.cfg = cfg or RouteReplayConfig()
    self.routes_dir = Path(routes_dir)
    self.state_path = Path(state_path)
    resolved_bank_dir = Path(bank_dir) if bank_dir is not None else (
      DEFAULT_TURN_BANK_DIR if self.routes_dir == DEFAULT_ROUTES_DIR else (self.routes_dir.parent / "turn_bank")
    )
    self._async_io = bool(async_io)
    self.recorder = RouteRecorder(self.routes_dir, async_io=async_io)
    self.turn_bank = TurnBankStore(bank_dir=resolved_bank_dir, routes_dir=self.routes_dir)
    self.harvester = PassiveTurnHarvester(self.turn_bank, async_io=async_io)

    self.phase = RouteReplayPhase.OFF
    self.mode = "off"
    self.source_mode = "bank"
    self.auto_learn = True
    self.auto_calibrate = True
    self.route: RecordedRoute | None = None
    self._loaded_route_id = ""
    self._last_state_poll_t = -math.inf
    self._last_state_sig: tuple[int, int, int] | None = None
    self._cached_state: dict[str, Any] = dict(DEFAULT_STATE)

    self._route_idx: int | None = None
    self._off_route_ticks = 0
    self._active_turn: RecordedTurn | BankTurn | None = None
    self._completed_turn_ids: set[int] = set()
    self._completed_at_s: dict[int, float] = {}
    self._yielded_turn_id: int = -1

    # Turn Bank dual-slot lookup & cooldown state
    self._slot_right: tuple[BankTurn, float, float] | None = None
    self._slot_left: tuple[BankTurn, float, float] | None = None
    self._last_bank_query_t = -math.inf
    self._last_bank_query_ll: tuple[float, float] | None = None
    self._last_bank_gen: int = -1
    self._completed_bank_uids: dict[str, tuple[float, float, float]] = {}
    self._yielded_bank_uids: dict[str, tuple[float, float]] = {}
    self._sim_t = 0.0
    self._toast_text = ""
    self._toast_until_t = -math.inf

    # Online 2D camera+GPS bias, multi-pass calibration & local SE(2) state
    self._lat_bias_m = 0.0
    self._lon_bias_m = 0.0
    self._shift_e = 0.0
    self._shift_n = 0.0
    self._track_e = 0.0
    self._track_n = 0.0
    self._track_hdg_rad = 0.0
    self._track_hdg_entry_rad = 0.0
    self._prev_imu_yaw_rad: float | None = None
    self._imu_yaw_accum_rad = 0.0
    self._imu_yaw_reject_ticks = 0
    self._exit_model_ready_s = 0.0
    self._exit_blend_active = False
    self._exit_blend_forced = False
    self._exit_blend_elapsed_s = 0.0
    self._path_idx = 0
    self._tracking_time_s = 0.0
    self._total_yaw_deg = 0.0
    self._last_cmd_curv = 0.0
    self._hud_pts_s = 0.0
    self._last_hud_pts: tuple[tuple[float, float], ...] = ()
    self._last_saved_callback = None

    self._app_vis_s_hist: list[float] = []
    self._app_vis_fp_hist: list[tuple[int, ...]] = []
    self._app_edge_s_hist: list[float] = []
    self._app_edge_delta_hist: list[float] = []
    self._pass_buf: list[dict[str, Any]] = []
    self._pass_last_sample_s: float = -math.inf
    self._pass_last_track_t: float = -math.inf
    self._cont_odom_e = 0.0
    self._cont_odom_n = 0.0
    self._cont_odom_hdg = 0.0
    self._cont_odom_init = False
    self._entry_odom_snapshot: tuple[float, float, float, float] | None = None
    self._pass_anchor_records: dict[int, tuple[float, float, float, float]] = {}
    self._cal_save_lock = threading.Lock()

  def is_active_mode(self) -> bool:
    return self.mode in ("blinker", "auto") and not self.recorder.active

  def is_recording_or_active(self) -> bool:
    return bool(self.recorder.active or self.mode != "off" or self.auto_learn)

  def set_route(self, route: RecordedRoute | None) -> None:
    self.route = route
    self._loaded_route_id = route.route_id if route is not None else ""
    if route is not None:
      self.source_mode = "route"
    self._route_idx = None
    self._off_route_ticks = 0
    self._active_turn = None
    self._slot_right = None
    self._slot_left = None
    self._completed_turn_ids.clear()
    self._completed_at_s.clear()
    self._yielded_turn_id = -1
    self._cont_odom_init = False
    self._pass_anchor_records.clear()
    self._reset_turn_tracking()

  def _reset_turn_tracking(self) -> None:
    self._lat_bias_m = 0.0
    self._lon_bias_m = 0.0
    self._shift_e = 0.0
    self._shift_n = 0.0
    self._track_hdg_entry_rad = 0.0
    self._prev_imu_yaw_rad = None
    self._imu_yaw_accum_rad = 0.0
    self._imu_yaw_reject_ticks = 0
    self._exit_model_ready_s = 0.0
    self._exit_blend_active = False
    self._exit_blend_forced = False
    self._exit_blend_elapsed_s = 0.0
    self._path_idx = 0
    self._tracking_time_s = 0.0
    self._total_yaw_deg = 0.0
    self._hud_pts_s = 0.0
    self._last_hud_pts = ()
    self._app_vis_s_hist.clear()
    self._app_vis_fp_hist.clear()
    self._app_edge_s_hist.clear()
    self._app_edge_delta_hist.clear()
    self._pass_buf.clear()
    self._pass_last_sample_s = -math.inf
    self._pass_last_track_t = -math.inf
    self._entry_odom_snapshot = None

  def sync_state_from_disk(self, now: float) -> dict[str, Any]:
    if (now - self._last_state_poll_t) < 0.50:
      return self._cached_state
    self._last_state_poll_t = now
    self.harvester.request_sync()
    cur_gen = int(self.turn_bank.cached_stats().get("generation", 0))
    if cur_gen != self._last_bank_gen:
      self._last_bank_gen = cur_gen
      self._last_bank_query_t = -math.inf
    try:
      if self.state_path.exists():
        st_stat = self.state_path.stat()
        sig = (st_stat.st_mtime_ns, st_stat.st_ino, st_stat.st_size)
        if sig != self._last_state_sig:
          self._last_state_sig = sig
          st = load_replay_state(self.state_path)
          self._cached_state = st
          self._apply_state(st)
    except Exception:
      pass
    return self._cached_state

  def _apply_state(self, st: dict[str, Any]) -> None:
    rec_req = bool(st.get("recording", False))
    rec_name = str(st.get("recording_name", "home -> work")).strip() or "home -> work"
    mode_req = str(st.get("mode", "off")).strip().lower()
    if mode_req not in REPLAY_MODES:
      mode_req = "off"
    src_req = str(st.get("source_mode", self.source_mode)).strip().lower()
    if src_req not in REPLAY_SOURCE_MODES:
      src_req = "bank"
    sel_id = str(st.get("selected_route_id", "")).strip()
    self.auto_calibrate = bool(st.get("auto_calibrate", True))
    new_auto_learn = bool(st.get("auto_learn", True))
    if new_auto_learn != self.auto_learn:
      self.auto_learn = new_auto_learn
      self.harvester.reset()

    if src_req != self.source_mode:
      self.source_mode = src_req
      self._active_turn = None
      self._slot_right = None
      self._slot_left = None
      self._route_idx = None
      self._off_route_ticks = 0
      self._last_bank_query_t = -math.inf
      self._reset_turn_tracking()
      if self.phase not in (RouteReplayPhase.OFF, RouteReplayPhase.RECORDING):
        self.phase = RouteReplayPhase.OFF_ROUTE

    if rec_req and not self.recorder.active:
      self.phase = RouteReplayPhase.RECORDING
      self.mode = mode_req
      self._active_turn = None
      self._reset_turn_tracking()
      self.harvester.reset()
      self.recorder.start(rec_name)
      return

    if not rec_req and self.recorder.active:
      def _on_saved(saved: RecordedRoute) -> None:
        cur = load_replay_state(self.state_path)
        cur["recording"] = False
        cur["selected_route_id"] = saved.route_id
        cur["save_seq"] = int(cur.get("save_seq", 0)) + 1
        save_replay_state(cur, self.state_path)
        self.harvester.request_import_route(saved)

      self.recorder.stop_and_save(on_saved=_on_saved)
      self.harvester.reset()
      self.phase = RouteReplayPhase.OFF

    prev_mode = self.mode
    self.mode = mode_req
    if self.phase == RouteReplayPhase.TRACKING and prev_mode == "shadow" and mode_req in ("blinker", "auto"):
      self.phase = RouteReplayPhase.FOLLOWING_ROUTE
      self._active_turn = None
      self._reset_turn_tracking()
    if self.source_mode == "route" and sel_id and sel_id != self._loaded_route_id:
      loaded = load_saved_route(sel_id, self.routes_dir)
      if loaded is not None:
        self.set_route(loaded)

  def _active_toast(self) -> str:
    return self._toast_text if self._sim_t <= self._toast_until_t else ""

  def _poll_harvester_toast(self) -> None:
    ev = self.harvester.pop_recent_event()
    if ev is None:
      return
    s_ch = "R" if ev.side == 1 else "L"
    if ev.kind == "saved_new":
      self._toast_text = f"SAVED NEW {s_ch}"
    elif ev.kind == "updated_override":
      self._toast_text = f"UPDATED {s_ch} TURN"
    elif ev.kind == "recovered_ready":
      self._toast_text = f"RECOVERED {s_ch}"
    elif ev.kind == "downgraded_shadow":
      self._toast_text = f"BANK SHADOW {s_ch}"
    else:
      return
    self._toast_until_t = self._sim_t + 3.0
    self._last_bank_query_t = -math.inf

  def _cmd(self, obs: RouteReplayObservation, *, override_active: bool, hold_blinker_lat: bool,
           desired_curvature: float, reason: str,
           side: RouteReplaySide = RouteReplaySide.NONE,
           desire_dir: TurnDirection = TurnDirection.none,
           turn_id: int = -1, dist_to_entry_m: float = 0.0,
           cte_m: float = 0.0, hud_pts: tuple[tuple[float, float], ...] = (),
           avail_right_m: float | None = None,
           avail_left_m: float | None = None,
           active_shadow_only: bool = False) -> RouteReplayCommand:
    suppress = bool(self.recorder.active or (obs.mode != "off" and self.mode != "off"))
    b_stats = self.turn_bank.cached_stats() if self.source_mode == "bank" else {"turns": 0, "cells": 0}
    cal_p = self.route.cal_passes if (self.source_mode == "route" and self.route is not None) else (
      self._active_turn.cal_passes if self._active_turn is not None else 1
    )
    r_name = (
      self.recorder.name if self.recorder.active
      else (f"turn bank ({b_stats['turns']}T)" if self.source_mode == "bank" else (self.route.name if self.route is not None else ""))
    )
    return RouteReplayCommand(
      phase=self.phase,
      mode=self.mode,
      side=side,
      desire_dir=desire_dir,
      override_active=override_active,
      hold_blinker_lat=hold_blinker_lat,
      desired_curvature=desired_curvature,
      reason=reason,
      turn_id=turn_id,
      dist_to_entry_m=dist_to_entry_m,
      cte_m=cte_m,
      lat_bias_m=self._lat_bias_m,
      lon_bias_m=self._lon_bias_m,
      total_yaw_deg=self._total_yaw_deg,
      hud_ego_pts=hud_pts,
      rec_distance_m=self.recorder._est_distance_m if self.recorder.active else 0.0,
      rec_turns=self.recorder._est_turns if self.recorder.active else 0,
      route_name=r_name,
      route_id=self._loaded_route_id if self.source_mode == "route" else "turn_bank",
      suppress_stage2=suppress,
      cal_passes=cal_p,
      source_mode=self.source_mode,
      avail_right_m=avail_right_m,
      avail_left_m=avail_left_m,
      toast=self._active_toast(),
      bank_turns_count=int(b_stats["turns"]),
      bank_cells_count=int(b_stats["cells"]),
      active_shadow_only=active_shadow_only,
    )

  def _yield_turn(self, obs: RouteReplayObservation, reason: str) -> RouteReplayCommand:
    turn = self._active_turn
    tid = turn.turn_id if turn is not None else -1
    side = RouteReplaySide.RIGHT if (turn and turn.side == 1) else (RouteReplaySide.LEFT if turn else RouteReplaySide.NONE)
    if isinstance(turn, BankTurn):
      self._yielded_bank_uids[turn.turn_uid] = (turn.anchor_lat, turn.anchor_lon)
      if reason == "driver_override" and self.auto_learn:
        s_ego_now = turn.pts_s[min(self._path_idx, len(turn.pts_s) - 1)] if turn.pts_s else 0.0
        # Only attribute interruption to curve learning if override occurred BEFORE turn exit
        if s_ego_now < turn.s_exit_local and self.harvester._state != "EXITING":
          self.harvester.mark_interrupted_turn(
            turn.turn_uid, turn.side, turn.out_heading_deg, override_s=s_ego_now, now=self._sim_t,
          )
    self.phase = RouteReplayPhase.YIELDED
    self._yielded_turn_id = tid
    self._active_turn = None
    self._reset_turn_tracking()
    return self._cmd(
      obs, override_active=False, hold_blinker_lat=False, desired_curvature=obs.model_curvature,
      reason=reason, side=side, desire_dir=TurnDirection.none, turn_id=tid,
    )

  def _find_upcoming_turn(self, s_route: float, heading_deg: float) -> RecordedTurn | None:
    if self.route is None:
      return None
    for turn in self.route.turns:
      # Allow re-arming a completed loop turn once ego passed > 25 m before it
      if turn.turn_id in self._completed_turn_ids:
        if s_route < self._completed_at_s.get(turn.turn_id, -1e9) - 25.0:
          self._completed_turn_ids.discard(turn.turn_id)
        else:
          continue
      if turn.turn_id == self._yielded_turn_id:
        continue
      dist = turn.s_route_entry - s_route
      # 3.0 m Schmitt-trigger hysteresis once armed avoids APPROACH <-> FOLLOWING_ROUTE chatter
      max_look = self.cfg.approach_lookahead_m + (3.0 if (self._active_turn and self._active_turn.turn_id == turn.turn_id) else 0.0)
      if -4.5 <= dist <= max_look:
        if abs(wrap_deg(turn.in_heading_deg - heading_deg)) <= 40.0 or dist <= 3.0:
          return turn
    return None

  def _update_approach_bias(self, obs: RouteReplayObservation, turn: RecordedTurn,
                            ego_e: float, ego_n: float, s_rel_gps: float) -> None:
    cfg = self.cfg
    in_rad = math.radians(turn.in_heading_deg)
    if abs(wrap_deg(obs.heading_deg - turn.in_heading_deg)) > 12.0 or abs(obs.current_curvature) > 0.018:
      return

    # 1. Online lateral drift cancellation (camera lane center -> straight-approach same-side road edge)
    e_gps = ego_e * math.cos(in_rad) - ego_n * math.sin(in_rad)
    e_vis: float | None = None
    if obs.lane_y0_m is not None and turn.approach_lane_y0_m is not None and s_rel_gps <= -4.0:
      e_vis = obs.lane_y0_m - turn.approach_lane_y0_m
    elif turn.approach_edge_side_y5_m is not None and s_rel_gps <= -8.0:
      if turn.side == 1 and obs.right_road_edge_std < 1.5:
        e_vis = turn.approach_edge_side_y5_m - obs.right_road_edge_y5
      elif turn.side == -1 and obs.left_road_edge_std < 1.5:
        e_vis = turn.approach_edge_side_y5_m - obs.left_road_edge_y5
    if e_vis is not None:
      e_vis = _clamp(e_vis, -1.2, 1.2)
      raw_bias = _clamp(e_gps - e_vis, -cfg.max_lat_bias_m, cfg.max_lat_bias_m)
      a = cfg.bias_alpha
      self._lat_bias_m = (1.0 - a) * self._lat_bias_m + a * raw_bias
    elif s_rel_gps <= -8.0 and turn.approach_lane_y0_m is None and turn.approach_edge_side_y5_m is None:
      raw_bias = _clamp(e_gps, -cfg.max_lat_bias_m, cfg.max_lat_bias_m)
      a = cfg.bias_alpha
      self._lat_bias_m = (1.0 - a) * self._lat_bias_m + a * raw_bias

    # 2. Online longitudinal drift cancellation:
    # Primary: multi-frame sequence correlation across driving_vision keys (with contrast gate)
    used_vis = False
    if obs.vision_fp is not None and -23.5 <= s_rel_gps <= -1.5:
      if not self._app_vis_s_hist or (s_rel_gps - self._app_vis_s_hist[-1]) >= 0.70:
        self._app_vis_s_hist.append(float(s_rel_gps))
        self._app_vis_fp_hist.append(tuple(int(v) for v in obs.vision_fp))
        if len(self._app_vis_s_hist) > 36:
          self._app_vis_s_hist.pop(0)
          self._app_vis_fp_hist.pop(0)
    if len(self._app_vis_s_hist) >= 5:
      best_vis_shift: float | None = None
      best_vis_sim = -1.0
      if isinstance(turn, BankTurn) and turn.vis_experiences:
        for exp in turn.vis_experiences:
          if len(exp.vis_fps) < 5:
            continue
          v_sh, v_sm = match_vision_sequence(
            self._app_vis_s_hist, self._app_vis_fp_hist,
            exp.vis_s, exp.vis_fps,
            max_shift_m=cfg.max_lon_bias_m,
            min_sim=cfg.vision_min_sim,
            min_margin=cfg.vision_seq_min_margin,
            min_bank_contrast=cfg.vision_min_bank_contrast,
          )
          if v_sh is not None and v_sm > best_vis_sim:
            best_vis_sim = v_sm
            best_vis_shift = v_sh
      elif len(turn.approach_vis_fps) >= 5:
        v_sh, v_sm = match_vision_sequence(
          self._app_vis_s_hist, self._app_vis_fp_hist,
          turn.approach_vis_s, turn.approach_vis_fps,
          max_shift_m=cfg.max_lon_bias_m,
          min_sim=cfg.vision_min_sim,
          min_margin=cfg.vision_seq_min_margin,
          min_bank_contrast=cfg.vision_min_bank_contrast,
        )
        if v_sh is not None:
          best_vis_shift = v_sh
      if best_vis_shift is not None:
        raw_lon = _clamp(best_vis_shift, -cfg.max_lon_bias_m, cfg.max_lon_bias_m)
        step = _clamp(cfg.lon_bias_alpha * (raw_lon - self._lon_bias_m), -cfg.lon_bias_max_step_m, cfg.lon_bias_max_step_m)
        self._lon_bias_m = _clamp(self._lon_bias_m + step, -cfg.max_lon_bias_m, cfg.max_lon_bias_m)
        used_vis = True

    # Fallback: same-side modelV2 road-edge corner opening profile matching
    edge_open = obs.right_road_edge_open_delta if turn.side == 1 else obs.left_road_edge_open_delta
    edge_std = obs.right_road_edge_std if turn.side == 1 else obs.left_road_edge_std
    if edge_open is not None and math.isfinite(edge_open) and edge_std <= 1.6 and -18.0 <= s_rel_gps <= 1.5:
      if not self._app_edge_s_hist or (s_rel_gps - self._app_edge_s_hist[-1]) >= 0.4:
        self._app_edge_s_hist.append(float(s_rel_gps))
        self._app_edge_delta_hist.append(float(edge_open))
        if len(self._app_edge_s_hist) > 48:
          self._app_edge_s_hist.pop(0)
          self._app_edge_delta_hist.pop(0)
    if (not used_vis) and len(self._app_edge_s_hist) >= 4 and len(turn.approach_edge_s) >= 5:
      edge_shift, _ = match_edge_opening_profile(
        self._app_edge_s_hist, self._app_edge_delta_hist,
        turn.approach_edge_s, turn.approach_edge_delta,
        max_shift_m=cfg.max_lon_bias_m,
      )
      if edge_shift is not None:
        step = _clamp(0.06 * (edge_shift - self._lon_bias_m), -0.25, 0.25)
        self._lon_bias_m = _clamp(self._lon_bias_m + step, -cfg.max_lon_bias_m, cfg.max_lon_bias_m)

    # Combine perpendicular lateral (+right) and parallel longitudinal (+ahead) drifts into ENU shift
    self._shift_e = self._lat_bias_m * math.cos(in_rad) + self._lon_bias_m * math.sin(in_rad)
    self._shift_n = -self._lat_bias_m * math.sin(in_rad) + self._lon_bias_m * math.cos(in_rad)

  def _maybe_refine_and_save_route(self, turn: RecordedTurn, samples: list[dict[str, Any]]) -> None:
    if self.route is None:
      return
    refined_turn = refine_turn_from_pass(turn, samples)
    if refined_turn is None:
      return

    turns_list = list(self.route.turns)
    if not (0 <= turn.turn_id < len(turns_list)):
      return
    turns_list[turn.turn_id] = refined_turn
    max_passes = max(self.route.cal_passes + 1, max(t.cal_passes for t in turns_list))
    updated_route = replace(self.route, turns=tuple(turns_list), cal_passes=min(max_passes, 999))

    # Multi-turn SE(2) perpendicular-leg pose graph update when >= 2 turns have clean odometry in this drive
    if len(self._pass_anchor_records) >= 2:
      rec_items = sorted(self._pass_anchor_records.items())
      leg_lat: dict[int, tuple[float, float]] = {}
      odom_edges: dict[tuple[int, int], tuple[float, float, float]] = {}
      for idx_k, (tid_a, (oe_a, on_a, lb_a, ha_a)) in enumerate(rec_items):
        leg_lat[tid_a] = (0.0, max(0.35, min(1.5, ha_a)))
        if idx_k + 1 < len(rec_items):
          tid_b, (oe_b, on_b, _, _) = rec_items[idx_k + 1]
          ta = updated_route.turns[tid_a]
          tb = updated_route.turns[tid_b]
          map_de, map_dn = latlon_to_enu(tb.anchor_lat, tb.anchor_lon, ta.anchor_lat, ta.anchor_lon)
          if math.hypot(map_de, map_dn) <= 600.0:
            err_e = (oe_b - oe_a) - map_de
            err_n = (on_b - on_a) - map_dn
            if math.hypot(err_e, err_n) <= 4.0:
              w_edge = 1.0 / float(min(updated_route.cal_passes, 8))
              odom_edges[(tid_a, tid_b)] = (w_edge * err_e, w_edge * err_n, 0.55)
      if odom_edges:
        updated_route = calibrate_route_se2_graph(updated_route, leg_lat_obs=leg_lat, inter_turn_odom_deltas=odom_edges)

    self.route = updated_route

    def _persist() -> None:
      with self._cal_save_lock:
        try:
          save_route_atomic(updated_route, self.routes_dir)
          st = load_replay_state(self.state_path)
          st["save_seq"] = int(st.get("save_seq", 0)) + 1
          save_replay_state(st, self.state_path)
        except Exception:
          pass

    if self._async_io:
      threading.Thread(target=_persist, daemon=True, name="RouteReplayCalSave").start()
    else:
      _persist()

  def _apply_curb_guard(self, obs: RouteReplayObservation, turn: RecordedTurn, cmd_curv: float) -> float:
    cfg = self.cfg
    if turn.side == 1 and obs.right_road_edge_std <= cfg.curb_guard_max_std_m:
      if obs.right_road_edge_y5 < cfg.curb_guard_min_margin_m:
        pen = cfg.curb_guard_min_margin_m - obs.right_road_edge_y5
        cmd_curv -= cfg.curb_guard_gain * pen
    elif turn.side == -1 and obs.left_road_edge_std <= cfg.curb_guard_max_std_m:
      if (-obs.left_road_edge_y5) < cfg.curb_guard_min_margin_m:
        pen = cfg.curb_guard_min_margin_m + obs.left_road_edge_y5
        cmd_curv += cfg.curb_guard_gain * pen
    return cmd_curv

  def _prune_bank_cooldowns(self, rear_lat: float, rear_lon: float) -> set[str]:
    for uid in list(self._completed_bank_uids):
      alat, alon, done_t = self._completed_bank_uids[uid]
      de, dn = latlon_to_enu(rear_lat, rear_lon, alat, alon)
      dist = math.hypot(de, dn)
      if dist > 40.0 or (dist > 25.0 and (self._sim_t - done_t) >= 15.0):
        del self._completed_bank_uids[uid]
    for uid in list(self._yielded_bank_uids):
      alat, alon = self._yielded_bank_uids[uid]
      de, dn = latlon_to_enu(rear_lat, rear_lon, alat, alon)
      if math.hypot(de, dn) > 25.0:
        del self._yielded_bank_uids[uid]
    return set(self._completed_bank_uids) | set(self._yielded_bank_uids)

  def _refresh_bank_slots(self, obs: RouteReplayObservation) -> None:
    need_query = (self._sim_t - self._last_bank_query_t) >= 0.20
    if not need_query and self._last_bank_query_ll is not None:
      de, dn = latlon_to_enu(obs.rear_lat, obs.rear_lon, self._last_bank_query_ll[0], self._last_bank_query_ll[1])
      if math.hypot(de, dn) >= 2.0:
        need_query = True
    elif self._last_bank_query_ll is None:
      need_query = True

    cur_gen = int(self.turn_bank.cached_stats().get("generation", 0))
    if cur_gen != self._last_bank_gen:
      self._last_bank_gen = cur_gen
      need_query = True

    if need_query:
      excl = self._prune_bank_cooldowns(obs.rear_lat, obs.rear_lon)
      slot_r, slot_l, missing = self.turn_bank.query_upcoming_turns_cached(
        obs.rear_lat, obs.rear_lon, obs.heading_deg,
        max_lookahead_m=45.0, min_lookahead_m=-4.5, max_lat_corridor_m=6.5, max_hdg_err_deg=30.0,
        exclude_uids=excl,
      )
      if missing:
        self.harvester.request_prefetch(missing)
        if not self.harvester.async_io:
          slot_r, slot_l, _ = self.turn_bank.query_upcoming_turns_cached(
            obs.rear_lat, obs.rear_lon, obs.heading_deg,
            max_lookahead_m=45.0, min_lookahead_m=-4.5, max_lat_corridor_m=6.5, max_hdg_err_deg=30.0,
            exclude_uids=excl,
          )
      self._slot_right, self._slot_left = slot_r, slot_l
      self._last_bank_query_t = self._sim_t
      self._last_bank_query_ll = (obs.rear_lat, obs.rear_lon)

  def _live_slot_metrics(self, slot: tuple[BankTurn, float, float] | None, obs: RouteReplayObservation) -> tuple[BankTurn, float, float] | None:
    if slot is None:
      return None
    turn = slot[0]
    ego_e, ego_n = latlon_to_enu(obs.rear_lat, obs.rear_lon, turn.anchor_lat, turn.anchor_lon)
    in_rad = math.radians(turn.in_heading_deg)
    dist_to_entry = -(ego_e * math.sin(in_rad) + ego_n * math.cos(in_rad))
    lat_rel = ego_e * math.cos(in_rad) - ego_n * math.sin(in_rad)
    if dist_to_entry < -5.5 or dist_to_entry > 48.0 or abs(lat_rel) > 8.0:
      return None
    return (turn, dist_to_entry, lat_rel)

  def step(self, obs: RouteReplayObservation) -> RouteReplayCommand:
    self._sim_t += max(0.0, obs.dt)
    self._poll_harvester_toast()
    cmd = self._step_inner(obs)
    if self.auto_learn and not self.recorder.active:
      self.harvester.step(
        dt=obs.dt,
        rear_lat=obs.rear_lat,
        rear_lon=obs.rear_lon,
        heading_deg=obs.heading_deg,
        pose_valid=obs.pose_valid,
        hacc_m=obs.hacc_m,
        v_ego=obs.v_ego,
        yaw_rate_rad_s=obs.yaw_rate_rad_s,
        current_curvature=obs.current_curvature,
        lat_active=obs.lat_active,
        replay_actuating=cmd.override_active,
        driver_override=obs.driver_override,
        lane_y0_m=obs.lane_y0_m,
        left_edge_y5=obs.left_road_edge_y5,
        right_edge_y5=obs.right_road_edge_y5,
        left_edge_std=obs.left_road_edge_std,
        right_edge_std=obs.right_road_edge_std,
        left_edge_open_delta=obs.left_road_edge_open_delta,
        right_edge_open_delta=obs.right_road_edge_open_delta,
        vision_fp=obs.vision_fp,
        imu_yaw_rad=obs.imu_yaw_rad,
        now=self._sim_t,
      )
      self._poll_harvester_toast()
      toast_now = self._active_toast()
      if toast_now != cmd.toast:
        cmd = replace(cmd, toast=toast_now)
    return cmd

  def _step_inner(self, obs: RouteReplayObservation) -> RouteReplayCommand:
    cfg = self.cfg
    mc = obs.model_curvature

    # 1. Recording mode takes priority (strictly passive: never actuates)
    if self.recorder.active:
      self.phase = RouteReplayPhase.RECORDING
      self.recorder.step(
        obs.dt, obs.rear_lat, obs.rear_lon, obs.heading_deg, obs.pose_valid,
        obs.hacc_m, obs.v_ego, obs.yaw_rate_rad_s, obs.current_curvature,
        lane_y0_m=obs.lane_y0_m, left_edge_y5=obs.left_road_edge_y5,
        right_edge_y5=obs.right_road_edge_y5, left_edge_std=obs.left_road_edge_std,
        right_edge_std=obs.right_road_edge_std,
        left_edge_open_delta=obs.left_road_edge_open_delta,
        right_edge_open_delta=obs.right_road_edge_open_delta,
        vision_fp=obs.vision_fp,
        imu_yaw_rad=obs.imu_yaw_rad,
      )
      return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="recording")

    # 2. Off mode or missing route/GPS
    if obs.mode == "off" or self.mode == "off":
      self.phase = RouteReplayPhase.OFF
      self._active_turn = None
      self._reset_turn_tracking()
      return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="off")

    is_shadow = (obs.mode == "shadow")
    in_bank_mode = (self.source_mode == "bank")
    if (not in_bank_mode and self.route is None) or not obs.pose_valid or obs.hacc_m > cfg.max_gps_hacc_m:
      if self.phase != RouteReplayPhase.TRACKING:
        self.phase = RouteReplayPhase.OFF_ROUTE
        self._active_turn = None
        return self._cmd(
          obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc,
          reason="no_route" if (not in_bank_mode and self.route is None) else "weak_gps",
        )

    # Maintain continuous inter-turn SE(2) odometry for multi-leg pose-graph map calibration
    if obs.pose_valid:
      if not self._cont_odom_init:
        self._cont_odom_e = 0.0
        self._cont_odom_n = 0.0
        self._cont_odom_hdg = math.radians(obs.heading_deg)
        self._cont_odom_init = True
      elif 0.0 < obs.dt <= 0.1 and math.isfinite(obs.v_ego) and math.isfinite(obs.yaw_rate_rad_s):
        mid_o = self._cont_odom_hdg + 0.5 * obs.yaw_rate_rad_s * obs.dt
        self._cont_odom_e += obs.v_ego * obs.dt * math.sin(mid_o)
        self._cont_odom_n += obs.v_ego * obs.dt * math.cos(mid_o)
        self._cont_odom_hdg = (self._cont_odom_hdg + obs.yaw_rate_rad_s * obs.dt) % (2.0 * math.pi)
        if abs(obs.current_curvature) <= 0.015 and obs.v_ego >= 2.0 and obs.gps_fused:
          g_hdg = math.radians(obs.heading_deg)
          self._cont_odom_hdg = (self._cont_odom_hdg + 0.05 * wrap_rad(g_hdg - self._cont_odom_hdg)) % (2.0 * math.pi)

    # 3. Hold YIELDED until wheel unwinds <= 35 deg and car leaves yielded corner
    if self.phase == RouteReplayPhase.YIELDED:
      if abs(obs.steering_angle_deg) > cfg.release_angle_deg or obs.left_blinker or obs.right_blinker:
        return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="yield_unwind")
      self.phase = RouteReplayPhase.FOLLOWING_ROUTE

    # 4. DONE cooldown until past exit window
    if self.phase == RouteReplayPhase.DONE:
      if not in_bank_mode and self.route is not None:
        m = self.route.match_pose(obs.rear_lat, obs.rear_lon, obs.heading_deg, prev_idx=self._route_idx,
                                  max_dist_m=cfg.max_route_dist_m, max_hdg_deg=cfg.max_route_hdg_deg)
        if m is not None:
          self._route_idx = m[0]
      self._active_turn = None
      self._reset_turn_tracking()
      self.phase = RouteReplayPhase.FOLLOWING_ROUTE

    # 5. Active TRACKING (Pure SE(2) IMU + wheel-distance lock, camera-verified straight exit)
    if self.phase == RouteReplayPhase.TRACKING and self._active_turn is not None:
      turn = self._active_turn
      side_enum = RouteReplaySide.RIGHT if turn.side == 1 else RouteReplaySide.LEFT
      # Never inject Desire into modeld during Replay TRACKING (keep modelV2 lane-keeping ready for exit)
      desire_dir = TurnDirection.none

      # Safety aborts (fail closed even in non-shadow modes)
      if not is_shadow:
        if isinstance(turn, BankTurn) and turn.trust_state != "ready":
          return self._yield_turn(obs, "shadow_only")
        if obs.driver_override:
          return self._yield_turn(obs, "driver_override")
        if (turn.side == 1 and obs.right_blindspot) or (turn.side == -1 and obs.left_blindspot):
          return self._yield_turn(obs, "blindspot_abort")
        if obs.v_ego > cfg.v_track_abort_ms:
          return self._yield_turn(obs, "speed_exceeded")
        if not obs.lat_ready:
          return self._yield_turn(obs, "mads_inactive")

      self._tracking_time_s += obs.dt
      if self._tracking_time_s > cfg.max_tracking_time_s:
        return self._yield_turn(obs, "timeout")

      self._total_yaw_deg += math.degrees(obs.yaw_rate_rad_s) * obs.dt

      # Propagate local SE(2) state via midpoint integration in turn ENU frame + EKF yaw anchor
      if 0.0 < obs.dt <= 0.1:
        mid_hdg = self._track_hdg_rad + 0.5 * obs.yaw_rate_rad_s * obs.dt
        self._track_e += obs.v_ego * obs.dt * math.sin(mid_hdg)
        self._track_n += obs.v_ego * obs.dt * math.cos(mid_hdg)
        self._track_hdg_rad = (self._track_hdg_rad + obs.yaw_rate_rad_s * obs.dt) % (2.0 * math.pi)
        if obs.imu_yaw_rad is not None and math.isfinite(obs.imu_yaw_rad):
          if self._prev_imu_yaw_rad is None:
            self._prev_imu_yaw_rad = obs.imu_yaw_rad
            self._imu_yaw_reject_ticks = 0
          else:
            dyaw = wrap_rad(obs.imu_yaw_rad - self._prev_imu_yaw_rad)
            if abs(dyaw) <= math.radians(8.0):
              self._prev_imu_yaw_rad = obs.imu_yaw_rad
              self._imu_yaw_reject_ticks = 0
              if abs(dyaw) > 1e-6:
                self._imu_yaw_accum_rad += dyaw
                hdg_ekf = (self._track_hdg_entry_rad + self._imu_yaw_accum_rad) % (2.0 * math.pi)
                err = wrap_rad(hdg_ekf - self._track_hdg_rad)
                if abs(err) <= math.radians(8.0):
                  self._track_hdg_rad = (self._track_hdg_rad + 0.5 * err) % (2.0 * math.pi)
            else:
              self._imu_yaw_reject_ticks += 1
              if self._imu_yaw_reject_ticks >= 5:
                self._prev_imu_yaw_rad = obs.imu_yaw_rad
                self._imu_yaw_reject_ticks = 0

      # Record raw GNSS offset for multi-pass calibration; only pull SE(2) if gnss_corr_gain > 0
      ge_raw = 0.0
      gn_raw = 0.0
      if obs.pose_valid:
        ge_raw, gn_raw = latlon_to_enu(obs.rear_lat, obs.rear_lon, turn.anchor_lat, turn.anchor_lon)
        if cfg.gnss_corr_gain > 0.0 and obs.gps_fused and obs.hacc_m <= cfg.max_gnss_corr_hacc_m:
          ge_adj, gn_adj = ge_raw - self._shift_e, gn_raw - self._shift_n
          err_dist = math.hypot(ge_adj - self._track_e, gn_adj - self._track_n)
          if err_dist <= cfg.max_gnss_corr_jump_m:
            k = _clamp(cfg.gnss_corr_gain * obs.dt, 0.0, 0.1)
            self._track_e += k * (ge_adj - self._track_e)
            self._track_n += k * (gn_adj - self._track_n)
            g_hdg = math.radians(obs.heading_deg)
            hdg_diff = wrap_rad(g_hdg - self._track_hdg_rad)
            if obs.v_ego >= 1.5 and abs(hdg_diff) <= math.radians(15.0):
              dh = k * hdg_diff
              self._track_hdg_rad = (self._track_hdg_rad + dh) % (2.0 * math.pi)
              self._track_hdg_entry_rad = (self._track_hdg_entry_rad + dh) % (2.0 * math.pi)
        elif cfg.gnss_hdg_corr_gain > 0.0 and obs.gps_fused and obs.hacc_m <= cfg.max_gnss_corr_hacc_m and obs.v_ego >= 1.5:
          g_hdg = math.radians(obs.heading_deg)
          hdg_diff = wrap_rad(g_hdg - self._track_hdg_rad)
          if abs(hdg_diff) <= math.radians(15.0):
            k_h = _clamp(cfg.gnss_hdg_corr_gain * obs.dt, 0.0, 0.08)
            dh = k_h * hdg_diff
            self._track_hdg_rad = (self._track_hdg_rad + dh) % (2.0 * math.pi)
            self._track_hdg_entry_rad = (self._track_hdg_entry_rad + dh) % (2.0 * math.pi)

      idx = turn.closest_index(self._track_e, self._track_n, start_idx=self._path_idx, window=90)
      self._path_idx = idx
      s_ego = turn.pts_s[idx]
      if idx == len(turn.pts_s) - 1:
        th_end = turn.pts_theta_rad[-1]
        ext_s = (self._track_e - turn.pts_e[-1]) * math.sin(th_end) + (self._track_n - turn.pts_n[-1]) * math.cos(th_end)
        if ext_s > 0.0:
          s_ego = turn.pts_s[-1] + ext_s

      ref_e, ref_n = turn.pts_e[idx], turn.pts_n[idx]
      ref_th = turn.pts_theta_rad[idx]
      cte_m = (self._track_e - ref_e) * math.cos(ref_th) - (self._track_n - ref_n) * math.sin(ref_th)
      hdg_err_rad = wrap_rad(ref_th - self._track_hdg_rad)

      if obs.pose_valid and (self._tracking_time_s - self._pass_last_track_t) >= 0.20 and len(self._pass_buf) < 300:
        self._pass_last_track_t = self._tracking_time_s
        self._pass_buf.append({
          "phase": "TRACKING",
          "heading_deg": obs.heading_deg,
          "hacc_m": obs.hacc_m,
          "track_err_e": ge_raw - ref_e,
          "track_err_n": gn_raw - ref_n,
        })

      if abs(cte_m) > cfg.max_offpath_m:
        return self._yield_turn(obs, "off_path_abort")

      self._hud_pts_s += obs.dt
      if not self._last_hud_pts or self._hud_pts_s >= cfg.hud_update_period_s:
        hud_pts = tuple(turn.to_ego_points(
          self._track_e, self._track_n, self._track_hdg_rad,
          start_idx=idx, camera_fwd_offset_m=cfg.gps_to_rear_axle_m,
        ))
        self._last_hud_pts = hud_pts
        self._hud_pts_s = 0.0
      else:
        hud_pts = self._last_hud_pts

      # Standstill hold during corner wait (e.g., yielding to oncoming traffic)
      if obs.v_ego < cfg.v_standstill_ms:
        hold_c = _clamp(self._last_cmd_curv, -cfg.max_kappa_left, cfg.max_kappa_right)
        return self._cmd(
          obs,
          override_active=not is_shadow,
          hold_blinker_lat=not is_shadow,
          desired_curvature=mc if is_shadow else hold_c,
          reason="replay_shadow_stop" if is_shadow else "replay_hold_stop",
          side=side_enum, desire_dir=desire_dir, turn_id=turn.turn_id,
          cte_m=cte_m, hud_pts=hud_pts,
        )

      # Camera-verified straight exit handoff gate -> smooth cosine blend -> DONE
      exit_hdg_err = abs(math.degrees(hdg_err_rad))
      past_min_exit = s_ego >= turn.s_exit_local + cfg.exit_min_dist_m
      past_max_exit = s_ego >= turn.s_exit_local + cfg.exit_max_dist_m
      physically_straight = (
        past_min_exit
        and exit_hdg_err <= cfg.exit_aligned_hdg_deg
        and abs(obs.steering_angle_deg) <= cfg.exit_unwound_angle_deg
      )
      model_straight = obs.model_valid and abs(mc) <= cfg.exit_model_max_kappa

      immediate_cap_done = False
      if not self._exit_blend_active:
        if physically_straight and model_straight:
          self._exit_model_ready_s += obs.dt
        else:
          self._exit_model_ready_s = 0.0

        if self._exit_model_ready_s >= cfg.exit_model_ready_s:
          self._exit_blend_active = True
          self._exit_blend_forced = False
          self._exit_blend_elapsed_s = 0.0
        elif past_max_exit:
          if model_straight:
            self._exit_blend_active = True
            self._exit_blend_forced = True
            self._exit_blend_elapsed_s = 0.0
          else:
            immediate_cap_done = True
      else:
        if (not self._exit_blend_forced) and (not past_max_exit) and (
            (not obs.model_valid) or abs(mc) > 2.0 * cfg.exit_model_max_kappa):
          self._exit_blend_active = False
          self._exit_blend_elapsed_s = 0.0
          self._exit_model_ready_s = 0.0
        elif past_max_exit and (not model_straight):
          immediate_cap_done = True
        else:
          self._exit_blend_elapsed_s += obs.dt

      if immediate_cap_done or (self._exit_blend_active and (is_shadow or self._exit_blend_elapsed_s >= cfg.exit_handoff_blend_s)):
        if isinstance(turn, BankTurn):
          self._completed_bank_uids[turn.turn_uid] = (turn.anchor_lat, turn.anchor_lon, self._sim_t)
          # Clean autonomous replay refines anchor/baselines/vision ONLY when auto_learn is enabled; shadow is harvested by PassiveTurnHarvester
          if not is_shadow and self.auto_learn and abs(cte_m) <= 2.2 and obs.hacc_m <= 2.5:
            uid_done = turn.turn_uid
            samples_copy = list(self._pass_buf)
            auto_cal_flag = self.auto_calibrate
            self.harvester._submit(
              lambda: self.turn_bank.refine_from_clean_replay(uid_done, samples_copy, auto_calibrate=auto_cal_flag)
            )
        else:
          if self._entry_odom_snapshot is not None:
            self._pass_anchor_records[turn.turn_id] = self._entry_odom_snapshot
          if self.auto_calibrate and abs(cte_m) <= 2.2 and obs.hacc_m <= 2.5:
            self._maybe_refine_and_save_route(turn, list(self._pass_buf))
          self._completed_turn_ids.add(turn.turn_id)
          self._completed_at_s[turn.turn_id] = turn.s_route_exit
        self._yielded_turn_id = -1
        self.phase = RouteReplayPhase.DONE
        return self._cmd(
          obs, override_active=False, hold_blinker_lat=not is_shadow,
          desired_curvature=mc, reason="replay_exit_cap" if immediate_cap_done else "replay_turn_done",
          side=side_enum, desire_dir=TurnDirection.none, turn_id=turn.turn_id,
          cte_m=cte_m, hud_pts=(),
        )

      # Feedforward + Pure-Pursuit + Stanley controller (with smooth entry blend)
      s_into = max(0.0, s_ego - turn.s_entry_local)
      ld = _clamp(cfg.pp_min_lookahead_m + cfg.pp_lookahead_gain_s * obs.v_ego,
                  cfg.pp_min_lookahead_m, cfg.pp_max_lookahead_m)
      ff_w = cfg.ff_weight
      t_entry = _clamp(s_into / max(cfg.entry_pp_blend_m, 0.1), 0.0, 1.0)
      if s_into < cfg.entry_pp_blend_m:
        ff_w = cfg.entry_ff_weight * (1.0 - t_entry) + cfg.ff_weight * t_entry

      la_e, la_n, _, _, _ = turn.point_at_s(s_ego + ld)
      sh, ch = math.sin(self._track_hdg_rad), math.cos(self._track_hdg_rad)
      dx_fwd = (la_e - self._track_e) * sh + (la_n - self._track_n) * ch
      dy_right = (la_e - self._track_e) * ch - (la_n - self._track_n) * sh
      l2 = dx_fwd * dx_fwd + dy_right * dy_right
      kappa_pp = (2.0 * dy_right / l2) if l2 > 0.25 else 0.0

      _, _, _, kappa_ff_raw, _ = turn.point_at_s(s_ego + cfg.ff_preview_m)
      kappa_ff = kappa_ff_raw / max(cfg.steer_gain_ff_comp, 0.5)

      kappa_raw = (
        ff_w * kappa_ff
        + (1.0 - ff_w) * kappa_pp
        + cfg.stanley_k_theta * math.sin(hdg_err_rad)
        - cfg.stanley_k_cte * cte_m
      )
      if s_into < cfg.entry_pp_blend_m:
        fb_limit = cfg.entry_fb_cap * (1.0 - t_entry) + 0.12 * t_entry
        kappa_raw = kappa_ff + _clamp(kappa_raw - kappa_ff, -fb_limit, fb_limit)

      # Gated cosine exit blend back to live modelV2 only once exit readiness gate passes
      if self._exit_blend_active:
        u = _clamp(self._exit_blend_elapsed_s / max(cfg.exit_handoff_blend_s, 1e-3), 0.0, 1.0)
        blend = 0.5 * (1.0 - math.cos(math.pi * u))
        target_exit_k = _clamp(mc, -cfg.exit_model_max_kappa, cfg.exit_model_max_kappa) if obs.model_valid else 0.0
        kappa_raw = (1.0 - blend) * kappa_raw + blend * target_exit_k

      k_max = cfg.max_kappa_right if turn.side == 1 else cfg.max_kappa_left
      v_eff = max(obs.v_ego, 1.5)
      k_bound = min(k_max, cfg.max_lat_accel_ms2 / (v_eff * v_eff))
      kappa_bounded = self._apply_curb_guard(obs, turn, _clamp(kappa_raw, -k_bound, k_bound))

      s_val = float(turn.side)
      unwinding = (s_val * kappa_bounded) < (s_val * self._last_cmd_curv)
      slew = cfg.unwind_slew_rate if unwinding else cfg.entry_slew_rate
      max_delta = max(slew, 1e-3) * obs.dt
      cmd_curv = self._last_cmd_curv + _clamp(kappa_bounded - self._last_cmd_curv, -max_delta, max_delta)
      self._last_cmd_curv = cmd_curv

      side_tag = "r" if turn.side == 1 else "l"
      reason_str = "replay_exit_blend" if (self._exit_blend_active and not is_shadow) else f"replay_{obs.mode}_{side_tag}"
      return self._cmd(
        obs,
        override_active=not is_shadow,
        hold_blinker_lat=not is_shadow,
        desired_curvature=mc if is_shadow else cmd_curv,
        reason=reason_str,
        side=side_enum,
        desire_dir=desire_dir,
        turn_id=turn.turn_id,
        cte_m=cte_m,
        hud_pts=hud_pts,
      )

    # 6. Dual-slot Turn Bank street lookup OR legacy single-route localization
    avail_r_m: float | None = None
    avail_l_m: float | None = None
    upcoming: RecordedTurn | BankTurn | None = None
    s_rel_gps = 0.0
    r_cte = 0.0
    bank_auto_allowed = False
    active_shadow_only = False

    if in_bank_mode:
      self._refresh_bank_slots(obs)
      slot_r = self._live_slot_metrics(self._slot_right, obs)
      slot_l = self._live_slot_metrics(self._slot_left, obs)
      avail_r_m = max(0.0, slot_r[1]) if slot_r is not None else None
      avail_l_m = max(0.0, slot_l[1]) if slot_l is not None else None

      if slot_r is None and slot_l is None:
        self.phase = RouteReplayPhase.FOLLOWING_ROUTE
        self._active_turn = None
        self._reset_turn_tracking()
        return self._cmd(
          obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc,
          reason="bank_scanning",
        )

      right_sig = obs.right_blinker and not obs.left_blinker
      left_sig = obs.left_blinker and not obs.right_blinker
      any_blinker = bool(obs.left_blinker or obs.right_blinker)
      chosen_slot: tuple[BankTurn, float, float] | None = None
      if right_sig:
        chosen_slot = slot_r
      elif left_sig:
        chosen_slot = slot_l
      elif not any_blinker:
        # Unblinkered preview (prefer ready over shadow_only) + strict auto-mode eligibility check
        r_ready = slot_r is not None and slot_r[0].trust_state == "ready"
        l_ready = slot_l is not None and slot_l[0].trust_state == "ready"
        if r_ready and not l_ready:
          chosen_slot = slot_r
        elif l_ready and not r_ready:
          chosen_slot = slot_l
        elif slot_r is not None and (slot_l is None or slot_r[1] <= slot_l[1]):
          chosen_slot = slot_r
        else:
          chosen_slot = slot_l
        if obs.mode == "auto" and (r_ready != l_ready) and chosen_slot is not None:
          if chosen_slot[0].trust_state == "ready" and chosen_slot[0].clean_passes >= 2:
            bank_auto_allowed = True

      if chosen_slot is None:
        # Directional blinker active for a side with no saved turn (or hazard lights active) -> never steer opposite!
        self.phase = RouteReplayPhase.FOLLOWING_ROUTE
        self._active_turn = None
        self._reset_turn_tracking()
        return self._cmd(
          obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc,
          reason="bank_blinker_no_turn",
          avail_right_m=avail_r_m, avail_left_m=avail_l_m,
        )

      upcoming, raw_dist, r_cte = chosen_slot
      s_rel_gps = -raw_dist
      active_shadow_only = (upcoming.trust_state != "ready")
    else:
      assert self.route is not None
      match = self.route.match_pose(
        obs.rear_lat, obs.rear_lon, obs.heading_deg,
        prev_idx=self._route_idx,
        max_dist_m=cfg.max_route_dist_m,
        max_hdg_deg=cfg.max_route_hdg_deg,
        allow_global_fallback=(self._route_idx is None or self._off_route_ticks >= 200),
      )
      if match is None:
        self._off_route_ticks += 1
        self.phase = RouteReplayPhase.OFF_ROUTE
        self._active_turn = None
        self._reset_turn_tracking()
        return self._cmd(obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc, reason="off_route")

      self._off_route_ticks = 0
      r_idx, s_route, _, r_cte = match
      self._route_idx = r_idx
      if self._yielded_turn_id >= 0:
        yt = next((t for t in self.route.turns if t.turn_id == self._yielded_turn_id), None)
        if yt is None or s_route > yt.s_route_exit + 20.0 or s_route < yt.s_route_start - 15.0:
          self._yielded_turn_id = -1

      upcoming = self._find_upcoming_turn(s_route, obs.heading_deg)
      if upcoming is None:
        self.phase = RouteReplayPhase.FOLLOWING_ROUTE
        self._active_turn = None
        self._reset_turn_tracking()
        return self._cmd(
          obs, override_active=False, hold_blinker_lat=False, desired_curvature=mc,
          reason="following_route", cte_m=r_cte,
        )
      s_rel_gps = s_route - upcoming.s_route_entry

    # 7. APPROACHING a turn: calibrate 2D camera+GPS bias, NEVER inject Desire early
    same_active = False
    if self._active_turn is not None:
      if isinstance(self._active_turn, BankTurn) and isinstance(upcoming, BankTurn):
        same_active = (self._active_turn is upcoming)
      elif not isinstance(self._active_turn, BankTurn) and not isinstance(upcoming, BankTurn):
        same_active = (self._active_turn.turn_id == upcoming.turn_id)
    if not same_active:
      self._active_turn = upcoming
      self._reset_turn_tracking()
    turn = upcoming
    self.phase = RouteReplayPhase.APPROACH
    side_enum = RouteReplaySide.RIGHT if turn.side == 1 else RouteReplaySide.LEFT

    ego_e, ego_n = latlon_to_enu(obs.rear_lat, obs.rear_lon, turn.anchor_lat, turn.anchor_lon)
    if -32.0 <= s_rel_gps <= 0.5:
      self._update_approach_bias(obs, turn, ego_e, ego_n, s_rel_gps)

    dist_to_entry = (-s_rel_gps) + self._lon_bias_m

    shifted_e = ego_e - self._shift_e
    shifted_n = ego_n - self._shift_n
    idx_loc = turn.closest_index(shifted_e, shifted_n, start_idx=self._path_idx, window=90)
    self._path_idx = idx_loc

    # Buffer decimated approach samples for multi-pass refinement
    if obs.pose_valid and (s_rel_gps - self._pass_last_sample_s) >= 0.45 and len(self._pass_buf) < 160:
      self._pass_last_sample_s = s_rel_gps
      side_edge_y5 = obs.right_road_edge_y5 if turn.side == 1 else obs.left_road_edge_y5
      side_edge_std = obs.right_road_edge_std if turn.side == 1 else obs.left_road_edge_std
      self._pass_buf.append({
        "phase": "APPROACH",
        "ego_e": ego_e,
        "ego_n": ego_n,
        "shift_e": self._shift_e,
        "shift_n": self._shift_n,
        "s_rel_cal": s_rel_gps - self._lon_bias_m,
        "heading_deg": obs.heading_deg,
        "hacc_m": obs.hacc_m,
        "lane_y0_m": obs.lane_y0_m,
        "edge_side_y5_m": side_edge_y5,
        "edge_std": side_edge_std,
        "vis_fp": obs.vision_fp,
      })

    bsm = obs.right_blindspot if turn.side == 1 else obs.left_blindspot
    desire_dir = TurnDirection.none

    self._hud_pts_s += obs.dt
    if not self._last_hud_pts or self._hud_pts_s >= cfg.hud_update_period_s:
      hud_pts = tuple(turn.to_ego_points(
        ego_e, ego_n, math.radians(obs.heading_deg),
        start_idx=idx_loc, camera_fwd_offset_m=cfg.gps_to_rear_axle_m,
        shift_e=self._shift_e, shift_n=self._shift_n,
      ))
      self._last_hud_pts = hud_pts
      self._hud_pts_s = 0.0
    else:
      hud_pts = self._last_hud_pts

    # Mode-specific blinker confirmation gate (with strict bank auto & shadow_only guards)
    blinker_ok = (turn.side == 1 and obs.right_blinker and not obs.left_blinker) or (
      turn.side == -1 and obs.left_blinker and not obs.right_blinker
    )
    if active_shadow_only:
      trigger_ok = is_shadow
    elif in_bank_mode:
      trigger_ok = is_shadow or blinker_ok or (obs.mode == "auto" and bank_auto_allowed)
    else:
      trigger_ok = (obs.mode in ("auto", "shadow")) or (obs.mode == "blinker" and blinker_ok)

    at_entry = dist_to_entry <= cfg.entry_lead_m
    speed_ok = obs.v_ego <= cfg.v_track_entry_max_ms and obs.v_ego >= cfg.v_standstill_ms

    if at_entry and trigger_ok and not bsm and speed_ok and (is_shadow or (obs.lat_ready and not obs.driver_override)):
      self.phase = RouteReplayPhase.TRACKING
      self._track_e = shifted_e
      self._track_n = shifted_n
      self._track_hdg_rad = math.radians(obs.heading_deg)
      self._track_hdg_entry_rad = self._track_hdg_rad
      self._prev_imu_yaw_rad = obs.imu_yaw_rad if (obs.imu_yaw_rad is not None and math.isfinite(obs.imu_yaw_rad)) else None
      self._imu_yaw_accum_rad = 0.0
      self._imu_yaw_reject_ticks = 0
      self._exit_model_ready_s = 0.0
      self._exit_blend_active = False
      self._exit_blend_forced = False
      self._exit_blend_elapsed_s = 0.0
      self._tracking_time_s = 0.0
      self._total_yaw_deg = 0.0
      self._last_cmd_curv = obs.current_curvature
      self._pass_last_track_t = -math.inf
      if obs.pose_valid:
        self._entry_odom_snapshot = (self._cont_odom_e, self._cont_odom_n, self._lat_bias_m, obs.hacc_m)
      side_tag = "r" if turn.side == 1 else "l"
      return self._cmd(
        obs,
        override_active=(not is_shadow and not active_shadow_only),
        hold_blinker_lat=(not is_shadow and not active_shadow_only),
        desired_curvature=mc if (is_shadow or active_shadow_only) else obs.current_curvature,
        reason=f"enter_{obs.mode}_{side_tag}",
        side=side_enum,
        desire_dir=TurnDirection.none,
        turn_id=turn.turn_id,
        dist_to_entry_m=0.0,
        cte_m=0.0,
        hud_pts=hud_pts,
        avail_right_m=avail_r_m,
        avail_left_m=avail_l_m,
        active_shadow_only=active_shadow_only,
      )

    # Still in APPROACH: hold blinker lat pause off in blinker/auto mode only when blinker is confirmed on a ready turn
    hold_lat = (
      (not is_shadow)
      and (not active_shadow_only)
      and (obs.mode in ("blinker", "auto"))
      and blinker_ok
      and (obs.v_ego <= cfg.v_approach_max_ms)
    )
    side_tag = "r" if turn.side == 1 else "l"
    show_ribbon = (not in_bank_mode) or is_shadow or blinker_ok or bank_auto_allowed
    return self._cmd(
      obs,
      override_active=False,
      hold_blinker_lat=hold_lat,
      desired_curvature=mc,
      reason=f"approach_{side_tag}",
      side=side_enum,
      desire_dir=desire_dir,
      turn_id=turn.turn_id,
      dist_to_entry_m=max(0.0, dist_to_entry),
      cte_m=r_cte,
      hud_pts=hud_pts if show_ribbon else (),
      avail_right_m=avail_r_m,
      avail_left_m=avail_l_m,
      active_shadow_only=active_shadow_only,
    )
