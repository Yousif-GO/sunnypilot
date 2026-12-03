"""Repeated-Route Per-Intersection Calibration Store & Passive Recorder (Map-Based Turns v2).

Automatically calibrates each visited intersection from clean human or assisted drives:
  - Persists to `/data/media/0/osm/intersection_calibrations.json` (atomic daemon-thread writes,
    zero blocking I/O on the 100 Hz control loop).
  - Keyed by deterministic topological `intersection_key` (`in_way:out_way:lat_e5:lon_e5:L|R`).
  - Stores a smooth 0.5 m resampled rear-axle ENU trajectory anchored at the OSM junction node
    `(j_lat, j_lon)`, naturally capturing BOTH local OSM digitization offsets (e.g., 2-4 m)
    AND exact real-world lane widths & turn radii for sub-30 cm repeatable precision.
  - Strict quality & outlier gates ensure swerves, parking maneuvers, or poor GPS fixes
    never corrupt a calibrated intersection.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading
import time

from openpilot.sunnypilot.selfdrive.controls.lib.map_road_graph import (
  IntersectionMatch,
  MapRoadGraph,
  bearing_deg_enu,
  latlon_to_enu,
  wrap_deg,
)

DEFAULT_CALIBRATION_PATH = Path("/data/media/0/osm/intersection_calibrations.json")
MAX_CALIBRATED_INTERSECTIONS = 600
RESAMPLE_STEP_M = 0.5
WINDOW_HALF_M = 22.0


@dataclass(frozen=True)
class CalibratedIntersection:
  key: str
  side: int                                    # +1 RIGHT, -1 LEFT
  j_lat: float
  j_lon: float
  in_heading_deg: float
  out_heading_deg: float
  count: int
  path_enu: tuple[tuple[float, float], ...]    # uniform 0.5 m rear-axle ENU anchored at (j_lat, j_lon)
  updated_at: float = 0.0

  def to_dict(self) -> dict:
    return {
      "key": self.key,
      "side": int(self.side),
      "j_lat": round(self.j_lat, 7),
      "j_lon": round(self.j_lon, 7),
      "in_heading_deg": round(self.in_heading_deg, 2),
      "out_heading_deg": round(self.out_heading_deg, 2),
      "count": int(self.count),
      "path_enu": [[round(e, 3), round(n, 3)] for e, n in self.path_enu],
      "updated_at": round(self.updated_at, 1),
    }

  @classmethod
  def from_dict(cls, d: dict) -> CalibratedIntersection | None:
    try:
      pts = tuple((float(p[0]), float(p[1])) for p in d["path_enu"])
      if len(pts) < 20:
        return None
      return cls(
        key=str(d["key"]),
        side=int(d["side"]),
        j_lat=float(d["j_lat"]),
        j_lon=float(d["j_lon"]),
        in_heading_deg=float(d["in_heading_deg"]),
        out_heading_deg=float(d["out_heading_deg"]),
        count=max(1, int(d.get("count", 1))),
        path_enu=pts,
        updated_at=float(d.get("updated_at", 0.0)),
      )
    except Exception:
      return None


def _arc_lengths(pts: list[tuple[float, float]]) -> list[float]:
  s = [0.0]
  for i in range(1, len(pts)):
    s.append(s[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
  return s


def _resample_polyline(pts: list[tuple[float, float]], step_m: float = RESAMPLE_STEP_M) -> list[tuple[float, float]]:
  if len(pts) < 2:
    return list(pts)
  s = _arc_lengths(pts)
  total = s[-1]
  if total < step_m:
    return list(pts)
  n_out = max(2, int(round(total / step_m)) + 1)
  out: list[tuple[float, float]] = []
  j = 0
  for k in range(n_out):
    target_s = min(total, k * (total / (n_out - 1)))
    while j + 1 < len(s) - 1 and s[j + 1] < target_s:
      j += 1
    ds = s[j + 1] - s[j]
    frac = 0.0 if ds < 1e-6 else max(0.0, min(1.0, (target_s - s[j]) / ds))
    out.append((
      pts[j][0] + frac * (pts[j + 1][0] - pts[j][0]),
      pts[j][1] + frac * (pts[j + 1][1] - pts[j][1]),
    ))
  return out


def _smooth_polyline(pts: list[tuple[float, float]], passes: int = 3) -> list[tuple[float, float]]:
  """Zero-phase [0.25, 0.5, 0.25] smoothing preserving endpoints (removes GPS/hand micro-jitter)."""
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


def _max_polyline_curvature(pts: list[tuple[float, float]]) -> float:
  if len(pts) < 5:
    return 0.0
  max_k = 0.0
  for i in range(2, len(pts) - 2):
    ax, ay = pts[i - 2]
    bx, by = pts[i]
    cx, cy = pts[i + 2]
    ab = math.hypot(bx - ax, by - ay)
    bc = math.hypot(cx - bx, cy - by)
    ca = math.hypot(cx - ax, cy - ay)
    denom = ab * bc * ca
    if denom < 1e-3:
      continue
    cross2 = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
    k = 2.0 * cross2 / denom
    if k > max_k:
      max_k = k
  return max_k


def _median_path_deviation(a: list[tuple[float, float]], b: tuple[tuple[float, float], ...]) -> float:
  """Compute median point-to-polyline distance from `a` to `b`."""
  if not a or not b:
    return math.inf
  dists: list[float] = []
  for px, py in a[::2]:
    best = 1e9
    for bx, by in b[::2]:
      d = math.hypot(px - bx, py - by)
      if d < best:
        best = d
    dists.append(best)
  dists.sort()
  return dists[len(dists) // 2]


def _blend_polylines(old_pts: tuple[tuple[float, float], ...], new_pts: list[tuple[float, float]],
                     new_weight: float) -> tuple[tuple[float, float], ...]:
  """Blend two trajectories along normalized arc length [0, 1] and re-resample at 0.5 m."""
  old_list = list(old_pts)
  s_old = _arc_lengths(old_list)
  s_new = _arc_lengths(new_pts)
  tot_old, tot_new = s_old[-1], s_new[-1]
  if tot_old < 5.0 or tot_new < 5.0:
    return tuple(new_pts)

  def _eval_u(pts: list[tuple[float, float]], s_arr: list[float], total: float, u: float) -> tuple[float, float]:
    ts = u * total
    lo, hi = 0, len(s_arr) - 1
    while lo + 1 < hi:
      mid = (lo + hi) // 2
      if s_arr[mid] <= ts:
        lo = mid
      else:
        hi = mid
    ds = s_arr[hi] - s_arr[lo]
    f = 0.0 if ds < 1e-6 else max(0.0, min(1.0, (ts - s_arr[lo]) / ds))
    return (
      pts[lo][0] + f * (pts[hi][0] - pts[lo][0]),
      pts[lo][1] + f * (pts[hi][1] - pts[lo][1]),
    )

  n_samples = max(40, int(round(0.5 * (tot_old + tot_new) / RESAMPLE_STEP_M)) + 1)
  blended: list[tuple[float, float]] = []
  w_old = 1.0 - new_weight
  for k in range(n_samples):
    u = k / (n_samples - 1)
    oe, on = _eval_u(old_list, s_old, tot_old, u)
    ne, nn = _eval_u(new_pts, s_new, tot_new, u)
    blended.append((w_old * oe + new_weight * ne, w_old * on + new_weight * nn))
  return tuple(_resample_polyline(_smooth_polyline(blended, passes=2), RESAMPLE_STEP_M))


def extract_calibrated_curve_from_track(
  track: list[tuple[float, float, float, float]],  # (lat, lon, heading_deg, h_acc_m)
  match: IntersectionMatch,
) -> list[tuple[float, float]] | None:
  """Validate & extract a clean smoothed 0.5 m rear-axle ENU curve through `match`."""
  if len(track) < 6:
    return None

  # Convert track to junction-anchored ENU, filtering out poor GPS accuracy
  enu_pts: list[tuple[float, float]] = []
  hdgs: list[float] = []
  for lat, lon, hdg, hacc in track:
    if not all(math.isfinite(v) for v in (lat, lon, hdg, hacc)):
      return None
    if hacc > 4.0:
      return None
    e, n = latlon_to_enu(lat, lon, match.j_lat, match.j_lon)
    if not enu_pts or math.hypot(e - enu_pts[-1][0], n - enu_pts[-1][1]) >= 0.25:
      enu_pts.append((e, n))
      hdgs.append(hdg)

  if len(enu_pts) < 6:
    return None

  # Find point closest to OSM junction (0, 0)
  min_idx = min(range(len(enu_pts)), key=lambda i: math.hypot(enu_pts[i][0], enu_pts[i][1]))
  min_dist = math.hypot(enu_pts[min_idx][0], enu_pts[min_idx][1])
  if min_dist > 10.0:
    return None

  s = _arc_lengths(enu_pts)
  s_center = s[min_idx]
  s_lo = max(0.0, s_center - WINDOW_HALF_M)
  s_hi = min(s[-1], s_center + WINDOW_HALF_M)
  # Require enough approach + exit context (>= 7 m before and >= 7 m after junction)
  if (s_center - s_lo) < 7.0 or (s_hi - s_center) < 7.0:
    return None

  window_pts = [enu_pts[i] for i in range(len(enu_pts)) if s_lo <= s[i] <= s_hi]
  if len(window_pts) < 6:
    return None

  # Check entry & exit headings align with OSM match (rejects wrong turns / U-turns)
  k_span = max(1, min(3, len(window_pts) // 4))
  in_vec_e = window_pts[k_span][0] - window_pts[0][0]
  in_vec_n = window_pts[k_span][1] - window_pts[0][1]
  out_vec_e = window_pts[-1][0] - window_pts[-1 - k_span][0]
  out_vec_n = window_pts[-1][1] - window_pts[-1 - k_span][1]
  if math.hypot(in_vec_e, in_vec_n) < 1.5 or math.hypot(out_vec_e, out_vec_n) < 1.5:
    return None
  entry_hdg = bearing_deg_enu(in_vec_e, in_vec_n)
  exit_hdg = bearing_deg_enu(out_vec_e, out_vec_n)

  if abs(wrap_deg(entry_hdg - match.in_heading_deg)) > 25.0:
    return None
  if abs(wrap_deg(exit_hdg - match.out_heading_deg)) > 25.0:
    return None
  net_turn = wrap_deg(exit_hdg - entry_hdg)
  if match.side * net_turn < 40.0 or match.side * net_turn > 140.0:
    return None

  # Check exit point isn't wildly off the exit road (> 7.5 m lateral offset from OSM exit ray)
  oh_rad = math.radians(match.out_heading_deg)
  exit_lat_err = window_pts[-1][0] * math.cos(oh_rad) + window_pts[-1][1] * (-math.sin(oh_rad))
  if abs(exit_lat_err - match.out_lane_offset_m) > 7.5:
    return None

  resampled = _resample_polyline(window_pts, RESAMPLE_STEP_M)
  smoothed = _smooth_polyline(resampled, passes=4)
  if _max_polyline_curvature(smoothed) > 0.175:
    return None
  return smoothed


class IntersectionCalibrationStore:
  """Thread-safe persistent JSON store of calibrated intersections."""

  def __init__(self, path: Path = DEFAULT_CALIBRATION_PATH, *, async_io: bool = True) -> None:
    self.path = Path(path)
    self.async_io = async_io
    self._lock = threading.Lock()
    self._entries: dict[str, CalibratedIntersection] = {}
    self._dirty = False
    self._saving = False
    self._load()

  def _load(self) -> None:
    if not self.path.exists():
      return
    try:
      data = json.loads(self.path.read_text(encoding="utf-8"))
      items = data.get("intersections", data) if isinstance(data, dict) else {}
      loaded: dict[str, CalibratedIntersection] = {}
      if isinstance(items, dict):
        for k, v in items.items():
          if isinstance(v, dict):
            cal = CalibratedIntersection.from_dict(v)
            if cal is not None:
              loaded[cal.key] = cal
      with self._lock:
        self._entries = loaded
    except Exception:
      pass

  def get(self, key: str) -> CalibratedIntersection | None:
    with self._lock:
      return self._entries.get(key)

  def __len__(self) -> int:
    with self._lock:
      return len(self._entries)

  def record_pass(self, match: IntersectionMatch, track: list[tuple[float, float, float, float]],
                  now: float | None = None) -> CalibratedIntersection | None:
    """Validate and merge a driven turn pass into the store. Returns updated entry or None."""
    curve = extract_calibrated_curve_from_track(track, match)
    if curve is None:
      return None

    ts = time.time() if now is None else float(now)
    with self._lock:
      existing = self._entries.get(match.intersection_key)
      if existing is not None:
        dev = _median_path_deviation(curve, existing.path_enu)
        if dev > 3.5:
          # Outlier pass (e.g. swerving around parked truck) — do not corrupt calibration
          return None
        new_count = existing.count + 1
        weight = 1.0 / min(new_count, 6)
        blended = _blend_polylines(existing.path_enu, curve, weight)
        updated = CalibratedIntersection(
          key=match.intersection_key,
          side=match.side,
          j_lat=match.j_lat,
          j_lon=match.j_lon,
          in_heading_deg=match.in_heading_deg,
          out_heading_deg=match.out_heading_deg,
          count=new_count,
          path_enu=blended,
          updated_at=ts,
        )
      else:
        updated = CalibratedIntersection(
          key=match.intersection_key,
          side=match.side,
          j_lat=match.j_lat,
          j_lon=match.j_lon,
          in_heading_deg=match.in_heading_deg,
          out_heading_deg=match.out_heading_deg,
          count=1,
          path_enu=tuple(curve),
          updated_at=ts,
        )

      self._entries[match.intersection_key] = updated
      # Evict oldest least-used entries if store exceeds cap
      if len(self._entries) > MAX_CALIBRATED_INTERSECTIONS:
        victims = sorted(self._entries.values(), key=lambda c: (c.count, c.updated_at))
        for v in victims[: len(self._entries) - MAX_CALIBRATED_INTERSECTIONS]:
          self._entries.pop(v.key, None)
      self._dirty = True
      should_spawn = self.async_io and not self._saving
      if should_spawn:
        self._saving = True

    if self.async_io:
      if should_spawn:
        threading.Thread(target=self._bg_save, daemon=True).start()
    else:
      self.save_sync()
    return updated

  def save_sync(self) -> None:
    with self._lock:
      payload = {
        "version": 1,
        "intersections": {k: v.to_dict() for k, v in self._entries.items()},
      }
      self._dirty = False
    try:
      self.path.parent.mkdir(parents=True, exist_ok=True)
      tmp = self.path.with_suffix(".json.tmp")
      tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
      os.replace(tmp, self.path)
    except Exception:
      pass

  def _bg_save(self) -> None:
    try:
      while True:
        self.save_sync()
        with self._lock:
          if not self._dirty:
            self._saving = False
            return
    except Exception:
      with self._lock:
        self._saving = False


class TurnCalibrationRecorder:
  """Passive 5 Hz background observer that detects completed clean turns and calibrates them."""

  def __init__(self, road_graph: MapRoadGraph, store: IntersectionCalibrationStore) -> None:
    self.road_graph = road_graph
    self.store = store
    self._buf: deque[tuple[float, float, float, float, float, float]] = deque(maxlen=150)  # 30s @ 5 Hz
    self._last_sample_t = -math.inf
    self._in_turn = False
    self._turn_start_hdg = 0.0
    self._turn_side = 0
    self._turn_start_idx_t = 0.0
    self._straight_after_s = 0.0
    self._last_recorded_key = ""
    self._last_recorded_t = -math.inf

  def _sample_before(self, target_t: float) -> tuple[float, float, float, float, float, float]:
    for row in reversed(self._buf):
      if row[0] <= target_t:
        return row
    return self._buf[0]

  def update(self, t: float, lat: float, lon: float, heading_deg: float, v_ego: float,
             h_acc_m: float, gps_fused: bool, allow_record: bool = True) -> CalibratedIntersection | None:
    """Feed rear-axle pose continuously (works at 1-20 Hz); returns updated CalibratedIntersection."""
    if not (gps_fused and math.isfinite(lat) and math.isfinite(lon) and math.isfinite(heading_deg)):
      return None
    if t - self._last_sample_t < 0.19:
      return None
    dt = min(1.2, t - self._last_sample_t) if math.isfinite(self._last_sample_t) else 0.2
    self._last_sample_t = t

    if v_ego < 0.25:
      return None  # don't stack duplicate points while stopped at red light

    self._buf.append((t, lat, lon, heading_deg, v_ego, h_acc_m))
    if len(self._buf) < 4:
      return None

    # Time-based heading rate over last ~1.0 s (invariant to 1 Hz qlog vs 5 Hz live!)
    ref_1s = self._sample_before(t - 0.95)
    dt_rate = max(0.3, t - ref_1s[0])
    recent_hdg_rate_deg_s = abs(wrap_deg(heading_deg - ref_1s[3])) / dt_rate

    if not self._in_turn:
      # Detect turn start: sustained turning rate (> 9 deg/s) at urban speed (<= 38 km/h)
      if recent_hdg_rate_deg_s >= 9.0 and v_ego <= 10.6:
        pre = self._sample_before(t - 2.2)
        self._turn_start_hdg = pre[3]
        self._turn_start_idx_t = pre[0]
        d = wrap_deg(heading_deg - self._turn_start_hdg)
        self._turn_side = 1 if d > 0 else -1
        self._in_turn = True
        self._straight_after_s = 0.0
      return None

    # Currently in a turn: wait until heading stabilizes straight on exit road for >= 1.5 s
    net_turn = wrap_deg(heading_deg - self._turn_start_hdg)
    if (t - self._turn_start_idx_t) > 25.0 or v_ego > 14.0:
      self._in_turn = False
      return None

    if recent_hdg_rate_deg_s < 5.0 and abs(net_turn) >= 45.0:
      self._straight_after_s += dt
    else:
      self._straight_after_s = 0.0

    if self._straight_after_s < 1.5:
      return None

    # Completed turn! Reset state and attempt map-matched calibration
    self._in_turn = False
    if not allow_record:
      return None
    side = 1 if net_turn > 0 else -1
    if not (45.0 <= side * net_turn <= 135.0):
      return None

    # Take pre-turn entry point (~4-5 s before turn start) through exit
    samples = list(self._buf)
    start_i = 0
    for i, s_row in enumerate(samples):
      if s_row[0] >= self._turn_start_idx_t - 4.5:
        start_i = i
        break
    seg = samples[start_i:]
    if len(seg) < 6:
      return None

    # Try straight approach anchors from seg to find the exact topological IntersectionMatch
    match = None
    for idx_try in (0, min(2, len(seg) - 1), min(4, len(seg) - 1)):
      q_lat, q_lon, q_hdg = seg[idx_try][1], seg[idx_try][2], seg[idx_try][3]
      match = self.road_graph.find_upcoming_intersection(q_lat, q_lon, q_hdg, side, max_fwd_m=60.0)
      if match is not None:
        break
    if match is None:
      return None

    # Avoid double-recording same intersection within 10 s
    if match.intersection_key == self._last_recorded_key and (t - self._last_recorded_t) < 10.0:
      return None

    track = [(r[1], r[2], r[3], r[5]) for r in seg]
    cal = self.store.record_pass(match, track)
    if cal is not None:
      self._last_recorded_key = match.intersection_key
      self._last_recorded_t = t
    return cal
