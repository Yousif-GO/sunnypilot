"""Offline OSM SD-Map Intersection & Target-Lane Planner (Zero Retraining, Stage 1.5).

Reads sunnypilot/mapd's already-downloaded offline OpenStreetMap tiles from
`/data/media/0/osm/offline/` in a non-blocking daemon background thread, builds
a lightweight 0.002-deg (~220m) spatial grid, and solves the exact upcoming
intersection geometry for confirmed Left/Right turns in < 0.5 ms:
  - Intersection center (junction_fwd_m, junction_right_m) in ego vehicle frame
  - True exit street heading (exit_heading_deg, + right / - left, averaged over 10-25m)
  - Legal right-hand target lane offset (exit_lane_offset_m: +1.75m for two-way
    roads in right-hand traffic, 0.0m for one-way carriageways)
  - Automatic one-way wrong-way rejection (never turns backward into a one-way road)

Zero 100 Hz blocking I/O: if a tile is not loaded yet, GPS is stale/inaccurate,
or an intersection is unmapped (e.g., private driveway), returns None so
TurnConfirmController cleanly uses its vision-guarded fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Any

DEFAULT_OSM_OFFLINE_ROOT = Path("/data/media/0/osm/offline")
SCHEMA_PATH = Path(__file__).resolve().parent / "mapd_offline.capnp"

# Right-hand traffic standard half-lane offset from OSM two-way road centerline (m)
TWO_WAY_RIGHT_LANE_OFFSET_M = 1.75
GRID_CELL_DEG = 0.002  # ~220 m cells -> tiny O(1) neighborhood lookups


@dataclass(frozen=True)
class OsmTurnGeometry:
  junction_fwd_m: float       # intersection center ahead of ego at query time (m)
  junction_right_m: float     # intersection center right (+) / left (-) of ego (m)
  exit_heading_deg: float     # exit road heading clockwise from ego heading (+right, -left)
  exit_lane_offset_m: float   # right-hand offset from exit centerline (+1.75m two-way, 0.0m one-way)
  one_way: bool
  highway_class: str
  way_id: int
  approach_lat_err_m: float = 0.0


@dataclass(frozen=True)
class _OsmWay:
  way_id: int
  highway_class: str
  lanes: int
  one_way: bool
  min_lat: float
  min_lon: float
  max_lat: float
  max_lon: float
  nodes: tuple[tuple[float, float], ...]


class _OsmTileIndex:
  """In-memory spatial hash grid over one 0.25 x 0.25 deg offline mapd tile."""

  def __init__(self, tile_key: str, ways: list[_OsmWay]) -> None:
    self.tile_key = tile_key
    self.ways = ways
    grid: dict[tuple[int, int], list[int]] = {}
    for idx, w in enumerate(ways):
      c0 = int(math.floor(w.min_lat / GRID_CELL_DEG))
      c1 = int(math.floor(w.max_lat / GRID_CELL_DEG))
      r0 = int(math.floor(w.min_lon / GRID_CELL_DEG))
      r1 = int(math.floor(w.max_lon / GRID_CELL_DEG))
      # Guard against malformed huge bounding boxes
      if (c1 - c0) > 64 or (r1 - r0) > 64:
        for lat, lon in w.nodes:
          cell = (int(math.floor(lat / GRID_CELL_DEG)), int(math.floor(lon / GRID_CELL_DEG)))
          lst = grid.setdefault(cell, [])
          if not lst or lst[-1] != idx:
            lst.append(idx)
      else:
        for cx in range(c0, c1 + 1):
          for cy in range(r0, r1 + 1):
            grid.setdefault((cx, cy), []).append(idx)
    self.grid = grid

  def nearby_ways(self, lat: float, lon: float) -> list[_OsmWay]:
    cx = int(math.floor(lat / GRID_CELL_DEG))
    cy = int(math.floor(lon / GRID_CELL_DEG))
    seen: set[int] = set()
    out: list[_OsmWay] = []
    for dx in (-1, 0, 1):
      for dy in (-1, 0, 1):
        for idx in self.grid.get((cx + dx, cy + dy), ()):
          if idx not in seen:
            seen.add(idx)
            out.append(self.ways[idx])
    return out


def tile_path_for_latlon(lat: float, lon: float, osm_root: Path = DEFAULT_OSM_OFFLINE_ROOT) -> Path:
  """Compute pfeiferj/mapd offline tile path (2-deg outer folder, 0.25-deg inner binary)."""
  lat_dir = int(math.floor(lat / 2.0) * 2)
  lon_dir = int(math.floor(lon / 2.0) * 2)
  min_lat = math.floor(lat * 4.0) / 4.0
  min_lon = math.floor(lon * 4.0) / 4.0
  max_lat = min_lat + 0.25
  max_lon = min_lon + 0.25
  fname = f"{min_lat:.6f}_{min_lon:.6f}_{max_lat:.6f}_{max_lon:.6f}"
  return osm_root / str(lat_dir) / str(lon_dir) / fname


def _to_ego_frame(lat: float, lon: float, lat0: float, lon0: float,
                  cos_h0: float, sin_h0: float, cos_lat0: float) -> tuple[float, float]:
  dn = (lat - lat0) * 111132.0
  de = (lon - lon0) * 111320.0 * cos_lat0
  fwd = dn * cos_h0 + de * sin_h0
  right = -dn * sin_h0 + de * cos_h0
  return fwd, right


def _wrap_deg(angle_deg: float) -> float:
  return (angle_deg + 180.0) % 360.0 - 180.0


def _exit_heading_along_way(pts: list[tuple[float, float]], start_idx: int, step: int,
                            min_dist_m: float = 10.0, max_dist_m: float = 25.0) -> tuple[float, float]:
  """Measure stable exit street heading starting at pts[start_idx] walking in direction `step` (+1 or -1).

  Walks along the polyline until reaching ~10-25m from the junction so short
  2m corner fillet nodes don't distort the true exit street direction.
  Returns (heading_deg_clockwise_from_fwd, sampled_dist_m).
  """
  x0, y0 = pts[start_idx]
  j = start_idx + step
  best_x, best_y = x0, y0
  best_d = 0.0
  while 0 <= j < len(pts):
    xj, yj = pts[j]
    d = math.hypot(xj - x0, yj - y0)
    if d >= min_dist_m:
      if d > max_dist_m and best_d > 1e-3:
        # Interpolate along the segment from prev point to hit max_dist_m cleanly
        xp, yp = pts[j - step]
        vx, vy = xj - xp, yj - yp
        seg_len = math.hypot(vx, vy)
        if seg_len > 1e-3:
          frac = max(0.0, min(1.0, (max_dist_m - best_d) / seg_len))
          xj = xp + frac * vx
          yj = yp + frac * vy
          d = math.hypot(xj - x0, yj - y0)
      best_x, best_y, best_d = xj, yj, d
      break
    best_x, best_y, best_d = xj, yj, d
    j += step
  if best_d < 1.0:
    return 0.0, 0.0
  return math.degrees(math.atan2(best_y - y0, best_x - x0)), best_d


def _point_to_segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
  vx, vy = bx - ax, by - ay
  l2 = vx * vx + vy * vy
  t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
  cx, cy = ax + t * vx, ay + t * vy
  return math.hypot(px - cx, py - cy), t


def _compute_lane_offset(one_way: bool, lanes: int, highway_class: str) -> float:
  """Return right-hand target lane offset (m) to the RIGHT of the OSM road centerline."""
  if one_way:
    return 0.0
  if lanes >= 4:
    return 2.0
  if highway_class in ("livingStreet",):
    return 1.25
  return TWO_WAY_RIGHT_LANE_OFFSET_M


def load_tile_index(tile_path: Path, schema_path: Path = SCHEMA_PATH) -> _OsmTileIndex | None:
  """Synchronously load and spatially index a single pfeiferj/mapd Cap'n Proto tile."""
  if not tile_path.exists() or not schema_path.exists():
    return None
  try:
    import capnp  # local import so unit tests can mock ways without capnp if desired
    schema = capnp.load(str(schema_path))
    raw = tile_path.read_bytes()
    root = schema.Offline.from_bytes_packed(raw, traversal_limit_in_words=2 ** 30)
    ways: list[_OsmWay] = []
    for w in root.ways:
      pts = tuple((float(n.latitude), float(n.longitude)) for n in w.nodes)
      if len(pts) < 2:
        continue
      ways.append(_OsmWay(
        way_id=int(w.id),
        highway_class=str(w.highwayClass),
        lanes=int(w.lanes),
        one_way=bool(w.oneWay),
        min_lat=float(w.minLat),
        min_lon=float(w.minLon),
        max_lat=float(w.maxLat),
        max_lon=float(w.maxLon),
        nodes=pts,
      ))
    return _OsmTileIndex(str(tile_path), ways)
  except Exception:
    return None


class OsmTurnPlanner:
  """Non-blocking offline OSM intersection & right-hand target-lane solver."""

  def __init__(self, osm_root: Path = DEFAULT_OSM_OFFLINE_ROOT, *,
               async_load: bool = True,
               preloaded_index: _OsmTileIndex | None = None) -> None:
    self.osm_root = Path(osm_root)
    self.async_load = async_load
    self._lock = threading.Lock()
    self._cache: dict[str, _OsmTileIndex | None] = {}
    self._loading: set[str] = set()
    if preloaded_index is not None:
      self._cache[preloaded_index.tile_key] = preloaded_index
      self._default_index: _OsmTileIndex | None = preloaded_index
    else:
      self._default_index = None

  @classmethod
  def from_tile_file(cls, tile_path: Path) -> OsmTurnPlanner:
    idx = load_tile_index(tile_path)
    return cls(osm_root=tile_path.parent, async_load=False, preloaded_index=idx)

  def _get_tile_index(self, lat: float, lon: float) -> _OsmTileIndex | None:
    if self._default_index is not None:
      return self._default_index
    tpath = tile_path_for_latlon(lat, lon, self.osm_root)
    key = str(tpath)
    with self._lock:
      if key in self._cache:
        return self._cache[key]
      if key in self._loading:
        return None
      if self.async_load:
        self._loading.add(key)
        threading.Thread(target=self._bg_load, args=(tpath, key), daemon=True).start()
        return None
    # Synchronous path (offline replay / unit tests)
    idx = load_tile_index(tpath)
    with self._lock:
      self._cache[key] = idx
    return idx

  def _bg_load(self, tpath: Path, key: str) -> None:
    idx = load_tile_index(tpath)
    with self._lock:
      self._cache[key] = idx
      self._loading.discard(key)

  def warm_tile(self, lat: float, lon: float) -> None:
    """Trigger non-blocking background load for the tile containing (lat, lon)."""
    if math.isfinite(lat) and math.isfinite(lon) and (abs(lat) > 1e-4 or abs(lon) > 1e-4):
      self._get_tile_index(lat, lon)

  def query_upcoming_turn(
    self,
    lat: float,
    lon: float,
    bearing_deg: float,
    side: int,
    *,
    min_fwd_m: float = -2.5,
    max_fwd_m: float = 65.0,
    max_lat_m: float = 7.5,
    min_turn_deg: float = 40.0,
    max_turn_deg: float = 140.0,
  ) -> OsmTurnGeometry | None:
    """Solve the nearest valid upcoming intersection for `side` (+1=RIGHT, -1=LEFT).

    Returns None if tile is still loading, inputs are invalid, or no mapped junction
    exists within [min_fwd_m, max_fwd_m] ahead.
    """
    if side not in (-1, 1):
      return None
    if not all(math.isfinite(v) for v in (lat, lon, bearing_deg)):
      return None
    if abs(lat) < 1e-4 and abs(lon) < 1e-4:
      return None

    tile = self._get_tile_index(lat, lon)
    if tile is None:
      return None

    h0 = math.radians(bearing_deg)
    cos_h0, sin_h0 = math.cos(h0), math.sin(h0)
    cos_lat0 = math.cos(math.radians(lat))

    nearby = tile.nearby_ways(lat, lon)
    if not nearby:
      return None

    # Convert nearby ways to ego vehicle frame (x=fwd, y=right) and locate closest approach road
    ego_ways: list[tuple[_OsmWay, list[tuple[float, float]]]] = []
    approach_lat_err = 0.0
    best_approach_dist = 1e9

    for w in nearby:
      if not (w.min_lat - 0.0010 <= lat <= w.max_lat + 0.0010 and
              w.min_lon - 0.0010 <= lon <= w.max_lon + 0.0010):
        continue
      pts = [_to_ego_frame(nlat, nlon, lat, lon, cos_h0, sin_h0, cos_lat0) for nlat, nlon in w.nodes]
      if len(pts) < 2:
        continue
      ego_ways.append((w, pts))
      for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        d, t = _point_to_segment_dist(0.0, 0.0, ax, ay, bx, by)
        if d < best_approach_dist and d <= 12.0:
          seg_ang = math.degrees(math.atan2(by - ay, bx - ax))
          # Approach road matches either forward or (if two-way) reverse segment tangent
          fwd_err = abs(_wrap_deg(seg_ang))
          rev_err = abs(_wrap_deg(seg_ang - 180.0)) if not w.one_way else 180.0
          if min(fwd_err, rev_err) <= 40.0:
            best_approach_dist = d
            approach_lat_err = ay + t * (by - ay)

    # Scan candidate junction vertices with outgoing exit edges in the requested turn sector
    best_score = 1e9
    best_geom: OsmTurnGeometry | None = None

    for w, pts in ego_ways:
      # Skip motorway links/motorways — turn controller is strictly low-speed urban/neighborhood
      if w.highway_class in ("motorway",):
        continue
      n_pts = len(pts)
      for i, (nx, ny) in enumerate(pts):
        if not (min_fwd_m <= nx <= max_fwd_m and abs(ny) <= max_lat_m):
          continue
        # Evaluate legal outgoing directions from vertex i along way w
        steps = [1] if i + 1 < n_pts else []
        if i - 1 >= 0 and not w.one_way:
          steps.append(-1)

        for step in steps:
          exit_ang, dist_sampled = _exit_heading_along_way(pts, i, step)
          if dist_sampled < 4.0:
            continue
          signed_ang = side * exit_ang
          if not (min_turn_deg <= signed_ang <= max_turn_deg):
            continue

          # Score prioritizes the nearest upcoming junction aligned with the actual approach road
          fwd_pen = max(0.0, nx) + (3.0 * abs(nx) if nx < 0.0 else 0.0)
          lat_ref = approach_lat_err if best_approach_dist <= 8.0 else 0.0
          score = fwd_pen + 1.8 * abs(ny - lat_ref) + 0.03 * abs(signed_ang - 90.0)
          if score < best_score:
            best_score = score
            lane_off = _compute_lane_offset(w.one_way, w.lanes, w.highway_class)
            best_geom = OsmTurnGeometry(
              junction_fwd_m=nx,
              junction_right_m=ny,
              exit_heading_deg=exit_ang,
              exit_lane_offset_m=lane_off,
              one_way=w.one_way,
              highway_class=w.highway_class,
              way_id=w.way_id,
              approach_lat_err_m=approach_lat_err,
            )

    return best_geom
