"""Topological Offline OSM Road Graph & Heading-Aware Map Matcher (Map-Based Turns v2).

Reads sunnypilot/mapd's offline Cap'n Proto OSM tiles (`/data/media/0/osm/offline/`)
in a non-blocking daemon background thread and builds a true connected road graph:
  - Quantized topological junction adjacency (nodes shared by >= 2 drivable ways,
    plus sharp dead-end L-corners >= 50 deg), eliminating false curve/slip-node snaps.
  - Heading + position map matching with way-ID hysteresis onto the current directed road.
  - Forward topological walk (seamlessly crossing straight way-ID splits) up to 85 m to
    locate the nearest real intersection with a legal outgoing branch (one-way respected).
  - Extracts full local ENU incoming and outgoing road polylines anchored at the exact
    OSM junction node (j_lat, j_lon), plus a deterministic `intersection_key` for
    repeated-route calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading

DEFAULT_OSM_OFFLINE_ROOT = Path("/data/media/0/osm/offline")
SCHEMA_PATH = Path(__file__).resolve().parent / "mapd_offline.capnp"

EARTH_RADIUS_M = 6378137.0
GRID_CELL_DEG = 0.002  # ~220 m spatial hash cell
NODE_KEY_SCALE = 1_000_000  # ~0.11 m topological node quantization

TWO_WAY_RIGHT_LANE_OFFSET_M = 1.75
EXCLUDED_HIGHWAY_CLASSES = frozenset({"motorway", "motorwayLink"})


def wrap_deg(angle_deg: float) -> float:
  return (angle_deg + 180.0) % 360.0 - 180.0


def wrap_rad(angle_rad: float) -> float:
  return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def latlon_to_enu(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
  """Convert WGS-84 (lat, lon) to local tangent East-North meters centered at (ref_lat, ref_lon)."""
  cos_ref = math.cos(math.radians(ref_lat))
  east = math.radians(lon - ref_lon) * EARTH_RADIUS_M * cos_ref
  north = math.radians(lat - ref_lat) * EARTH_RADIUS_M
  return east, north


def enu_to_latlon(east: float, north: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
  cos_ref = max(1e-6, math.cos(math.radians(ref_lat)))
  lat = ref_lat + math.degrees(north / EARTH_RADIUS_M)
  lon = ref_lon + math.degrees(east / (EARTH_RADIUS_M * cos_ref))
  return lat, lon


def bearing_rad_enu(de: float, dn: float) -> float:
  """Compass bearing in radians (0 = North/+N, +pi/2 = East/+E, clockwise positive)."""
  return math.atan2(de, dn) % (2.0 * math.pi)


def bearing_deg_enu(de: float, dn: float) -> float:
  return math.degrees(bearing_rad_enu(de, dn))


def shift_rear_axle_latlon(lat: float, lon: float, heading_deg: float, lever_arm_m: float) -> tuple[float, float]:
  """Shift windshield GNSS antenna position backward by `lever_arm_m` along heading to rear axle."""
  h = math.radians(heading_deg)
  return enu_to_latlon(-lever_arm_m * math.sin(h), -lever_arm_m * math.cos(h), lat, lon)


def _node_key(lat: float, lon: float) -> tuple[int, int]:
  return (int(round(lat * NODE_KEY_SCALE)), int(round(lon * NODE_KEY_SCALE)))


def _compute_lane_offset(one_way: bool, lanes: int, highway_class: str) -> float:
  """Legal right-hand lane centerline offset (m) to the RIGHT of the OSM road centerline (Oman RHT)."""
  if one_way:
    return 0.0
  if lanes >= 4:
    return 2.0
  if highway_class in ("livingStreet",):
    return 1.25
  return TWO_WAY_RIGHT_LANE_OFFSET_M


def _seg_project(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> tuple[float, float, float, float]:
  """Project point P onto segment AB. Returns (dist, t_clamped, proj_x, proj_y)."""
  vx, vy = bx - ax, by - ay
  l2 = vx * vx + vy * vy
  t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
  cx, cy = ax + t * vx, ay + t * vy
  return math.hypot(px - cx, py - cy), t, cx, cy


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


@dataclass(frozen=True)
class GraphWay:
  way_id: int
  highway_class: str
  lanes: int
  one_way: bool
  min_lat: float
  min_lon: float
  max_lat: float
  max_lon: float
  nodes: tuple[tuple[float, float], ...]
  node_keys: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class EgoRoadMatch:
  way_idx: int
  way_id: int
  seg_idx: int
  direction: int          # +1 along nodes increasing, -1 decreasing
  seg_t: float            # [0, 1] along segment
  lat_err_m: float        # signed offset (+right, -left) of ego relative to way centerline
  heading_err_deg: float  # signed ego_heading - road_heading
  road_heading_deg: float
  lane_offset_m: float
  one_way: bool


@dataclass(frozen=True)
class IntersectionMatch:
  intersection_key: str
  side: int                                      # +1 RIGHT, -1 LEFT
  j_lat: float                                   # OSM junction node WGS-84 latitude
  j_lon: float                                   # OSM junction node WGS-84 longitude
  in_way_id: int
  out_way_id: int
  in_one_way: bool
  out_one_way: bool
  in_highway_class: str
  out_highway_class: str
  in_lane_offset_m: float
  out_lane_offset_m: float
  in_heading_deg: float                          # true incoming road heading at junction (compass deg)
  out_heading_deg: float                         # true outgoing road heading from junction (compass deg)
  turn_angle_deg: float                          # signed clockwise turn angle (+right, -left)
  dist_to_junction_m: float                      # arc length along incoming road from ego to junction
  ego_lat_err_m: float                           # ego raw signed offset from incoming *right-hand lane* (+right)
  in_pts_enu: tuple[tuple[float, float], ...]    # ENU (E, N) anchored at junction, ordered approaching -> (0, 0)
  out_pts_enu: tuple[tuple[float, float], ...]   # ENU (E, N) anchored at junction, ordered (0, 0) -> departing


class RoadGraphTile:
  """Topological road graph + spatial hash over one 0.25 x 0.25 deg offline mapd tile."""

  def __init__(self, tile_key: str, ways: list[GraphWay]) -> None:
    self.tile_key = tile_key
    self.ways = ways
    grid: dict[tuple[int, int], list[int]] = {}
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}

    for w_idx, w in enumerate(ways):
      # Build topological adjacency map: node_key -> [(way_idx, node_idx), ...]
      for n_idx, nkey in enumerate(w.node_keys):
        adj.setdefault(nkey, []).append((w_idx, n_idx))

      # Build spatial hash grid for O(1) ego map-matching
      c0 = int(math.floor(w.min_lat / GRID_CELL_DEG))
      c1 = int(math.floor(w.max_lat / GRID_CELL_DEG))
      r0 = int(math.floor(w.min_lon / GRID_CELL_DEG))
      r1 = int(math.floor(w.max_lon / GRID_CELL_DEG))
      if (c1 - c0) > 64 or (r1 - r0) > 64:
        for lat, lon in w.nodes:
          cell = (int(math.floor(lat / GRID_CELL_DEG)), int(math.floor(lon / GRID_CELL_DEG)))
          lst = grid.setdefault(cell, [])
          if not lst or lst[-1] != w_idx:
            lst.append(w_idx)
      else:
        for cx in range(c0, c1 + 1):
          for cy in range(r0, r1 + 1):
            grid.setdefault((cx, cy), []).append(w_idx)

    self.grid = grid
    self.adj = adj

  def nearby_way_indices(self, lat: float, lon: float) -> list[int]:
    cx = int(math.floor(lat / GRID_CELL_DEG))
    cy = int(math.floor(lon / GRID_CELL_DEG))
    seen: set[int] = set()
    out: list[int] = []
    for dx in (-1, 0, 1):
      for dy in (-1, 0, 1):
        for idx in self.grid.get((cx + dx, cy + dy), ()):
          if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def load_road_graph_tile(tile_path: Path, schema_path: Path = SCHEMA_PATH) -> RoadGraphTile | None:
  """Synchronously load and build topological RoadGraphTile from a single offline mapd tile."""
  if not tile_path.exists() or not schema_path.exists():
    return None
  try:
    import capnp
    schema = capnp.load(str(schema_path))
    raw = tile_path.read_bytes()
    root = schema.Offline.from_bytes_packed(raw, traversal_limit_in_words=2 ** 30)
    ways: list[GraphWay] = []
    for w in root.ways:
      hcls = str(w.highwayClass)
      if hcls in EXCLUDED_HIGHWAY_CLASSES:
        continue
      pts = tuple((float(n.latitude), float(n.longitude)) for n in w.nodes)
      if len(pts) < 2:
        continue
      nkeys = tuple(_node_key(lat, lon) for lat, lon in pts)
      ways.append(GraphWay(
        way_id=int(w.id),
        highway_class=hcls,
        lanes=int(w.lanes),
        one_way=bool(w.oneWay),
        min_lat=float(w.minLat),
        min_lon=float(w.minLon),
        max_lat=float(w.maxLat),
        max_lon=float(w.maxLon),
        nodes=pts,
        node_keys=nkeys,
      ))
    return RoadGraphTile(str(tile_path), ways)
  except Exception:
    return None


def _extract_polyline_from(
  tile: RoadGraphTile,
  start_way_idx: int,
  start_node_idx: int,
  step: int,
  ref_lat: float,
  ref_lon: float,
  max_dist_m: float = 45.0,
  follow_splits: bool = True,
) -> tuple[list[tuple[float, float]], float]:
  """Walk along a road branch starting at (start_way_idx, start_node_idx) in direction `step` (+1/-1).

  Seamlessly continues across straight way-ID splits (|d_heading| < 32 deg) so short OSM
  bridge/junction split segments never truncate the incoming or outgoing street polyline.
  Returns (points_enu_from_start, total_arc_len_m).
  """
  w = tile.ways[start_way_idx]
  p0 = latlon_to_enu(w.nodes[start_node_idx][0], w.nodes[start_node_idx][1], ref_lat, ref_lon)
  pts: list[tuple[float, float]] = [p0]
  visited_ways: set[int] = {start_way_idx}
  cur_w_idx = start_way_idx
  cur_n_idx = start_node_idx
  cur_step = step
  acc = 0.0
  last_hdg: float | None = None

  for _ in range(64):
    cw = tile.ways[cur_w_idx]
    nxt = cur_n_idx + cur_step
    if 0 <= nxt < len(cw.nodes):
      pe = latlon_to_enu(cw.nodes[nxt][0], cw.nodes[nxt][1], ref_lat, ref_lon)
      de = pe[0] - pts[-1][0]
      dn = pe[1] - pts[-1][1]
      seg_d = math.hypot(de, dn)
      if seg_d >= 0.05:
        last_hdg = bearing_deg_enu(de, dn)
        if acc + seg_d >= max_dist_m:
          frac = max(0.0, min(1.0, (max_dist_m - acc) / seg_d))
          pts.append((pts[-1][0] + frac * de, pts[-1][1] + frac * dn))
          acc = max_dist_m
          break
        pts.append(pe)
        acc += seg_d
      cur_n_idx = nxt
      continue

    if not follow_splits or last_hdg is None:
      break
    # Reached end of way: check if another way continues straight from this exact node
    end_key = cw.node_keys[cur_n_idx]
    best_cont: tuple[float, int, int, int] | None = None
    for cand_w_idx, cand_n_idx in tile.adj.get(end_key, ()):
      if cand_w_idx in visited_ways:
        continue
      cand_w = tile.ways[cand_w_idx]
      cand_steps = []
      if cand_n_idx + 1 < len(cand_w.nodes):
        cand_steps.append(1)
      if cand_n_idx - 1 >= 0 and not cand_w.one_way:
        cand_steps.append(-1)
      for cs in cand_steps:
        p_a = latlon_to_enu(cand_w.nodes[cand_n_idx][0], cand_w.nodes[cand_n_idx][1], ref_lat, ref_lon)
        p_b = latlon_to_enu(cand_w.nodes[cand_n_idx + cs][0], cand_w.nodes[cand_n_idx + cs][1], ref_lat, ref_lon)
        if math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]) < 0.2:
          continue
        hdg = bearing_deg_enu(p_b[0] - p_a[0], p_b[1] - p_a[1])
        err = abs(wrap_deg(hdg - last_hdg))
        if err < 32.0 and (best_cont is None or err < best_cont[0]):
          best_cont = (err, cand_w_idx, cand_n_idx, cs)
    if best_cont is None:
      break
    _, cur_w_idx, cur_n_idx, cur_step = best_cont
    visited_ways.add(cur_w_idx)

  return pts, acc


def _polyline_heading_at_distance(pts: list[tuple[float, float]], target_min_m: float = 8.0,
                                  target_max_m: float = 22.0) -> tuple[float, float]:
  """Compute stable heading along a polyline starting at pts[0] over [target_min_m, target_max_m]."""
  if len(pts) < 2:
    return 0.0, 0.0
  x0, y0 = pts[0]
  acc = 0.0
  best_x, best_y, best_d = x0, y0, 0.0
  for i in range(1, len(pts)):
    px, py = pts[i - 1]
    cx, cy = pts[i]
    seg = math.hypot(cx - px, cy - py)
    if seg < 1e-4:
      continue
    if acc + seg >= target_min_m:
      d_end = min(target_max_m, acc + seg)
      frac = max(0.0, min(1.0, (d_end - acc) / seg))
      best_x = px + frac * (cx - px)
      best_y = py + frac * (cy - py)
      best_d = math.hypot(best_x - x0, best_y - y0)
      break
    acc += seg
    best_x, best_y, best_d = cx, cy, math.hypot(cx - x0, cy - y0)
  if best_d < 1.5:
    return 0.0, 0.0
  return bearing_deg_enu(best_x - x0, best_y - y0), best_d


class MapRoadGraph:
  """Non-blocking topological OSM road graph and intersection solver."""

  def __init__(self, osm_root: Path = DEFAULT_OSM_OFFLINE_ROOT, *,
               async_load: bool = True,
               preloaded_tile: RoadGraphTile | None = None) -> None:
    self.osm_root = Path(osm_root)
    self.async_load = async_load
    self._lock = threading.Lock()
    self._cache: dict[str, RoadGraphTile | None] = {}
    self._loading: set[str] = set()
    self._default_tile: RoadGraphTile | None = preloaded_tile
    if preloaded_tile is not None:
      self._cache[preloaded_tile.tile_key] = preloaded_tile

  @classmethod
  def from_tile_file(cls, tile_path: Path) -> MapRoadGraph:
    tile = load_road_graph_tile(tile_path)
    return cls(osm_root=tile_path.parent, async_load=False, preloaded_tile=tile)

  def _get_tile(self, lat: float, lon: float) -> RoadGraphTile | None:
    if self._default_tile is not None:
      return self._default_tile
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
    tile = load_road_graph_tile(tpath)
    with self._lock:
      self._cache[key] = tile
    return tile

  def _bg_load(self, tpath: Path, key: str) -> None:
    tile = load_road_graph_tile(tpath)
    with self._lock:
      self._cache[key] = tile
      self._loading.discard(key)

  def warm_tile(self, lat: float, lon: float) -> None:
    if math.isfinite(lat) and math.isfinite(lon) and (abs(lat) > 1e-4 or abs(lon) > 1e-4):
      self._get_tile(lat, lon)

  def match_ego_road(
    self,
    lat: float,
    lon: float,
    heading_deg: float,
    *,
    prev_way_id: int | None = None,
    max_lat_dist_m: float = 10.0,
    max_heading_err_deg: float = 38.0,
  ) -> EgoRoadMatch | None:
    """Snap vehicle pose (lat, lon, heading_deg) to the best directed OSM road segment."""
    if not all(math.isfinite(v) for v in (lat, lon, heading_deg)):
      return None
    if abs(lat) < 1e-4 and abs(lon) < 1e-4:
      return None
    tile = self._get_tile(lat, lon)
    if tile is None:
      return None

    best_cost = 1e9
    best: EgoRoadMatch | None = None

    for w_idx in tile.nearby_way_indices(lat, lon):
      w = tile.ways[w_idx]
      if not (w.min_lat - 0.0004 <= lat <= w.max_lat + 0.0004 and
              w.min_lon - 0.0004 <= lon <= w.max_lon + 0.0004):
        continue
      pts = [latlon_to_enu(nlat, nlon, lat, lon) for nlat, nlon in w.nodes]
      lane_off = _compute_lane_offset(w.one_way, w.lanes, w.highway_class)
      hyst_bonus = 1.6 if (prev_way_id is not None and w.way_id == prev_way_id) else 0.0

      for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        seg_len = math.hypot(bx - ax, by - ay)
        if seg_len < 0.2:
          continue
        dist, t, cx, cy = _seg_project(0.0, 0.0, ax, ay, bx, by)
        if dist > max_lat_dist_m:
          continue

        fwd_hdg = bearing_deg_enu(bx - ax, by - ay)
        dirs = [1] if w.one_way else [1, -1]
        for d in dirs:
          r_hdg = fwd_hdg if d == 1 else (fwd_hdg + 180.0) % 360.0
          h_err = wrap_deg(heading_deg - r_hdg)
          if abs(h_err) > max_heading_err_deg:
            continue
          # Signed lateral offset of ego (0,0) relative to directed road centerline (+right, -left)
          rh_rad = math.radians(r_hdg)
          # Rightward unit vector in ENU is (cos(h), -sin(h))
          lat_err = (-cx) * math.cos(rh_rad) + (-cy) * (-math.sin(rh_rad))
          # Prefer snapping when ego sits near the legal right-hand lane (+lane_off)
          lane_dist = abs(lat_err - lane_off)
          cost = 0.65 * lane_dist + 0.35 * dist + 0.12 * abs(h_err) - hyst_bonus
          if cost < best_cost:
            best_cost = cost
            best = EgoRoadMatch(
              way_idx=w_idx,
              way_id=w.way_id,
              seg_idx=i,
              direction=d,
              seg_t=t,
              lat_err_m=lat_err,
              heading_err_deg=h_err,
              road_heading_deg=r_hdg,
              lane_offset_m=lane_off,
              one_way=w.one_way,
            )
    return best

  def find_upcoming_intersection(
    self,
    lat: float,
    lon: float,
    heading_deg: float,
    side: int,
    *,
    prev_way_id: int | None = None,
    min_fwd_m: float = -3.0,
    max_fwd_m: float = 85.0,
    min_turn_deg: float = 40.0,
    max_turn_deg: float = 145.0,
  ) -> IntersectionMatch | None:
    """Walk forward along the map-matched road to locate the nearest topological intersection for `side`."""
    if side not in (-1, 1):
      return None
    tile = self._get_tile(lat, lon)
    if tile is None:
      return None

    ego_match = self.match_ego_road(lat, lon, heading_deg, prev_way_id=prev_way_id)
    if ego_match is None:
      return None

    # Walk forward along ego_match's road (crossing straight way-splits cleanly)
    cur_w_idx = ego_match.way_idx
    cur_dir = ego_match.direction
    w0 = tile.ways[cur_w_idx]

    # Distance from ego projection to the next node ahead along current segment
    p_a = latlon_to_enu(w0.nodes[ego_match.seg_idx][0], w0.nodes[ego_match.seg_idx][1], lat, lon)
    p_b = latlon_to_enu(w0.nodes[ego_match.seg_idx + 1][0], w0.nodes[ego_match.seg_idx + 1][1], lat, lon)
    seg_len = math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1])

    # Also inspect the immediately behind vertex (in case ego rear axle just passed junction node by <= 3 m)
    candidate_nodes: list[tuple[float, int, int, int, float]] = []  # (dist_m, w_idx, node_idx, in_dir, in_hdg_deg)
    if cur_dir == 1:
      back_dist = -ego_match.seg_t * seg_len
      if back_dist >= min_fwd_m:
        candidate_nodes.append((back_dist, cur_w_idx, ego_match.seg_idx, cur_dir, ego_match.road_heading_deg))
      cur_n_idx = ego_match.seg_idx + 1
      dist_acc = (1.0 - ego_match.seg_t) * seg_len
    else:
      back_dist = -(1.0 - ego_match.seg_t) * seg_len
      if back_dist >= min_fwd_m:
        candidate_nodes.append((back_dist, cur_w_idx, ego_match.seg_idx + 1, cur_dir, ego_match.road_heading_deg))
      cur_n_idx = ego_match.seg_idx
      dist_acc = ego_match.seg_t * seg_len

    cur_hdg = ego_match.road_heading_deg
    visited_ways: set[int] = {cur_w_idx}

    for _ in range(80):
      if dist_acc > max_fwd_m:
        break
      candidate_nodes.append((dist_acc, cur_w_idx, cur_n_idx, cur_dir, cur_hdg))

      cw = tile.ways[cur_w_idx]
      nxt = cur_n_idx + cur_dir
      if 0 <= nxt < len(cw.nodes):
        pa = latlon_to_enu(cw.nodes[cur_n_idx][0], cw.nodes[cur_n_idx][1], lat, lon)
        pb = latlon_to_enu(cw.nodes[nxt][0], cw.nodes[nxt][1], lat, lon)
        sd = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        if sd >= 0.2:
          new_hdg = bearing_deg_enu(pb[0] - pa[0], pb[1] - pa[1])
          # Stop walking straight if same way itself bends sharply (>= 45 deg L-corner)
          if abs(wrap_deg(new_hdg - cur_hdg)) >= 45.0:
            break
          cur_hdg = new_hdg
        dist_acc += sd
        cur_n_idx = nxt
        continue

      # Reached end of way: follow straight continuation if one exists
      end_key = cw.node_keys[cur_n_idx]
      best_straight: tuple[float, int, int, int, float] | None = None
      for cand_w_idx, cand_n_idx in tile.adj.get(end_key, ()):
        if cand_w_idx in visited_ways:
          continue
        cand_w = tile.ways[cand_w_idx]
        c_steps = []
        if cand_n_idx + 1 < len(cand_w.nodes):
          c_steps.append(1)
        if cand_n_idx - 1 >= 0 and not cand_w.one_way:
          c_steps.append(-1)
        for cs in c_steps:
          pa = latlon_to_enu(cand_w.nodes[cand_n_idx][0], cand_w.nodes[cand_n_idx][1], lat, lon)
          pb = latlon_to_enu(cand_w.nodes[cand_n_idx + cs][0], cand_w.nodes[cand_n_idx + cs][1], lat, lon)
          sd = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
          if sd < 0.2:
            continue
          nh = bearing_deg_enu(pb[0] - pa[0], pb[1] - pa[1])
          herr = abs(wrap_deg(nh - cur_hdg))
          if herr < 35.0 and (best_straight is None or herr < best_straight[0]):
            best_straight = (herr, cand_w_idx, cand_n_idx, cs, nh)
      if best_straight is None:
        break
      _, cur_w_idx, cur_n_idx, cur_dir, cur_hdg = best_straight
      visited_ways.add(cur_w_idx)
      nxt = cur_n_idx + cur_dir
      pa = latlon_to_enu(tile.ways[cur_w_idx].nodes[cur_n_idx][0], tile.ways[cur_w_idx].nodes[cur_n_idx][1], lat, lon)
      pb = latlon_to_enu(tile.ways[cur_w_idx].nodes[nxt][0], tile.ways[cur_w_idx].nodes[nxt][1], lat, lon)
      dist_acc += math.hypot(pb[0] - pa[0], pb[1] - pa[1])
      cur_n_idx = nxt

    # Evaluate candidate nodes in strict nearest-first order along the ego road
    for dist_m, in_w_idx, in_n_idx, in_dir, approx_in_hdg in candidate_nodes:
      in_w = tile.ways[in_w_idx]
      j_lat, j_lon = in_w.nodes[in_n_idx]
      nkey = in_w.node_keys[in_n_idx]
      adj_list = tile.adj.get(nkey, ())

      # True topological intersection (>= 2 ways meet) OR sharp single-way L-corner (>= 50 deg)
      is_multi_way = len({wi for wi, _ in adj_list}) >= 2

      # Extract true incoming road polyline walking BACKWARD from junction node
      in_back_pts, in_back_len = _extract_polyline_from(
        tile, in_w_idx, in_n_idx, -in_dir, j_lat, j_lon, max_dist_m=45.0, follow_splits=True
      )
      if in_back_len >= 4.0:
        back_hdg, _ = _polyline_heading_at_distance(in_back_pts, 6.0, 20.0)
        true_in_hdg = (back_hdg + 180.0) % 360.0
      else:
        true_in_hdg = approx_in_hdg

      # Collect all legal outgoing branches from this node
      best_branch: tuple[float, int, list[tuple[float, float]], float, float] | None = None
      for cand_w_idx, cand_n_idx in adj_list:
        cand_w = tile.ways[cand_w_idx]
        c_steps = []
        if cand_n_idx + 1 < len(cand_w.nodes):
          c_steps.append(1)
        if cand_n_idx - 1 >= 0 and not cand_w.one_way:
          c_steps.append(-1)
        for cs in c_steps:
          # Skip reversing back down the exact incoming segment
          if cand_w_idx == in_w_idx and cs == -in_dir:
            continue
          # On a single way (no intersecting road), only accept sharp L-corners >= 50 deg
          same_way_corner = (cand_w_idx == in_w_idx and cs == in_dir)
          if same_way_corner and is_multi_way:
            # Check straight continuation isn't misclassified, still allow if genuine L-bend
            pass
          out_pts, out_len = _extract_polyline_from(
            tile, cand_w_idx, cand_n_idx, cs, j_lat, j_lon, max_dist_m=45.0, follow_splits=True
          )
          if out_len < 6.0:
            continue
          out_hdg, sampled_d = _polyline_heading_at_distance(out_pts, 8.0, 22.0)
          if sampled_d < 4.0:
            continue
          turn_deg = wrap_deg(out_hdg - true_in_hdg)
          signed_turn = side * turn_deg
          min_req = max(min_turn_deg, 50.0) if (same_way_corner and not is_multi_way) else min_turn_deg
          if not (min_req <= signed_turn <= max_turn_deg):
            continue
          # Prefer branches closest to a clean 90 deg turn if multiple branches exist at same node
          score = abs(signed_turn - 90.0) + (15.0 if same_way_corner else 0.0)
          if best_branch is None or score < best_branch[0]:
            best_branch = (score, cand_w_idx, out_pts, out_hdg, turn_deg)

      if best_branch is not None:
        _, out_w_idx, out_pts, out_hdg, turn_deg = best_branch
        out_w = tile.ways[out_w_idx]
        in_pts_ordered = tuple(reversed(in_back_pts))
        if len(in_pts_ordered) < 2:
          # Synthesize 25 m straight approach tail along true_in_hdg
          ih = math.radians(true_in_hdg)
          in_pts_ordered = ((-25.0 * math.sin(ih), -25.0 * math.cos(ih)), (0.0, 0.0))

        in_lane_off = _compute_lane_offset(in_w.one_way, in_w.lanes, in_w.highway_class)
        out_lane_off = _compute_lane_offset(out_w.one_way, out_w.lanes, out_w.highway_class)
        side_tag = "R" if side == 1 else "L"
        lat_e5 = int(round(j_lat * 1e5))
        lon_e5 = int(round(j_lon * 1e5))
        ikey = f"{in_w.way_id}:{out_w.way_id}:{lat_e5}:{lon_e5}:{side_tag}"

        return IntersectionMatch(
          intersection_key=ikey,
          side=side,
          j_lat=j_lat,
          j_lon=j_lon,
          in_way_id=in_w.way_id,
          out_way_id=out_w.way_id,
          in_one_way=in_w.one_way,
          out_one_way=out_w.one_way,
          in_highway_class=in_w.highway_class,
          out_highway_class=out_w.highway_class,
          in_lane_offset_m=in_lane_off,
          out_lane_offset_m=out_lane_off,
          in_heading_deg=true_in_hdg,
          out_heading_deg=out_hdg,
          turn_angle_deg=turn_deg,
          dist_to_junction_m=dist_m,
          ego_lat_err_m=ego_match.lat_err_m - in_lane_off,
          in_pts_enu=in_pts_ordered,
          out_pts_enu=tuple(out_pts),
        )

    return None
