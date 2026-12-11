"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
import time

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log, custom

from opendbc.car import structs
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.livedelay.helpers import get_lat_delay
from openpilot.sunnypilot.modeld_v2.modeld_base import ModelStateBase
from openpilot.sunnypilot.selfdrive.controls.lib.blinker_pause_lateral import BlinkerPauseLateral
from openpilot.sunnypilot.selfdrive.controls.lib.intersection_calibrator import (
  IntersectionCalibrationStore,
  TurnCalibrationRecorder,
)
from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_desire import (
  get_lane_turn_speed_limit_ms,
  is_right_turn_authorized,
  is_stage2_steer_enabled,
)
from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_v0 import LatControlTorque as LatControlTorqueV0
from openpilot.sunnypilot.selfdrive.controls.lib.map_road_graph import (
  IntersectionMatch,
  MapRoadGraph,
  enu_to_latlon,
  shift_rear_axle_latlon,
)
from openpilot.sunnypilot.selfdrive.controls.lib.map_turn_trajectory import (
  MapTurnCommand,
  MapTurnController,
  MapTurnObservation,
  MapTurnPhase,
  write_map_turn_hud_snapshot,
)
from openpilot.sunnypilot.selfdrive.controls.lib.osm_turn_planner import OsmTurnGeometry, OsmTurnPlanner
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay import (
  RouteReplayCommand,
  RouteReplayController,
  RouteReplayObservation,
  RouteReplayPhase,
  write_replay_desire_snapshot,
  write_replay_hud_snapshot,
)
from openpilot.sunnypilot.selfdrive.controls.lib.route_replay_vision import read_replay_vision_fp
from openpilot.sunnypilot.selfdrive.controls.lib.turn_confirm_controller import (
  TESLA_UI_WARNING_ADDR,
  TESLA_UI_WARNING_CHECKSUM_BASE,
  TurnConfirmCommand,
  TurnConfirmController,
  TurnConfirmObservation,
  TurnConfirmPhase,
  is_tesla_stalk_flash_pull,
)


class ControlsExt(ModelStateBase):
  def __init__(self, CP: structs.CarParams, params: Params):
    ModelStateBase.__init__(self)
    self.CP = CP
    self.params = params
    self._param_update_time: float = 0.0
    self.blinker_pause_lateral = BlinkerPauseLateral()
    self.lane_turn_desire_enabled = self.params.get_bool("LaneTurnDesire")
    self.lane_turn_speed_limit_ms = get_lane_turn_speed_limit_ms(self.params)
    self.stage2_steer_enabled = is_stage2_steer_enabled()
    self.turn_confirm = TurnConfirmController()
    self._prev_turn_confirm_phase = TurnConfirmPhase.IDLE
    self._tesla_can_sock = messaging.sub_sock('can') if self.CP.brand == "tesla" else None
    self._tesla_stalk_confirm = False
    self._tesla_stalk_last_t = -math.inf
    self._gps_sock = messaging.sub_sock('gpsLocationExternal')
    self._gps_sp_sock = messaging.sub_sock('gpsLocationSP')
    self._gps_last_t = -math.inf
    self._gps_lat = 0.0
    self._gps_lon = 0.0
    self._gps_bearing_deg = 0.0
    self._gps_bearing_valid = False
    self._gps_horiz_acc = math.inf
    self._osm_planner = OsmTurnPlanner(async_load=True)
    self._osm_last_query_t = -math.inf
    self._osm_last_side = 0
    self._osm_cached_turn: OsmTurnGeometry | None = None

    # Map-Based Turns v2 (topological road graph + repeated-route calibration + HUD)
    self._pose_lat = 0.0
    self._pose_lon = 0.0
    self._pose_hdg_deg = 0.0
    self._pose_hacc = math.inf
    self._pose_fused = False
    self._pose_valid = False
    self._pose_last_gps_t = -math.inf
    self._map_road_graph = MapRoadGraph(async_load=True)
    self._cal_store = IntersectionCalibrationStore(async_io=True)
    self._cal_recorder = TurnCalibrationRecorder(self._map_road_graph, self._cal_store)
    self.map_turn = MapTurnController()
    self._prev_map_turn_phase = MapTurnPhase.IDLE
    self._map_last_query_t = -math.inf
    self._map_last_side = 0
    self._map_cached_match: IntersectionMatch | None = None
    self._map_prev_way_id: int | None = None
    self._map_hud_last_t = -math.inf
    self._map_hud_was_active = False

    # GPS + SE(2) + Desire Commute Route Replay
    self.route_replay = RouteReplayController()
    self._prev_route_replay_phase = RouteReplayPhase.OFF
    self._route_replay_hud_last_t = -math.inf
    self._route_replay_hud_was_active = False
    self._route_replay_hud_last_toast = ""
    self._route_replay_desire_last_t = -math.inf
    self._route_replay_last_desire = custom.ModelDataV2SP.TurnDirection.none
    self._route_replay_last_suppress = False

    cloudlog.info("controlsd_ext is waiting for CarParamsSP")
    self.CP_SP = messaging.log_from_bytes(params.get("CarParamsSP", block=True), custom.CarParamsSP)
    cloudlog.info("controlsd_ext got CarParamsSP")

    self.sm_services_ext = ['radarState', 'selfdriveStateSP', 'modelDataV2SP']
    self.pm_services_ext = ['carControlSP']

  def initialize_lateral_control(self, lac, CI, dt):
    enforce_torque_control = self.params.get_bool("EnforceTorqueControl")
    torque_versions = self.params.get("TorqueControlTune")
    if not enforce_torque_control:
      if self.CP.lateralTuning.which() == 'torque':
        return LatControlTorqueV0(self.CP, self.CP_SP, CI, dt)  # FIXME-SP: revert when upstream fixes tuning issues with v1
      return lac

    if torque_versions == 0.0:  # v0
      return LatControlTorqueV0(self.CP, self.CP_SP, CI, dt)
    else:
      return lac

  def get_params_sp(self, sm: messaging.SubMaster) -> None:
    if time.monotonic() - self._param_update_time > PARAMS_UPDATE_PERIOD:
      self.blinker_pause_lateral.get_params()
      self.lane_turn_desire_enabled = self.params.get_bool("LaneTurnDesire")
      self.lane_turn_speed_limit_ms = get_lane_turn_speed_limit_ms(self.params)
      self.stage2_steer_enabled = is_stage2_steer_enabled()

      if self.CP.lateralTuning.which() == 'torque':
        self.lat_delay = get_lat_delay(self.params, sm["lateralDelay"].lateralDelay)

      self._param_update_time = time.monotonic()

  def is_right_turn_authorized(self, sm: messaging.SubMaster) -> bool:
    if not (sm.alive['modelDataV2SP'] and sm.valid['modelDataV2SP']):
      return False
    CS = sm['carState']
    return is_right_turn_authorized(
      self.lane_turn_desire_enabled,
      self.lane_turn_speed_limit_ms,
      CS.leftBlinker,
      CS.rightBlinker,
      CS.rightBlindspot,
      CS.vEgo,
    )

  def _poll_tesla_stalk_confirm(self) -> bool:
    """Drain live Party CAN 0x311 UI_warning non-blockingly to detect left-stalk pull-back."""
    can_sock = getattr(self, "_tesla_can_sock", None)
    if can_sock is None:
      return False
    now = time.monotonic()
    saw_pulse = False
    for can_msg in messaging.drain_sock(can_sock, wait_for_one=False):
      for c in can_msg.can:
        if c.src == 0 and c.address == TESLA_UI_WARNING_ADDR:
          dat = bytes(c.dat)
          if len(dat) >= 7 and ((sum(dat[1:7]) + TESLA_UI_WARNING_CHECKSUM_BASE) & 0xFF) == dat[0]:
            self._tesla_stalk_last_t = now
            self._tesla_stalk_confirm = is_tesla_stalk_flash_pull(dat)
            if self._tesla_stalk_confirm:
              saw_pulse = True
    if now - self._tesla_stalk_last_t > 0.5:
      self._tesla_stalk_confirm = False
    return bool(saw_pulse or self._tesla_stalk_confirm)

  def _poll_osm_turn_geometry(self, left_blinker: bool, right_blinker: bool, v_ego: float) -> OsmTurnGeometry | None:
    """Drain gpsLocationExternal non-blockingly, warm offline OSM tile, and query upcoming junction."""
    gps_sock = getattr(self, "_gps_sock", None)
    planner = getattr(self, "_osm_planner", None)
    if gps_sock is None or planner is None:
      return None

    now = time.monotonic()
    for msg in messaging.drain_sock(gps_sock, wait_for_one=False):
      g = msg.gpsLocationExternal
      if g.hasFix and math.isfinite(g.latitude) and math.isfinite(g.longitude):
        self._gps_lat = float(g.latitude)
        self._gps_lon = float(g.longitude)
        self._gps_horiz_acc = float(g.horizontalAccuracy)
        self._gps_last_t = now
        # Hold clean moving heading across full stops and ignore cold-start bearing=0 (bearingAcc=180)
        b_acc = float(g.bearingAccuracyDeg) if math.isfinite(g.bearingAccuracyDeg) else 180.0
        if math.isfinite(g.bearingDeg) and ((float(g.speed) >= 0.6 and b_acc <= 30.0) or (not self._gps_bearing_valid and b_acc <= 45.0)):
          self._gps_bearing_deg = float(g.bearingDeg)
          self._gps_bearing_valid = True
        planner.warm_tile(self._gps_lat, self._gps_lon)

    # Once the actual turn arc starts (or LOCKED), path is frozen — skip redundant map queries mid-turn.
    # Keep 5 Hz queries active during TURN_HOLD_STOP and straight osm_approach so long approaches stay GPS-anchored.
    if (self.turn_confirm.phase == TurnConfirmPhase.LOCKED
        or (self.turn_confirm.phase == TurnConfirmPhase.STEP_ON and self.turn_confirm.turn_arc_started)):
      return self._osm_cached_turn

    side = 1 if (right_blinker and not left_blinker) else (-1 if (left_blinker and not right_blinker) else 0)
    if side == 0 or v_ego > 7.5:
      self._osm_last_side = 0
      self._osm_cached_turn = None
      return None

    # Require fresh, accurate GPS fix with a valid heading (<= 2.0 s old, <= 6.0 m horizontal accuracy)
    if not self._gps_bearing_valid or (now - self._gps_last_t) > 2.0 or self._gps_horiz_acc > 6.0:
      return None

    # Re-query at ~5 Hz while blinker is active & slow (each query is < 0.5 ms)
    if side != self._osm_last_side or (now - self._osm_last_query_t) >= 0.20:
      self._osm_cached_turn = planner.query_upcoming_turn(
        self._gps_lat, self._gps_lon, self._gps_bearing_deg, side,
      )
      self._osm_last_side = side
      self._osm_last_query_t = now
    return self._osm_cached_turn

  @staticmethod
  def _road_edge_y_at_5m(model_v2) -> tuple[float, float, float, float]:
    """Extract left/right road edge lateral offset (m) at x = 5 m and edge stds from modelV2."""
    re = getattr(model_v2, "roadEdges", None)
    stds = getattr(model_v2, "roadEdgeStds", None)
    if not re or len(re) < 2 or not stds or len(stds) < 2:
      return -10.0, 10.0, 10.0, 10.0

    def _at_5m(edge) -> float:
      xs = edge.x
      ys = edge.y
      for i in range(len(xs)):
        if xs[i] >= 5.0:
          return float(ys[i])
      return float(ys[-1]) if len(ys) else 10.0

    return _at_5m(re[0]), _at_5m(re[1]), float(stds[0]), float(stds[1])

  @staticmethod
  def _vision_ego_lane_offset_opt(model_v2) -> float | None:
    """Estimate ego lateral offset from its current real lane center (+right) at x=0, or None if unclear."""
    try:
      lls = model_v2.laneLines
      probs = model_v2.laneLineProbs
      if len(lls) >= 3 and len(probs) >= 3 and float(probs[1]) >= 0.35 and float(probs[2]) >= 0.35:
        if len(lls[1].y) > 0 and len(lls[2].y) > 0:
          center_y = 0.5 * (float(lls[1].y[0]) + float(lls[2].y[0]))
          if math.isfinite(center_y) and abs(center_y) <= 1.2:
            # modelV2 +y = right: if lane center is +0.3m right, ego sits -0.3m left of center
            return -center_y
    except Exception:
      pass
    return None

  @classmethod
  def _vision_ego_lane_offset(cls, model_v2) -> float:
    off = cls._vision_ego_lane_offset_opt(model_v2)
    return 0.0 if off is None else off

  @staticmethod
  def _yaw_rate_rad_s(CS, current_curvature: float, calibrated_pose) -> float:
    yaw_rate = float(CS.vEgo * current_curvature)
    if calibrated_pose is not None:
      imu_yaw = float(calibrated_pose.angular_velocity.yaw)
      if math.isfinite(imu_yaw):
        return imu_yaw
    return yaw_rate

  @staticmethod
  def _imu_yaw_rad(sm: messaging.SubMaster, calibrated_pose) -> float | None:
    if calibrated_pose is None:
      return None
    try:
      dm = sm['deviceMotion']
      if not bool(dm.orientationNED.valid):
        return None
      yaw = float(calibrated_pose.orientation.yaw)
      return yaw if math.isfinite(yaw) else None
    except Exception:
      return None

  def _update_fused_rear_pose(self, dt: float, v_ego: float, yaw_rate_rad_s: float) -> tuple[float, float, float, bool]:
    """Maintain smooth 100 Hz rear-axle (lat, lon, heading_deg) from 20 Hz gpsLocationSP + IMU."""
    now = time.monotonic()
    got_fresh_gps = False

    gps_sp_sock = getattr(self, "_gps_sp_sock", None)
    if gps_sp_sock is not None:
      for msg in messaging.drain_sock(gps_sp_sock, wait_for_one=False):
        g = msg.gpsLocationSP
        if g.hasFix and g.gpsOK and math.isfinite(g.latitude) and math.isfinite(g.longitude) and math.isfinite(g.bearingDeg):
          b_acc = float(g.bearingAccuracyDeg) if math.isfinite(g.bearingAccuracyDeg) else 180.0
          if g.fused or b_acc <= 35.0:
            self._pose_lat = float(g.latitude)
            self._pose_lon = float(g.longitude)
            self._pose_hdg_deg = float(g.bearingDeg) % 360.0
            self._pose_hacc = float(g.horizontalAccuracy) if math.isfinite(g.horizontalAccuracy) else 10.0
            self._pose_fused = bool(g.fused)
            self._pose_valid = True
            self._pose_last_gps_t = now
            got_fresh_gps = True

    # Fallback to raw gpsLocationExternal only if gpsLocationSP is silent (> 1.5 s)
    gps_ext_sock = getattr(self, "_gps_sock", None)
    if gps_ext_sock is not None and (now - getattr(self, "_pose_last_gps_t", -math.inf)) > 1.5:
      for msg in messaging.drain_sock(gps_ext_sock, wait_for_one=False):
        g = msg.gpsLocationExternal
        if g.hasFix and math.isfinite(g.latitude) and math.isfinite(g.longitude):
          b_acc = float(g.bearingAccuracyDeg) if math.isfinite(g.bearingAccuracyDeg) else 180.0
          if math.isfinite(g.bearingDeg) and (float(g.speed) >= 0.6 and b_acc <= 30.0):
            self._pose_lat = float(g.latitude)
            self._pose_lon = float(g.longitude)
            self._pose_hdg_deg = float(g.bearingDeg) % 360.0
            self._pose_hacc = float(g.horizontalAccuracy) if math.isfinite(g.horizontalAccuracy) else 10.0
            self._pose_fused = False
            self._pose_valid = True
            self._pose_last_gps_t = now
            got_fresh_gps = True

    if not getattr(self, "_pose_valid", False) or (now - self._pose_last_gps_t) > 2.5 or self._pose_hacc > 6.5:
      return 0.0, 0.0, 0.0, False

    # Between 20 Hz gpsLocationSP updates (0-50 ms), propagate smoothly at 100 Hz with vEgo + IMU yaw
    if not got_fresh_gps and 0.0 < dt <= 0.1 and math.isfinite(v_ego) and math.isfinite(yaw_rate_rad_s):
      hdg_rad = math.radians(self._pose_hdg_deg)
      mid_hdg = hdg_rad + 0.5 * yaw_rate_rad_s * dt
      de = v_ego * dt * math.sin(mid_hdg)
      dn = v_ego * dt * math.cos(mid_hdg)
      self._pose_lat, self._pose_lon = enu_to_latlon(de, dn, self._pose_lat, self._pose_lon)
      self._pose_hdg_deg = (self._pose_hdg_deg + math.degrees(yaw_rate_rad_s * dt)) % 360.0

    graph = getattr(self, "_map_road_graph", None)
    if graph is not None:
      graph.warm_tile(self._pose_lat, self._pose_lon)

    lever_m = self.map_turn.cfg.gps_to_rear_axle_m
    rear_lat, rear_lon = shift_rear_axle_latlon(self._pose_lat, self._pose_lon, self._pose_hdg_deg, lever_m)
    return rear_lat, rear_lon, self._pose_hdg_deg, True

  def _publish_map_turn_hud(self, cmd: MapTurnCommand, now: float) -> None:
    active = cmd.phase in (MapTurnPhase.APPROACH, MapTurnPhase.TRACKING, MapTurnPhase.DONE)
    if not active and not self._map_hud_was_active:
      return
    phase_changed = cmd.phase != self._prev_map_turn_phase
    if not phase_changed and (now - self._map_hud_last_t) < 0.10:
      return
    self._map_hud_last_t = now
    self._map_hud_was_active = active
    payload = {
      "t": round(now, 3),
      "phase": cmd.phase.name,
      "side": cmd.side.name,
      "dist_m": round(cmd.dist_to_entry_m, 1),
      "cal": cmd.calibrated,
      "cal_n": cmd.cal_count,
      "cte_m": round(cmd.cte_m, 2),
      "pts": [[p[0], p[1]] for p in cmd.hud_ego_pts[:45]] if active else [],
    }
    write_map_turn_hud_snapshot(payload)

  def update_map_turn(self, sm: messaging.SubMaster, dt: float, lat_ready: bool,
                      current_curvature: float, calibrated_pose,
                      *, manual_turns_only: bool = True) -> MapTurnCommand:
    """100 Hz Map-Based Per-Intersection Trajectory Planner, Tracker & Route Calibrator."""
    CS = sm['carState']
    model_v2 = sm['modelV2']
    model_valid = bool(sm.alive['modelV2'] and sm.valid['modelV2'])
    now = time.monotonic()

    yaw_rate_rad_s = float(CS.vEgo * current_curvature)
    if calibrated_pose is not None:
      imu_yaw = float(calibrated_pose.angular_velocity.yaw)
      if math.isfinite(imu_yaw):
        yaw_rate_rad_s = imu_yaw

    rear_lat, rear_lon, heading_deg, pose_valid = self._update_fused_rear_pose(dt, float(CS.vEgo), yaw_rate_rad_s)

    # Passive 5 Hz repeated-route calibration recorder (learns from clean human & DONE turns; never yielded fights)
    recorder = getattr(self, "_cal_recorder", None)
    if recorder is not None and pose_valid:
      allow_rec = True if manual_turns_only else (self.map_turn.phase != MapTurnPhase.YIELDED)
      cal_updated = recorder.update(
        now, rear_lat, rear_lon, heading_deg, float(CS.vEgo),
        self._pose_hacc, self._pose_fused, allow_record=allow_rec,
      )
      if cal_updated is not None:
        cloudlog.info(
          f"map_turn_cal: saved {cal_updated.key} passes={cal_updated.count} pts={len(cal_updated.path_enu)}"
        )

    # Query topological road graph at 5 Hz while blinker ON and not yet locked in TRACKING/DONE
    side = 1 if (CS.rightBlinker and not CS.leftBlinker) else (-1 if (CS.leftBlinker and not CS.rightBlinker) else 0)
    match: IntersectionMatch | None = None
    cal = None
    graph = getattr(self, "_map_road_graph", None)
    store = getattr(self, "_cal_store", None)

    if manual_turns_only or side == 0 or not pose_valid or CS.vEgo > 8.5:
      self._map_last_side = 0
      self._map_cached_match = None
    elif self.map_turn.phase in (MapTurnPhase.TRACKING, MapTurnPhase.DONE):
      match = self._map_cached_match
    elif graph is not None:
      query_period = 0.40 if self._map_cached_match is not None else 0.20
      if side != self._map_last_side or (now - self._map_last_query_t) >= query_period:
        self._map_cached_match = graph.find_upcoming_intersection(
          rear_lat, rear_lon, heading_deg, side, prev_way_id=self._map_prev_way_id,
        )
        if self._map_cached_match is not None:
          self._map_prev_way_id = self._map_cached_match.in_way_id
        self._map_last_side = side
        self._map_last_query_t = now
      match = self._map_cached_match

    if match is not None and store is not None:
      cal = store.get(match.intersection_key)

    le_y5, re_y5, le_std, re_std = self._road_edge_y_at_5m(model_v2)
    vis_off = self._vision_ego_lane_offset(model_v2) if model_valid else 0.0

    obs = MapTurnObservation(
      dt=dt,
      enabled=bool(self.lane_turn_desire_enabled and not manual_turns_only),
      lat_ready=bool(lat_ready),
      v_ego=float(CS.vEgo),
      yaw_rate_rad_s=yaw_rate_rad_s,
      current_curvature=float(current_curvature),
      left_blinker=bool(CS.leftBlinker),
      right_blinker=bool(CS.rightBlinker),
      left_blindspot=bool(CS.leftBlindspot),
      right_blindspot=bool(CS.rightBlindspot),
      steering_pressed=bool(CS.steeringPressed),
      steering_torque=float(CS.steeringTorque),
      model_curvature=float(model_v2.action.desiredCurvature),
      model_valid=model_valid,
      rear_lat=rear_lat,
      rear_lon=rear_lon,
      heading_deg=heading_deg,
      pose_valid=pose_valid,
      intersection_match=match,
      calibration=cal,
      left_road_edge_y5=le_y5,
      right_road_edge_y5=re_y5,
      left_road_edge_std=le_std,
      right_road_edge_std=re_std,
      vision_lane_center_y0=vis_off,
    )
    cmd = self.map_turn.step(obs)
    self._publish_map_turn_hud(cmd, now)

    if cmd.phase != self._prev_map_turn_phase:
      src = f"CAL({cmd.cal_count})" if cmd.calibrated else "OSM"
      key_tag = f" key={cmd.intersection_key} src={src} dist={cmd.dist_to_entry_m:.1f}m" if cmd.intersection_key else ""
      cloudlog.info(
        f"map_turn: {self._prev_map_turn_phase.name} -> {cmd.phase.name} "
        f"[{cmd.side.name}] ({cmd.reason}) yaw={cmd.total_yaw_deg:.1f}deg cte={cmd.cte_m:+.2f}m "
        f"v={CS.vEgo * 3.6:.1f}kph{key_tag}"
      )
      self._prev_map_turn_phase = cmd.phase
    return cmd

  @staticmethod
  def _road_edge_opening_deltas(model_v2) -> tuple[float | None, float | None]:
    """Extract left/right road-edge flare (`|y(x>=18m)| - |y(x>=3m)|`) for longitudinal corner localization."""
    re = getattr(model_v2, "roadEdges", None)
    stds = getattr(model_v2, "roadEdgeStds", None)
    if not re or len(re) < 2 or not stds or len(stds) < 2:
      return None, None

    def _delta(edge, sign: float) -> float | None:
      xs = edge.x
      ys = edge.y
      y_near = None
      y_far = None
      for i in range(len(xs)):
        xv = float(xs[i])
        if y_near is None and xv >= 3.0:
          y_near = float(ys[i])
        if y_far is None and xv >= 18.0:
          y_far = float(ys[i])
          break
      if y_near is None or y_far is None or not (math.isfinite(y_near) and math.isfinite(y_far)):
        return None
      return sign * (y_far - y_near)

    l_open = _delta(re[0], -1.0) if float(stds[0]) <= 1.8 else None
    r_open = _delta(re[1], 1.0) if float(stds[1]) <= 1.8 else None
    return l_open, r_open

  def _publish_route_replay_hud(self, cmd: RouteReplayCommand, now: float) -> None:
    active = (cmd.phase != RouteReplayPhase.OFF) or bool(cmd.toast)
    if not active and not self._route_replay_hud_was_active:
      return
    phase_changed = cmd.phase != self._prev_route_replay_phase
    toast_changed = cmd.toast != self._route_replay_hud_last_toast
    if not phase_changed and not toast_changed and (now - self._route_replay_hud_last_t) < 0.10:
      return
    self._route_replay_hud_last_t = now
    self._route_replay_hud_was_active = active
    self._route_replay_hud_last_toast = cmd.toast
    payload = {
      "t": round(now, 3),
      "phase": cmd.phase.name,
      "mode": cmd.mode,
      "source_mode": cmd.source_mode,
      "side": cmd.side.name,
      "dist_m": round(cmd.dist_to_entry_m, 1),
      "cte_m": round(cmd.cte_m, 2),
      "bias_m": round(cmd.lat_bias_m, 2),
      "lon_bias_m": round(cmd.lon_bias_m, 2),
      "cal_passes": int(cmd.cal_passes),
      "turn_id": int(cmd.turn_id),
      "rec_dist_m": round(cmd.rec_distance_m, 0),
      "rec_turns": int(cmd.rec_turns),
      "route_name": cmd.route_name,
      "avail_r_m": round(cmd.avail_right_m, 1) if cmd.avail_right_m is not None else None,
      "avail_l_m": round(cmd.avail_left_m, 1) if cmd.avail_left_m is not None else None,
      "toast": cmd.toast,
      "bank_turns": int(cmd.bank_turns_count),
      "bank_cells": int(cmd.bank_cells_count),
      "shadow_only": bool(cmd.active_shadow_only),
      "pts": [[p[0], p[1]] for p in cmd.hud_ego_pts[:45]] if active else [],
    }
    write_replay_hud_snapshot(payload)

  def update_route_replay(self, sm: messaging.SubMaster, dt: float, lat_ready: bool,
                          current_curvature: float, calibrated_pose,
                          driver_override: bool, lat_active: bool = False) -> RouteReplayCommand:
    """100 Hz GPS + SE(2) + Vision Turn Bank & Commute Route Record/Replay."""
    CS = sm['carState']
    model_v2 = sm['modelV2']
    model_valid = bool(sm.alive['modelV2'] and sm.valid['modelV2'])
    now = time.monotonic()

    st = self.route_replay.sync_state_from_disk(now)
    yaw_rate_rad_s = self._yaw_rate_rad_s(CS, current_curvature, calibrated_pose)
    imu_yaw_rad = self._imu_yaw_rad(sm, calibrated_pose)
    rear_lat, rear_lon, heading_deg, pose_valid = self._update_fused_rear_pose(dt, float(CS.vEgo), yaw_rate_rad_s)
    le_y5, re_y5, le_std, re_std = self._road_edge_y_at_5m(model_v2)
    le_open, re_open = self._road_edge_opening_deltas(model_v2) if model_valid else (None, None)
    vis_fp = read_replay_vision_fp(now=now) if (
      self.route_replay.is_recording_or_active() or st.get("recording") or st.get("mode", "off") != "off" or st.get("auto_learn", True)
    ) else None

    obs = RouteReplayObservation(
      dt=dt,
      mode=str(st.get("mode", "off")),
      lat_ready=bool(lat_ready),
      v_ego=float(CS.vEgo),
      yaw_rate_rad_s=yaw_rate_rad_s,
      current_curvature=float(current_curvature),
      steering_angle_deg=float(CS.steeringAngleDeg),
      left_blinker=bool(CS.leftBlinker),
      right_blinker=bool(CS.rightBlinker),
      left_blindspot=bool(CS.leftBlindspot),
      right_blindspot=bool(CS.rightBlindspot),
      driver_override=bool(driver_override),
      model_curvature=float(model_v2.action.desiredCurvature),
      model_valid=model_valid,
      rear_lat=rear_lat,
      rear_lon=rear_lon,
      heading_deg=heading_deg,
      hacc_m=float(self._pose_hacc),
      gps_fused=bool(self._pose_fused),
      pose_valid=pose_valid,
      lane_y0_m=self._vision_ego_lane_offset_opt(model_v2) if model_valid else None,
      left_road_edge_y5=le_y5,
      right_road_edge_y5=re_y5,
      left_road_edge_std=le_std,
      right_road_edge_std=re_std,
      left_road_edge_open_delta=le_open,
      right_road_edge_open_delta=re_open,
      vision_fp=vis_fp,
      imu_yaw_rad=imu_yaw_rad,
      lat_active=bool(lat_active),
    )
    cmd = self.route_replay.step(obs)
    self._publish_route_replay_hud(cmd, now)

    des_active = cmd.desire_dir != custom.ModelDataV2SP.TurnDirection.none
    state_changed = (
      des_active != (self._route_replay_last_desire != custom.ModelDataV2SP.TurnDirection.none)
      or cmd.desire_dir != self._route_replay_last_desire
      or cmd.suppress_stage2 != self._route_replay_last_suppress
    )
    if state_changed or ((des_active or cmd.suppress_stage2) and (now - self._route_replay_desire_last_t) >= 0.20):
      write_replay_desire_snapshot(cmd.desire_dir, des_active, now=now, suppress_stage2=cmd.suppress_stage2)
      self._route_replay_last_desire = cmd.desire_dir
      self._route_replay_last_suppress = cmd.suppress_stage2
      self._route_replay_desire_last_t = now

    if cmd.phase != self._prev_route_replay_phase:
      cloudlog.info(
        f"route_replay: {self._prev_route_replay_phase.name} -> {cmd.phase.name} "
        f"[mode={cmd.mode} side={cmd.side.name}] ({cmd.reason}) turn={cmd.turn_id} "
        f"dist={cmd.dist_to_entry_m:.1f}m cte={cmd.cte_m:+.2f}m bias={cmd.lat_bias_m:+.2f}m "
        f"lon_bias={cmd.lon_bias_m:+.2f}m yaw={cmd.total_yaw_deg:.1f}deg v={CS.vEgo * 3.6:.1f}kph"
      )
      self._prev_route_replay_phase = cmd.phase
    return cmd

  def update_turn_confirm(self, sm: messaging.SubMaster, dt: float, lat_ready: bool,
                          current_curvature: float, calibrated_pose) -> TurnConfirmCommand:
    CS = sm['carState']
    model_v2 = sm['modelV2']
    model_valid = bool(sm.alive['modelV2'] and sm.valid['modelV2'])
    stalk_confirm = self._poll_tesla_stalk_confirm()
    osm_turn = self._poll_osm_turn_geometry(bool(CS.leftBlinker), bool(CS.rightBlinker), float(CS.vEgo))
    le_y5, re_y5, le_std, re_std = self._road_edge_y_at_5m(model_v2)

    # Prefer calibrated 100 Hz IMU yaw rate (+ = right, - = left); fallback to kinematic v * curvature
    yaw_rate_rad_s = float(CS.vEgo * current_curvature)
    if calibrated_pose is not None:
      imu_yaw = float(calibrated_pose.angular_velocity.yaw)
      if math.isfinite(imu_yaw):
        yaw_rate_rad_s = imu_yaw

    probs = model_v2.laneLineProbs
    lane_prob_max = max(float(probs[1]), float(probs[2])) if len(probs) >= 3 else 0.0
    ystd = model_v2.position.yStd
    pos_ystd10 = float(ystd[10]) if len(ystd) > 10 else math.inf

    obs = TurnConfirmObservation(
      dt=dt,
      enabled=bool(self.lane_turn_desire_enabled),
      lat_ready=bool(lat_ready),
      v_ego=float(CS.vEgo),
      yaw_rate_rad_s=yaw_rate_rad_s,
      current_curvature=float(current_curvature),
      left_blinker=bool(CS.leftBlinker),
      right_blinker=bool(CS.rightBlinker),
      left_blindspot=bool(CS.leftBlindspot),
      right_blindspot=bool(CS.rightBlindspot),
      steering_pressed=bool(CS.steeringPressed),
      steering_torque=float(CS.steeringTorque),
      model_curvature=float(model_v2.action.desiredCurvature),
      model_valid=model_valid,
      lane_prob_max=lane_prob_max,
      pos_ystd10=pos_ystd10,
      stalk_confirm=stalk_confirm,
      osm_turn=osm_turn,
      left_road_edge_y5=le_y5,
      right_road_edge_y5=re_y5,
      left_road_edge_std=le_std,
      right_road_edge_std=re_std,
    )
    cmd = self.turn_confirm.step(obs)
    if cmd.phase != self._prev_turn_confirm_phase:
      osm_tag = (
        f" osm=(fwd={osm_turn.junction_fwd_m:.1f}m,ang={osm_turn.exit_heading_deg:+.0f}deg)"
        if osm_turn is not None and cmd.phase in (TurnConfirmPhase.STEP_ON, TurnConfirmPhase.TURN_HOLD_STOP)
        else ""
      )
      cloudlog.info(
        f"turn_confirm: {self._prev_turn_confirm_phase.name} -> {cmd.phase.name} "
        f"[{cmd.side.name}] ({cmd.reason}) yaw={cmd.total_yaw_deg:.1f}deg step={cmd.step_index} v={CS.vEgo * 3.6:.1f}kph{osm_tag}"
      )
      self._prev_turn_confirm_phase = cmd.phase
    return cmd

  def get_lat_active(self, sm: messaging.SubMaster, ignore_blinker: bool = False) -> bool:
    if not ignore_blinker and self.blinker_pause_lateral.update(sm['carState']):
      return False

    ss_sp = sm['selfdriveStateSP']
    if ss_sp.mads.available:
      return bool(ss_sp.mads.active)

    # MADS not available, use stock state to engage
    return bool(sm['selfdriveState'].active)

  @staticmethod
  def get_lead_data(_lead, src: log.RadarState.LeadData) -> None:
    _lead.dRel = src.dRel
    _lead.yRel = src.yRel
    _lead.vRel = src.vRel
    _lead.aRel = src.deprecated.aRel
    _lead.vLead = src.vLead
    _lead.dPath = src.deprecated.dPath
    _lead.vLat = src.deprecated.vLat
    _lead.vLeadK = src.vLeadK
    _lead.aLeadK = src.aLeadK
    _lead.fcw = src.deprecated.fcw
    _lead.status = src.present
    _lead.aLeadTau = src.aLeadTau
    _lead.modelProb = src.modelProb
    _lead.radar = src.radar
    _lead.radarTrackId = src.radarTrackId

  def state_control_ext(self, sm: messaging.SubMaster) -> custom.CarControlSP:
    CC_SP = custom.CarControlSP.new_message()

    self.get_lead_data(CC_SP.leadOne, sm['radarState'].leadOne)
    self.get_lead_data(CC_SP.leadTwo, sm['radarState'].leadTwo)

    # MADS state
    mads_src = sm['selfdriveStateSP'].mads
    CC_SP.mads.state = mads_src.state
    CC_SP.mads.enabled = mads_src.enabled
    CC_SP.mads.active = mads_src.active
    CC_SP.mads.available = mads_src.available

    # ICBM state
    icbm_src = sm['selfdriveStateSP'].intelligentCruiseButtonManagement
    CC_SP.intelligentCruiseButtonManagement.state = icbm_src.state
    CC_SP.intelligentCruiseButtonManagement.sendButton = icbm_src.sendButton
    CC_SP.intelligentCruiseButtonManagement.vTarget = icbm_src.vTarget

    return CC_SP

  @staticmethod
  def publish_ext(CC_SP: custom.CarControlSP, sm: messaging.SubMaster, pm: messaging.PubMaster) -> None:
    cc_sp_send = messaging.new_message('carControlSP')
    cc_sp_send.valid = sm['carState'].canValid
    cc_sp_send.carControlSP = CC_SP

    pm.send('carControlSP', cc_sp_send)

  def run_ext(self, sm: messaging.SubMaster, pm: messaging.PubMaster) -> None:
    CC_SP = self.state_control_ext(sm)
    self.publish_ext(CC_SP, sm, pm)
