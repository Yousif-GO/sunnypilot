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
from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_desire import get_lane_turn_speed_limit_ms, is_right_turn_authorized
from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_v0 import LatControlTorque as LatControlTorqueV0
from openpilot.sunnypilot.selfdrive.controls.lib.osm_turn_planner import OsmTurnGeometry, OsmTurnPlanner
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
    self.turn_confirm = TurnConfirmController()
    self._prev_turn_confirm_phase = TurnConfirmPhase.IDLE
    self._tesla_can_sock = messaging.sub_sock('can') if self.CP.brand == "tesla" else None
    self._tesla_stalk_confirm = False
    self._tesla_stalk_last_t = -math.inf
    self._gps_sock = messaging.sub_sock('gpsLocationExternal')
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
