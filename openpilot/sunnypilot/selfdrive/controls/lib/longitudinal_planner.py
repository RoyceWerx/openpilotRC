"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import time

from openpilot.cereal import messaging, custom
from opendbc.car import structs
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.sunnypilot.selfdrive.controls.lib.e2e_alerts_helper import E2EAlertsHelper
from openpilot.sunnypilot.selfdrive.controls.lib.follow_buffer import FollowBuffer
from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel import CutInAnticipation, StoppedLeadGlide
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.smart_cruise_control import SmartCruiseControl
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.scc_vision_exit import SccVisionExitRelease
from openpilot.sunnypilot.selfdrive.controls.lib.armed_launch import ArmedLaunch
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.slowdown import NavGuidedSlowdown
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_assist import SpeedLimitAssist
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_follow import SpeedLimitFollow
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_resolver import SpeedLimitResolver
from openpilot.sunnypilot.selfdrive.controls.lib.stop_hold import StopHold
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP
from openpilot.sunnypilot.models.helpers import get_active_bundle

LongitudinalPlanSource = custom.LongitudinalPlanSP.LongitudinalPlanSource


class NoCurveSpeed:
  def reset(self):
    pass

  def update(self, model, roll) -> float:
    return 0.0


class LongitudinalPlannerSP:
  dt: float

  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParamsSP, mpc):
    self.events_sp = EventsSP()
    self.resolver = SpeedLimitResolver()
    self.scc = SmartCruiseControl()
    self.nav_guided = NavGuidedSlowdown()
    self.armed_launch = ArmedLaunch()
    self.resolver = SpeedLimitResolver()
    self.sla = SpeedLimitAssist(CP, CP_SP)
    self.slf = SpeedLimitFollow() if CP.brand == "rivian" and CP.openpilotLongitudinalControl else None
    self.generation = int(model_bundle.generation) if (model_bundle := get_active_bundle()) else None
    self.source = LongitudinalPlanSource.cruise
    self.e2e_alerts_helper = E2EAlertsHelper()
    self.openpilot_longitudinal = CP.openpilotLongitudinalControl

    self.output_v_target = 0.
    self.output_a_target = 0.
    self.stop_hold = StopHold()
    self.follow_buffer = FollowBuffer()
    self._armed_launch_hold = False
    self._armed_launch_lead = None
    # Stashed in update_targets; ArmedLaunch.update runs in apply_armed_launch with
    # this frame's planner should_stop (R1S alpha long: cruiseState.standstill is always False).
    self._armed_launch_ctx: dict | None = None
    self._params = Params()
    # Throttle Params disk reads — never hit NavDestination at 20 Hz
    self._nav_dest_cached = False
    self._nav_dest_checked_at = 0.0
    # Soft-release when SCC-Vision hands longitudinalPlan back to cruise/MPC
    self.scc_vision_exit = SccVisionExitRelease()
    # Rivian everyday long feel (regen-first glide + adjacent cut-in). None on other brands.
    rivian_long = CP.brand == "rivian" and CP.openpilotLongitudinalControl
    self.stopped_lead_glide = StoppedLeadGlide(dt=getattr(self, "dt", 0.05)) if rivian_long else None
    self.cutin_anticipation = CutInAnticipation(dt=getattr(self, "dt", 0.05)) if rivian_long else None

  # LongitudinalPlanner assigns this every frame: a release shorter than the debounce keeps the stop
  @property
  def output_should_stop(self) -> bool:
    return self.stop_hold.should_stop

  @output_should_stop.setter
  def output_should_stop(self, should_stop: bool) -> None:
    # Armed launch hold forces stop until explicit driver go-ahead
    if self._armed_launch_hold:
      should_stop = True
    self.stop_hold.update(should_stop)

  def _nav_destination_cached(self) -> bool:
    """Params NavDestination at <= 1 Hz (planner loop must stay zero-I/O at 20 Hz)."""
    now = time.monotonic()
    if now - self._nav_dest_checked_at >= 1.0:
      self._nav_dest_cached = self._params.get("NavDestination") is not None
      self._nav_dest_checked_at = now
    return bool(self._nav_dest_cached)

  def apply_armed_launch(self, a_target: float, should_stop: bool) -> tuple[float, bool]:
    """Apply Level-2 armed-launch hold / capped creep to planner outputs.

    Runs ArmedLaunch.update here (not in update_targets) so we can pass this
    frame's planner should_stop. On R1S alpha longitudinal, cruiseState.standstill
    is always False — arming must key off planner_should_stop.
    """
    ctx = self._armed_launch_ctx
    if ctx is not None:
      self.armed_launch.update(
        ctx["CS"],
        dt=ctx["dt"],
        long_enabled=ctx["long_enabled"],
        long_override=ctx["long_override"],
        nav_route_active=ctx["nav_route_active"],
        nav_stale=ctx["nav_stale"],
        lead=ctx["lead"],
        planner_should_stop=bool(should_stop),
        cruise_standstill=ctx["cruise_standstill"],
      )
    a_out, stop_out = self.armed_launch.apply_to_plan(
      a_target, should_stop, lead=self._armed_launch_lead,
    )
    self._armed_launch_hold = bool(self.armed_launch.hold_stop)
    return a_out, stop_out

  def update_targets(self, sm: messaging.SubMaster, v_ego: float, a_ego: float, v_cruise: float) -> tuple[float, float]:
    CS = sm['carState']
    v_cruise_cluster_kph = min(CS.vCruiseCluster, V_CRUISE_MAX)
    v_cruise_cluster = v_cruise_cluster_kph * CV.KPH_TO_MS

    long_enabled = sm['carControl'].enabled
    long_override = sm['carControl'].cruiseControl.override

    # Capture vision outputs before update so active→inactive can arm soft-release
    prev_vision_v = self.scc.vision.output_v_target
    prev_vision_active = self.scc.vision.is_active

    # Smart Cruise Control
    self.scc.update(sm, long_enabled, long_override, v_ego, a_ego, v_cruise)

    # Arm planner-level SCC-Vision exit soft-release (v ramp + aTarget slew).
    # prev_plan_a is seeded from last_plan_a inside observe_vision (not vision a_target).
    exited = prev_vision_active and not self.scc.vision.is_active
    self.scc_vision_exit.observe_vision(
      vision_active=self.scc.vision.is_active,
      vision_v_target=prev_vision_v if exited else self.scc.vision.output_v_target,
      v_ego=v_ego,
      v_cruise=v_cruise,
      long_enabled=long_enabled,
      long_override=long_override,
      arm_release=exited,
    )

    # Nav-guided pre-turn / pre-exit slowdown (blends with SCC via lowest v_target)
    self.nav_guided.update(sm, long_enabled, long_override, v_ego, a_ego, v_cruise)

    # Armed standstill launch (Drive + 0 mph + active route → wait for stalk/gas go-ahead)
    try:
      nav_seen = bool(sm.seen.get("navInstruction", False)) and bool(sm.valid.get("navInstruction", False))
    except Exception:
      nav_seen = False
    nav_stale = str(getattr(self.nav_guided, "block_reason", "") or "") == "stale_nav"
    # Prefer live navInstruction; fall back to <=1 Hz Params cache (never 20 Hz disk I/O)
    nav_route_active = bool(nav_seen or self._nav_destination_cached())
    lead = None
    try:
      lead = sm['radarState'].leadOne
    except Exception:
      lead = None
    self._armed_launch_lead = lead
    cruise = getattr(CS, "cruiseState", None)
    cruise_standstill = bool(getattr(cruise, "standstill", False)) if cruise is not None else False
    # Defer ArmedLaunch.update to apply_armed_launch so planner_should_stop is this frame's value.
    # Still pass cruise_standstill (PCM cars) alongside planner_should_stop (R1S alpha long).
    self._armed_launch_ctx = {
      "CS": CS,
      "dt": DT_MDL,
      "long_enabled": long_enabled,
      "long_override": long_override,
      "nav_route_active": bool(nav_route_active and not nav_stale),
      "nav_stale": nav_stale,
      "lead": lead,
      "cruise_standstill": cruise_standstill,
    }

    # Speed Limit Resolver
    self.resolver.update(v_ego, sm)

    # Speed Limit Assist
    has_speed_limit = self.resolver.speed_limit_valid or self.resolver.speed_limit_last_valid
    self.sla.update(long_enabled, long_override, v_ego, a_ego, v_cruise_cluster, self.resolver.speed_limit,
                    self.resolver.speed_limit_final_last, has_speed_limit, self.resolver.distance, self.events_sp)

    # EVPilot: Speed Limit Follow (Rivian; replaces Speed Limit Assist there, see speed_limit_follow.py)
    if self.slf is not None:
      self.slf.update(self.sla.assist_selected, long_enabled, v_cruise,
                      self.resolver.speed_limit_final_last if has_speed_limit else 0., self.resolver.is_metric, self.events_sp)

    vision_v, vision_a = self.scc.vision.output_v_target, self.scc.vision.output_a_target
    # While soft-releasing after SCC-Vision exit, keep a constrained v/a in the min-blend
    # so cruise/MPC does not suddenly see full v_cruise (the Dec 29 upward aTarget snap).
    if (release := self.scc_vision_exit.inject_release_target(v_cruise, v_ego)) is not None:
      vision_v, vision_a = release

    targets = {
      LongitudinalPlanSource.cruise: (v_cruise, a_ego),
      LongitudinalPlanSource.sccVision: (vision_v, vision_a),
      LongitudinalPlanSource.sccMap: (self.scc.map.output_v_target, self.scc.map.output_a_target),
      LongitudinalPlanSource.speedLimitAssist: (self.sla.output_v_target, self.sla.output_a_target),
      LongitudinalPlanSource.navGuided: (self.nav_guided.output_v_target, self.nav_guided.output_a_target),
    }

    self.source = min(targets, key=lambda k: targets[k][0])
    self.output_v_target, self.output_a_target = targets[self.source]
    return self.output_v_target, self.output_a_target

  def apply_scc_vision_exit_slew(self, a_target: float, *, long_override: bool = False) -> float:
    """Upward-only slew of final longitudinalPlan.aTarget during SCC-Vision exit handoff."""
    return self.scc_vision_exit.slew_plan_a_target(a_target, long_override=long_override)

  def apply_rivian_long_feel(self, a_target: float, sm: messaging.SubMaster) -> float:
    """Decel-only Rivian comfort overlays (stopped-lead glide + cut-in anticipation).

    Applied after cruise/MPC/e2e min-blend and before SCC-Vision exit slew so any
    downward glide/cut-in cancels upward exit slewing immediately. Never raises accel.
    """
    if self.stopped_lead_glide is None or self.cutin_anticipation is None:
      return float(a_target)

    CS = sm['carState']
    gas_pressed = bool(CS.gasPressed)
    long_override = bool(sm['carControl'].cruiseControl.override)
    long_active = bool(sm['carControl'].longActive)
    # Both alive and valid — valid alone misses a stopped/stale radar publisher
    radar_state_ok = bool(sm.alive.get('radarState', False) and sm.valid.get('radarState', False))

    tracks = None
    radar_tracks_ok = False
    if 'radarTracks' in sm.data:
      radar_tracks_ok = bool(sm.alive.get('radarTracks', False) and sm.valid.get('radarTracks', False))
      if radar_tracks_ok:
        tracks = sm['radarTracks'].points

    a = self.stopped_lead_glide.update(
      a_target,
      v_ego=float(CS.vEgo),
      lead=sm['radarState'].leadOne,
      gas_pressed=gas_pressed,
      long_override=long_override,
      radar_valid=radar_state_ok,
      long_active=long_active,
    )
    a = self.cutin_anticipation.update(
      a,
      v_ego=float(CS.vEgo),
      tracks=tracks,
      gas_pressed=gas_pressed,
      long_override=long_override,
      # Missing radarTracks subscription → treat as not-ok so cut-in stays idle (safe)
      radar_valid=radar_state_ok and radar_tracks_ok,
      long_active=long_active,
    )
    return float(a)

  def _update_curve_speed(self) -> None:
    # with Smart Cruise Control vision on, curve slowdown is its job, not upstream's e2e curve offset
    scc_curves = self.scc.vision.enabled and self.openpilot_longitudinal
    if scc_curves != isinstance(self.curve_speed, NoCurveSpeed):
      self.curve_speed = NoCurveSpeed() if scc_curves else CurveSpeed(self.dt)

  def update(self, sm: messaging.SubMaster) -> None:
    self._update_curve_speed()

    self.events_sp.clear()
    self.e2e_alerts_helper.update(sm, self.events_sp)

    # full buffer while the lead brakes hard at speed or the last solve predicted a collision (see follow_buffer.py)
    self.mpc.follow_buffer_removed = self.follow_buffer.update(self.mpc.x_sol[:, 1], sm['carState'].vEgo,
                                                               sm['radarState'].leadOne, self.mpc.crash_cnt > 0)

  def publish_longitudinal_plan_sp(self, sm: messaging.SubMaster, pm: messaging.PubMaster) -> None:
    plan_sp_send = messaging.new_message('longitudinalPlanSP')

    plan_sp_send.valid = sm.all_checks(service_list=['carState', 'controlsState'])

    longitudinalPlanSP = plan_sp_send.longitudinalPlanSP
    longitudinalPlanSP.longitudinalPlanSource = self.source
    longitudinalPlanSP.vTarget = float(self.output_v_target)
    longitudinalPlanSP.aTarget = float(self.output_a_target)

    # Soft non-startling chime when Auto pre-action countdown starts (before events freeze)
    if self.nav_guided.chime_request:
      self.events_sp.add(custom.OnroadEventSP.EventName.navGuidedPreAction)
    longitudinalPlanSP.events = self.events_sp.to_msg()

    # Smart Cruise Control
    smartCruiseControl = longitudinalPlanSP.smartCruiseControl
    # Vision Control
    sccVision = smartCruiseControl.vision
    sccVision.state = self.scc.vision.state
    sccVision.vTarget = float(self.scc.vision.output_v_target)
    sccVision.aTarget = float(self.scc.vision.output_a_target)
    sccVision.currentLateralAccel = float(self.scc.vision.current_lat_acc)
    sccVision.maxPredictedLateralAccel = float(self.scc.vision.max_pred_lat_acc)
    sccVision.enabled = self.scc.vision.is_enabled
    sccVision.active = self.scc.vision.is_active
    # Map Control
    sccMap = smartCruiseControl.map
    sccMap.state = self.scc.map.state
    sccMap.vTarget = float(self.scc.map.output_v_target)
    sccMap.aTarget = float(self.scc.map.output_a_target)
    sccMap.enabled = self.scc.map.is_enabled
    sccMap.active = self.scc.map.is_active

    # Nav-guided slowdown + HUD cues (+ RiView telemetry; unknown keys ignored by older APKs)
    navGuided = longitudinalPlanSP.navGuided
    navGuided.enabled = self.nav_guided.is_enabled
    navGuided.active = self.nav_guided.is_active
    navGuided.vTarget = float(self.nav_guided.output_v_target)
    navGuided.aTarget = float(self.nav_guided.output_a_target)
    navGuided.awaitingConfirm = bool(self.nav_guided.awaiting_confirm)
    navGuided.aboutToFire = bool(self.nav_guided.about_to_fire)
    navGuided.maneuverDirection = int(self.nav_guided.maneuver_direction)
    navGuided.maneuverDistance = float(self.nav_guided.maneuver_distance)
    navGuided.targetSpeed = float(self.nav_guided.target_speed)
    navGuided.preActionS = float(self.nav_guided.pre_action_s)
    navGuided.turnAngleDeg = float(self.nav_guided.geometry_turn_angle_deg)
    navGuided.maneuverKind = int(self.nav_guided.maneuver_kind)
    navGuided.geometryValid = bool(self.nav_guided.geometry_from_route)
    navGuided.routeSource = str(getattr(self.nav_guided, "route_source", "") or "")
    navGuided.blockReason = str(getattr(self.nav_guided, "block_reason", "none") or "none")
    navGuided.lanePrepActive = bool(getattr(self.nav_guided, "lane_prep_active", False))
    navGuided.launchArmed = bool(getattr(self.armed_launch, "armed", False))
    navGuided.launchActive = bool(getattr(self.armed_launch, "launching", False))

    # Speed Limit
    speedLimit = longitudinalPlanSP.speedLimit
    resolver = speedLimit.resolver
    resolver.speedLimit = float(self.resolver.speed_limit)
    resolver.speedLimitLast = float(self.resolver.speed_limit_last)
    resolver.speedLimitFinal = float(self.resolver.speed_limit_final)
    resolver.speedLimitFinalLast = float(self.resolver.speed_limit_final_last)
    resolver.speedLimitValid = self.resolver.speed_limit_valid
    resolver.speedLimitLastValid = self.resolver.speed_limit_last_valid
    resolver.speedLimitOffset = float(self.resolver.speed_limit_offset)
    resolver.distToSpeedLimit = float(self.resolver.distance)
    resolver.source = self.resolver.source
    assist = speedLimit.assist
    assist.state = self.sla.state
    assist.enabled = self.sla.is_enabled
    assist.active = self.sla.is_active
    assist.vTarget = float(self.sla.output_v_target)
    assist.aTarget = float(self.sla.output_a_target)
    if self.slf is not None:
      follow = speedLimit.follow
      follow.state = self.slf.state
      follow.target = float(self.slf.target)
      follow.keep = float(self.slf.keep)
      follow.counter = self.slf.counter
      follow.confirm = self.slf.confirm

    # E2E Alerts
    e2eAlerts = longitudinalPlanSP.e2eAlerts
    e2eAlerts.greenLightAlert = self.e2e_alerts_helper.green_light_alert
    e2eAlerts.leadDepartAlert = self.e2e_alerts_helper.lead_depart_alert

    pm.send('longitudinalPlanSP', plan_sp_send)
