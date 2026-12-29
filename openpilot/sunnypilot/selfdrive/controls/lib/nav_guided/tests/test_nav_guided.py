"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from __future__ import annotations

import math

import numpy as np

from openpilot.cereal import log, custom
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper, LaneChangeState
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeMode
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.helpers import (
  NavGuidedTriggerMode,
  NavManeuverKind,
  NavManeuverSide,
  parse_nav_maneuver,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.geometry import (
  analyze_route_geometry,
  fallback_geometry,
  target_speed_from_geometry,
  TURN_SPEED_MAX,
  EXIT_SPEED_MIN,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.slowdown import (
  EXIT_SLOWDOWN_START_M,
  EXIT_TARGET_SPEED,
  RELEASE_ACCEL,
  TARGET_ACCEL_MIN,
  TURN_SLOWDOWN_START_M,
  TURN_TARGET_SPEED,
  compute_nav_slowdown_target,
  NavGuidedSlowdown,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.desire import NavGuidedDesire, EXIT_BEARING_COMPLETE_FRAC

TurnDirection = custom.ModelDataV2SP.TurnDirection
LaneChangeDirection = log.LaneChangeDirection

# Rough meters-per-degree at mid latitudes for synthetic routes
M_PER_DEG_LAT = 111320.0


class DummyCarState:
  def __init__(self, vEgo=0., leftBlinker=False, rightBlinker=False, leftBlindspot=False, rightBlindspot=False,
               steeringPressed=False, steeringTorque=0., brakePressed=False, steeringAngleDeg=0.):
    self.vEgo = vEgo
    self.steeringAngleDeg = steeringAngleDeg
    self.leftBlinker = leftBlinker
    self.rightBlinker = rightBlinker
    self.leftBlindspot = leftBlindspot
    self.rightBlindspot = rightBlindspot
    self.steeringPressed = steeringPressed
    self.steeringTorque = steeringTorque
    self.brakePressed = brakePressed


class DummyNav:
  def __init__(self, maneuverType="", maneuverModifier="", maneuverDistance=0.):
    self.maneuverType = maneuverType
    self.maneuverModifier = maneuverModifier
    self.maneuverDistance = maneuverDistance


class FakeSM:
  """Minimal SubMaster stand-in for NavGuidedSlowdown unit tests."""

  def __init__(self, nav: DummyNav, recv_time: float, *, seen: bool = True, valid: bool = True,
               car_state: DummyCarState | None = None):
    self.seen = {"navInstruction": seen, "navRoute": False, "gpsLocation": False, "gpsLocationExternal": False}
    self.valid = {"navInstruction": valid, "navRoute": False, "gpsLocation": False, "gpsLocationExternal": False}
    self.recv_time = {"navInstruction": recv_time, "navRoute": 0.0, "gpsLocation": 0.0, "gpsLocationExternal": 0.0}
    self._nav = nav
    self._cs = car_state or DummyCarState(vEgo=20.)

  def __getitem__(self, key):
    if key == "carState":
      return self._cs
    if key == "navInstruction":
      return self._nav
    raise KeyError(key)


def enable_nav_guided(mode: NavGuidedTriggerMode = NavGuidedTriggerMode.BLINKER_CONFIRM):
  params = Params()
  params.put_bool("NavGuidedDriving", True)
  params.put("NavGuidedTriggerMode", int(mode))
  params.put_bool("LaneTurnDesire", True)
  params.put("LaneTurnValue", 20.0)
  params.put("AutoLaneChangeTimer", int(AutoLaneChangeMode.NUDGE))


def _polyline_right_angle(n_arm: int = 8) -> tuple[np.ndarray, float, float, float]:
  """Northbound then eastbound 90° right turn. Ego near the corner approach."""
  # Build in local meters then convert to lon/lat around (0, 0)
  north = np.linspace(-80.0, 0.0, n_arm)
  east = np.linspace(0.0, 80.0, n_arm)
  xy = np.vstack([
    np.column_stack([np.zeros(n_arm), north]),
    np.column_stack([east[1:], np.zeros(n_arm - 1)]),
  ])
  # lon = east / (M_PER_DEG * cos(lat)), lat = north / M_PER_DEG
  lat = xy[:, 1] / M_PER_DEG_LAT
  lon = xy[:, 0] / M_PER_DEG_LAT
  route = np.column_stack([lon, lat])
  # Ego 40 m before the corner on the approach
  ego_lat = -40.0 / M_PER_DEG_LAT
  ego_lon = 0.0
  maneuver_distance = 40.0
  return route, ego_lon, ego_lat, maneuver_distance


def _polyline_gentle_fork(angle_deg: float = 35.0, n: int = 12) -> tuple[np.ndarray, float, float, float]:
  """Gentle bearing change approximating a highway fork."""
  ahead = np.linspace(0.0, 150.0, n)
  rad = math.radians(angle_deg)
  # First half straight north, second half at angle_deg to the right
  mid = n // 2
  xy = np.zeros((n, 2))
  xy[:mid, 1] = ahead[:mid]
  # Continue from mid along angled direction
  for i in range(mid, n):
    d = ahead[i] - ahead[mid - 1]
    xy[i, 0] = d * math.sin(rad)
    xy[i, 1] = ahead[mid - 1] + d * math.cos(rad)
  lat = xy[:, 1] / M_PER_DEG_LAT
  lon = xy[:, 0] / M_PER_DEG_LAT
  route = np.column_stack([lon, lat])
  ego_lat = 10.0 / M_PER_DEG_LAT
  ego_lon = 0.0
  maneuver_distance = 60.0
  return route, ego_lon, ego_lat, maneuver_distance


class TestParseNavManeuver(OpenpilotTestCase):
  @parameterized.expand([
    ("turn", "left", 50., NavManeuverKind.TURN, NavManeuverSide.LEFT),
    ("turn", "right", 40., NavManeuverKind.TURN, NavManeuverSide.RIGHT),
    ("turn", "sharp left", 30., NavManeuverKind.TURN, NavManeuverSide.LEFT),
    ("end of road", "right", 20., NavManeuverKind.TURN, NavManeuverSide.RIGHT),
    ("off ramp", "right", 120., NavManeuverKind.EXIT, NavManeuverSide.RIGHT),
    ("fork", "slight left", 200., NavManeuverKind.EXIT, NavManeuverSide.LEFT),
    ("notification", "slight right", 180., NavManeuverKind.EXIT, NavManeuverSide.RIGHT),
    ("continue", "straight", 100., NavManeuverKind.NONE, NavManeuverSide.NONE),
    ("turn", "straight", 50., NavManeuverKind.NONE, NavManeuverSide.NONE),
    ("", "left", 50., NavManeuverKind.NONE, NavManeuverSide.NONE),
    ("turn", "left", -1., NavManeuverKind.NONE, NavManeuverSide.NONE),
    (None, None, None, NavManeuverKind.NONE, NavManeuverSide.NONE),
  ])
  def test_parse(self, mtype, modifier, distance, kind, side):
    m = parse_nav_maneuver(mtype, modifier, distance)
    assert m.kind == kind
    assert m.side == side


class TestRouteGeometry(OpenpilotTestCase):
  def test_ninety_degree_turn(self):
    route, lon, lat, dist = _polyline_right_angle()
    geom = analyze_route_geometry(route, lon, lat, dist)
    assert geom.valid
    assert geom.from_route
    assert geom.abs_turn_angle_deg > 70.0
    assert geom.curvature > 0.01
    v = target_speed_from_geometry(NavManeuverKind.TURN, geom, "right")
    assert v <= TURN_SPEED_MAX
    assert v < 20.0 * CV.MPH_TO_MS  # tight turn → slower than a gentle one

  def test_gentle_highway_fork(self):
    route, lon, lat, dist = _polyline_gentle_fork(35.0)
    geom = analyze_route_geometry(route, lon, lat, dist)
    assert geom.valid
    assert geom.abs_turn_angle_deg < 55.0
    v_exit = target_speed_from_geometry(NavManeuverKind.EXIT, geom, "slight right")
    assert v_exit >= EXIT_SPEED_MIN
    # Gentle fork should stay well above a fixed 40 mph dump
    assert v_exit >= 40.0 * CV.MPH_TO_MS - 1e-3

  def test_sparse_polyline_falls_back(self):
    sparse = np.array([[0.0, 0.0], [0.001, 0.001]])
    geom = analyze_route_geometry(sparse, 0.0, 0.0, 40.0)
    assert not geom.valid
    fb = fallback_geometry(NavManeuverKind.TURN, "sharp right")
    assert fb.valid and not fb.from_route
    assert fb.abs_turn_angle_deg >= 90.0

  def test_missing_route_falls_back(self):
    geom = analyze_route_geometry(None, None, None, 40.0)
    assert not geom.valid
    v = target_speed_from_geometry(NavManeuverKind.TURN, fallback_geometry(NavManeuverKind.TURN, "left"), "left")
    assert 5.0 * CV.MPH_TO_MS <= v <= 25.0 * CV.MPH_TO_MS

  def test_curvature_speed_sharp_slower_than_gentle(self):
    sharp = fallback_geometry(NavManeuverKind.TURN, "sharp right")
    gentle = fallback_geometry(NavManeuverKind.TURN, "slight right")
    v_sharp = target_speed_from_geometry(NavManeuverKind.TURN, sharp, "sharp right")
    v_gentle = target_speed_from_geometry(NavManeuverKind.TURN, gentle, "slight right")
    assert v_sharp < v_gentle


class TestNavSlowdown(OpenpilotTestCase):
  def test_no_slowdown_far_away(self):
    v_t, a_t = compute_nav_slowdown_target(30., 0., TURN_SLOWDOWN_START_M + 50., TURN_TARGET_SPEED, TURN_SLOWDOWN_START_M)
    assert v_t == V_CRUISE_UNSET
    assert a_t == 0.0

  def test_no_slowdown_already_slow(self):
    v_t, a_t = compute_nav_slowdown_target(TURN_TARGET_SPEED - 1., 0., 80., TURN_TARGET_SPEED, TURN_SLOWDOWN_START_M)
    assert v_t == V_CRUISE_UNSET

  def test_comfortable_decel_bounds(self):
    v_ego = 25.0
    v_t, a_t = compute_nav_slowdown_target(v_ego, 0., 100., TURN_TARGET_SPEED, TURN_SLOWDOWN_START_M)
    assert v_t < v_ego
    assert v_t != V_CRUISE_UNSET
    assert a_t >= TARGET_ACCEL_MIN - 1e-6
    assert a_t <= 0.0

  def test_exit_window_extends_beyond_turn(self):
    v_ego = 30.0
    v_turn, _ = compute_nav_slowdown_target(v_ego, 0., 250., TURN_TARGET_SPEED, TURN_SLOWDOWN_START_M)
    v_exit, _ = compute_nav_slowdown_target(v_ego, 0., 250., EXIT_TARGET_SPEED, EXIT_SLOWDOWN_START_M)
    assert v_turn == V_CRUISE_UNSET
    assert v_exit != V_CRUISE_UNSET
    assert v_exit >= EXIT_TARGET_SPEED - 1e-3

  def test_missing_nav_falls_back(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    sm = FakeSM(DummyNav(), recv_time=0.0, seen=False, valid=False)
    ctrl.update(sm, long_enabled=True, long_override=False, v_ego=20., a_ego=0., v_cruise=25., now=100.0)
    assert not ctrl.is_active
    assert ctrl.output_v_target == V_CRUISE_UNSET

  def test_stale_nav_ramps_out(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    # First: active slowdown with fresh nav
    sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=20.))
    ctrl.update(sm, True, False, 20., 0., 25., now=100.0)
    assert ctrl.is_active
    prev_v = ctrl.output_v_target
    # Then: stale nav — must ramp via RELEASE_ACCEL, not snap to unset
    sm_stale = FakeSM(DummyNav("turn", "right", 90.), recv_time=90.0, car_state=DummyCarState(vEgo=20.))
    ctrl.update(sm_stale, True, False, 20., 0., 25., now=100.0)
    assert not ctrl.is_active
    assert ctrl._releasing
    assert ctrl.output_v_target != V_CRUISE_UNSET
    assert ctrl.output_a_target == RELEASE_ACCEL
    assert ctrl.output_v_target >= prev_v - 1e-3

  def test_active_turn_slowdown(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=20.))
    ctrl.update(sm, True, False, 20., 0., 25., now=100.0)
    assert ctrl.is_active
    assert ctrl.output_v_target < 25.
    assert ctrl.output_a_target >= TARGET_ACCEL_MIN - 1e-6
    assert ctrl.target_speed > 0.


class TestNavDesire(OpenpilotTestCase):
  def _desire(self, mode=NavGuidedTriggerMode.BLINKER_CONFIRM):
    enable_nav_guided(mode)
    d = NavGuidedDesire()
    d.enabled = True
    d.trigger_mode = mode
    d.frame = 1
    return d

  def test_default_trigger_mode_param(self):
    params = Params()
    raw = params.get("NavGuidedTriggerMode", return_default=True)
    assert int(raw) == int(NavGuidedTriggerMode.BLINKER_CONFIRM)
    assert params.get_bool("NavGuidedDriving") is False
    assert int(NavGuidedTriggerMode.AUTO) == 1
    assert int(NavGuidedTriggerMode.HANDS_FREE) == int(NavGuidedTriggerMode.AUTO)

  def test_blinker_confirm_turn_waits_for_blinker(self):
    d = self._desire(NavGuidedTriggerMode.BLINKER_CONFIRM)
    nav = DummyNav("turn", "left", 50.)
    cs = DummyCarState(vEgo=8., leftBlinker=False)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none

    cs.leftBlinker = True
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.turnLeft

  def test_auto_turn_fires(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("turn", "right", 40.)
    cs = DummyCarState(vEgo=7.)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.turnRight
    assert d.auto_turn

  def test_turn_blindspot_blocks(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7., leftBlindspot=True)
    d.update(cs, True, nav, blindspot_left=True, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none

  def test_brake_tap_does_not_latch_suppress(self):
    """Tapping brake for a red light must not permanently kill the turn."""
    d = self._desire(NavGuidedTriggerMode.BLINKER_CONFIRM)
    nav = DummyNav("turn", "left", 40.)
    # Approach with blinker
    cs = DummyCarState(vEgo=7., leftBlinker=True)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.turnLeft
    # Brake tap
    cs.brakePressed = True
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none
    assert not d._suppressed
    # Release brake — turn should resume with blinker still on
    cs.brakePressed = False
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.turnLeft

  def test_brake_then_blinker_rising_rearms(self):
    """After opposite-blinker cancel, a matching blinker rising edge re-arms."""
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7.)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.turnLeft
    # Opposite blinker cancels and latches
    cs.rightBlinker = True
    d.update(cs, True, nav, nav_fresh=True)
    assert d._suppressed
    assert d.turn_direction == TurnDirection.none
    # Clear opposite, then rising matching blinker re-arms
    cs.rightBlinker = False
    d.update(cs, True, nav, nav_fresh=True)
    cs.leftBlinker = True
    d.update(cs, True, nav, nav_fresh=True)
    assert not d._suppressed
    assert d.turn_direction == TurnDirection.turnLeft

  def test_driver_override_opposite_blinker(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7., rightBlinker=True)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none
    assert d._suppressed

  def test_stale_nav_no_desire(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7.)
    d.update(cs, True, nav, nav_fresh=False)
    assert d.turn_direction == TurnDirection.none

  def test_exit_lane_change_blinker_confirm(self):
    d = self._desire(NavGuidedTriggerMode.BLINKER_CONFIRM)
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25.)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.lane_change_direction == LaneChangeDirection.none

    cs.rightBlinker = True
    d.update(cs, True, nav, nav_fresh=True)
    assert d.lane_change_direction == LaneChangeDirection.right
    assert d.auto_lane_change

  def test_exit_lane_change_auto(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("fork", "slight left", 150.)
    cs = DummyCarState(vEgo=28.)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.lane_change_direction == LaneChangeDirection.left
    assert d.auto_lane_change

  def test_exit_bsm_blocks(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25., rightBlindspot=True)
    d.update(cs, True, nav, blindspot_right=True, nav_fresh=True)
    assert d.lane_change_direction == LaneChangeDirection.none

  def test_exit_road_edge_blocks(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25.)
    d.update(cs, True, nav, right_edge=True, nav_fresh=True)
    assert d.lane_change_direction == LaneChangeDirection.none

  def test_exit_too_slow_no_lc(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=5.)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.lane_change_direction == LaneChangeDirection.none

  def test_exit_bearing_completion_clears_turn(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("turn", "right", 40.)
    geom = fallback_geometry(NavManeuverKind.TURN, "right")
    cs = DummyCarState(vEgo=7.)
    # Not yet complete
    d.update(cs, True, nav, nav_fresh=True, geometry=geom, turn_heading_rad=0.1)
    assert d.turn_direction == TurnDirection.turnRight
    assert not d.turn_complete
    # Sweep past completion fraction
    d.update(cs, True, nav, nav_fresh=True, geometry=geom,
             turn_heading_rad=EXIT_BEARING_COMPLETE_FRAC * geom.exit_bearing_delta_rad + 0.05)
    assert d.turn_complete
    assert d.turn_direction == TurnDirection.none


class TestNavDesireHelperIntegration(OpenpilotTestCase):
  def _run(self, dh, frames, cs, nav=None, nav_fresh=False, left_edge=False, right_edge=False):
    out = []
    for _ in range(frames):
      dh.update(cs, True, 0.5, left_edge_detected=left_edge, right_edge_detected=right_edge,
                nav_instruction=nav, nav_fresh=nav_fresh)
      out.append(dh.desire)
    return out

  def test_auto_turn_through_desire_helper(self):
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.AUTO
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7.)
    out = self._run(dh, 5, cs, nav=nav, nav_fresh=True)
    assert out[-1] == log.Desire.turnLeft

  def test_blinker_confirm_turn_needs_blinker(self):
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    dh.nav_guided.frame = 1
    dh.lane_turn_controller.enabled = False
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("turn", "right", 40.)
    assert self._run(dh, 5, DummyCarState(vEgo=7.), nav=nav, nav_fresh=True)[-1] == log.Desire.none
    assert self._run(dh, 5, DummyCarState(vEgo=7., rightBlinker=True), nav=nav, nav_fresh=True)[-1] == log.Desire.turnRight

  def test_post_turn_cooldown_blocks_nav_turn(self):
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.AUTO
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("turn", "right", 40.)
    self._run(dh, 10, DummyCarState(vEgo=7., steeringAngleDeg=-200.), nav=nav, nav_fresh=True)
    assert dh.turn_started
    self._run(dh, 5, DummyCarState(vEgo=7.), nav=None, nav_fresh=False)
    assert dh.turn_cooldown > 0.
    out = self._run(dh, 10, DummyCarState(vEgo=7.), nav=nav, nav_fresh=True)
    assert all(d == log.Desire.none for d in out)

  def test_waiting_at_light_repulse(self):
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.AUTO
    dh.nav_guided.frame = 1
    dh.turn_repulse = 10
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("turn", "left", 30.)
    cs = DummyCarState(vEgo=0.2, steeringAngleDeg=5.)
    out = self._run(dh, 25, cs, nav=nav, nav_fresh=True)
    assert log.Desire.turnLeft in out
    assert log.Desire.none in out

  def test_auto_exit_lc(self):
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.AUTO
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    dh.alc.param_read_counter = 1
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25.)
    out = self._run(dh, 8, cs, nav=nav, nav_fresh=True)
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting
    assert out[-1] == log.Desire.laneChangeRight

  def test_exit_lc_bsm_blocks_in_helper(self):
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.AUTO
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25., rightBlindspot=True)
    self._run(dh, 8, cs, nav=nav, nav_fresh=True)
    assert dh.desire == log.Desire.none
    assert dh.lane_change_state != LaneChangeState.laneChangeStarting

  def test_exit_lc_road_edge_blocks(self):
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.AUTO
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25.)
    self._run(dh, 8, cs, nav=nav, nav_fresh=True, right_edge=True)
    assert dh.desire == log.Desire.none

  def test_disabled_matches_stock(self):
    params = Params()
    params.put_bool("NavGuidedDriving", False)
    dh = DesireHelper()
    dh.nav_guided.enabled = False
    dh.lane_turn_controller.enabled = False
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("turn", "left", 40.)
    out = self._run(dh, 5, DummyCarState(vEgo=7.), nav=nav, nav_fresh=True)
    assert all(d == log.Desire.none for d in out)

  def test_exit_bearing_stops_overhold(self):
    """Once heading sweeps the geometry turn, Auto nav desire clears (no blinker)."""
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.AUTO
    dh.nav_guided.frame = 1
    dh.lane_turn_controller.enabled = False  # isolate nav path from stock blinker lane-turn
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("turn", "right", 40.)
    cs = DummyCarState(vEgo=7., steeringAngleDeg=-200.)
    for _ in range(40):
      dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True)
    assert dh.desire == log.Desire.turnRight or dh.turn_started
    # Force exit-bearing past completion
    dh.turn_heading = math.radians(95.)
    dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True)
    assert dh.nav_guided.turn_complete
    assert dh.desire == log.Desire.none
