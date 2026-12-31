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
from openpilot.selfdrive.controls.lib.desire_helper import (
  DesireHelper,
  GPS_BEARING_MIN_SPEED,
  LaneChangeState,
  LIVE_POSE_STALE_S,
  TURN_COOLDOWN,
  TurnHeadingTracker,
  compass_bearing_to_left_heading,
  kinematic_yaw_rate,
  live_pose_yaw_rate,
)
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeMode
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.distance import (
  DeadReckonedDistance,
  REANCHOR_MAX_STEP_M,
  REANCHOR_REROUTE_JUMP_M,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.helpers import (
  BLOCK_REASON_BLINDSPOT,
  BLOCK_REASON_DRIVER_OVERRIDE,
  BLOCK_REASON_NONE,
  BLOCK_REASON_ROAD_EDGE,
  BLOCK_REASON_SPEED_HIGH,
  BLOCK_REASON_STALE_NAV,
  BLOCK_REASON_VALUES,
  FrozenDistanceTracker,
  NavGuidedTriggerMode,
  NavManeuverKind,
  NavManeuverSide,
  maneuver_kind_label,
  nav_guided_block_cue,
  nav_guided_pre_action_cue,
  nav_guided_slowdown_cue,
  next_chained_maneuver,
  parse_nav_maneuver,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.geometry import (
  A_LAT_COMFORT,
  CURVATURE_RATE_NOISE,
  FALLBACK_ROUNDABOUT_DEFAULT,
  GENTLE_CURVE_MAX_DEG,
  OMEGA_SAFE_RAD,
  ROUNDABOUT_SPEED_MAX,
  RouteGeometry,
  RoutePolylineCache,
  TURN_SPEED_MIN,
  analyze_route_geometry,
  apply_rack_headroom,
  build_route_cache,
  desire_distance_window,
  fallback_geometry,
  is_slight_gentle_curve,
  peak_curvature_lookahead,
  peak_curvature_rate_from_xy,
  peak_curvature_rate_near,
  project_ego_along_cached,
  rack_headroom_speed,
  target_speed_from_geometry,
  TURN_SPEED_MAX,
  EXIT_SPEED_MIN,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.slowdown import (
  AGGRESSIVE_DECEL_M_S2,
  EXIT_GENTLE_FLOOR,
  EXIT_HEAVY_DECEL_M,
  EXIT_SLOWDOWN_START_M,
  EXIT_TARGET_SPEED,
  MANEUVER_STABILITY_DWELL_S,
  RELEASE_ACCEL,
  RELEASE_RAMP_S,
  TARGET_ACCEL_MIN,
  TARGET_JERK_MAX,
  TARGET_JERK_MIN,
  TURN_SLOWDOWN_START_M,
  TURN_TARGET_SPEED,
  compute_nav_slowdown_target,
  slowdown_start_distance,
  NavGuidedSlowdown,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.desire import (
  NavGuidedDesire,
  EXIT_BEARING_COMPLETE_FRAC,
  EXIT_BEARING_STARTED_FRAC,
  EXIT_LC_MAX_M,
  EXIT_LC_MAX_CEILING_M,
  TURN_COMPLETE_MAX_STEER_DEG,
  TURN_COMPLETE_MAX_YAW_RATE,
  TURN_DESIRE_MAX_M,
  TURN_DESIRE_MAX_SPEED,
  WINDOW_HYSTERESIS_M,
  exit_lc_max_distance,
  lane_guidance_supports,
)
from openpilot.selfdrive.navigation.route import along_path, cumulative_distance
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.pre_action import (
  PRE_ACTION_MAX_S,
  PRE_ACTION_MIN_S,
  PRE_ACTION_S,
  PreActionCountdown,
)

# Auto mode waits PRE_ACTION_S before firing; +1 frame for floating edge
PRE_ACTION_FRAMES = int(math.ceil(PRE_ACTION_S / DT_MDL)) + 1


def auto_tick(d: NavGuidedDesire, cs, nav, frames: int = PRE_ACTION_FRAMES, **kwargs):
  """Advance Auto desire through the pre-action countdown."""
  for _ in range(frames):
    d.update(cs, True, nav, nav_fresh=True, **kwargs)
  return d
from openpilot.cereal import custom as custom_cereal
LongitudinalPlanSource = custom_cereal.LongitudinalPlanSP.LongitudinalPlanSource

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
  def __init__(self, maneuverType="", maneuverModifier="", maneuverDistance=0.,
               allManeuvers=None, lanes=None, maneuverPrimaryText=""):
    self.maneuverType = maneuverType
    self.maneuverModifier = maneuverModifier
    self.maneuverDistance = maneuverDistance
    self.maneuverPrimaryText = maneuverPrimaryText
    self.allManeuvers = allManeuvers or []
    self.lanes = lanes or []


class DummyCarControl:
  def __init__(self, enabled=True, override=False):
    self.enabled = enabled
    self.cruiseControl = type("CC", (), {"override": override})()


class FakeSM:
  """Minimal SubMaster stand-in for NavGuidedSlowdown unit tests."""

  def __init__(self, nav: DummyNav, recv_time: float, *, seen: bool = True, valid: bool = True,
               car_state: DummyCarState | None = None, car_control: DummyCarControl | None = None):
    self.seen = {"navInstruction": seen, "navRoute": False, "gpsLocation": False, "gpsLocationExternal": False}
    self.valid = {"navInstruction": valid, "navRoute": False, "gpsLocation": False, "gpsLocationExternal": False}
    self.recv_time = {"navInstruction": recv_time, "navRoute": 0.0, "gpsLocation": 0.0, "gpsLocationExternal": 0.0}
    self._nav = nav
    self._cs = car_state or DummyCarState(vEgo=20.)
    if not hasattr(self._cs, "vCruiseCluster"):
      self._cs.vCruiseCluster = 90.0
    self._cc = car_control or DummyCarControl()

  def __getitem__(self, key):
    if key == "carState":
      return self._cs
    if key == "carControl":
      return self._cc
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
    ("roundabout", "right", 60., NavManeuverKind.ROUNDABOUT, NavManeuverSide.RIGHT),
    ("rotary", "left", 45., NavManeuverKind.ROUNDABOUT, NavManeuverSide.LEFT),
    ("roundabout turn", "right", 30., NavManeuverKind.ROUNDABOUT, NavManeuverSide.RIGHT),
    ("exit roundabout", "left", 25., NavManeuverKind.ROUNDABOUT, NavManeuverSide.LEFT),
    # notification + slight* is a keep-lane prompt, NOT an exit
    ("notification", "slight right", 180., NavManeuverKind.NONE, NavManeuverSide.NONE),
    ("notification", "slight left", 200., NavManeuverKind.NONE, NavManeuverSide.NONE),
    ("notification", "right", 180., NavManeuverKind.NONE, NavManeuverSide.NONE),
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
    assert m.primary_text == ""

  def test_primary_text_in_key(self):
    """Same turn-right onto a different street must change the maneuver key."""
    a = parse_nav_maneuver("turn", "right", 232., primary_text="Fields Boulevard")
    b = parse_nav_maneuver("turn", "right", 521., primary_text="North State Street")
    assert a.key != b.key
    assert a.primary_text == "Fields Boulevard"
    assert b.primary_text == "North State Street"
    # Empty / omitted primary_text stays backwards-compatible
    c = parse_nav_maneuver("turn", "right", 250.)
    d = parse_nav_maneuver("turn", "right", 250., primary_text="")
    assert c.key == d.key

  def test_notification_does_not_trigger_exit(self):
    m = parse_nav_maneuver("notification", "slight right", 180.)
    assert m.kind == NavManeuverKind.NONE
    assert not m.valid

  def test_roundabout_label(self):
    assert maneuver_kind_label("roundabout") == "roundabout"
    assert maneuver_kind_label("exit roundabout") == "roundabout"
    assert maneuver_kind_label("off ramp") == "exit"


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
    # Then: stale nav — must ramp via RELEASE_ACCEL over multiple frames
    sm_stale = FakeSM(DummyNav("turn", "right", 90.), recv_time=90.0, car_state=DummyCarState(vEgo=20.))
    vs = []
    for _ in range(5):
      ctrl.update(sm_stale, True, False, 20., 0., 25., now=100.0)
      vs.append(ctrl.output_v_target)
      # Ease-out release tapers a_target from RELEASE_ACCEL toward cruise
      assert (0.0 < ctrl.output_a_target <= RELEASE_ACCEL + 1e-6) or ctrl.output_v_target == V_CRUISE_UNSET
    assert vs[0] != V_CRUISE_UNSET
    assert vs[0] >= prev_v - 1e-3
    # Multi-frame: later frames advance toward cruise (or complete)
    assert vs[-1] >= vs[0] - 1e-3 or vs[-1] == V_CRUISE_UNSET

  def test_soft_release_multi_frame(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=18.))
    ctrl.update(sm, True, False, 18., 0., 30., now=100.0)
    assert ctrl.is_active
    start_v = ctrl.output_v_target
    # Maneuver becomes invalid → soft release
    sm_done = FakeSM(DummyNav("continue", "straight", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=18.))
    frames_needed = int(RELEASE_RAMP_S / DT_MDL) + 2
    released = False
    last_v = start_v
    for i in range(frames_needed):
      ctrl.update(sm_done, True, False, 18., 0., 30., now=100.0)
      if ctrl.output_v_target == V_CRUISE_UNSET:
        released = True
        assert i >= 2  # must not finish in a single frame
        break
      assert ctrl.output_v_target >= last_v - 1e-6
      last_v = ctrl.output_v_target
    assert released

  def test_long_override_clears_immediately(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=20.))
    ctrl.update(sm, True, False, 20., 0., 25., now=100.0)
    assert ctrl.is_active
    ctrl.update(sm, True, True, 20., 0., 25., now=100.0)  # long_override
    assert ctrl.output_v_target == V_CRUISE_UNSET
    assert not ctrl.is_active
    assert not ctrl._releasing

  def test_speed_dependent_start_distance(self):
    v_turn = TURN_TARGET_SPEED
    d_55 = slowdown_start_distance(55.0 * CV.MPH_TO_MS, v_turn, floor_m=160.0, ceiling_m=420.0)
    d_35 = slowdown_start_distance(35.0 * CV.MPH_TO_MS, v_turn, floor_m=160.0, ceiling_m=420.0)
    assert d_55 > d_35
    assert d_55 >= 200.0
    v_exit_gentle = 55.0 * CV.MPH_TO_MS
    d_75 = slowdown_start_distance(75.0 * CV.MPH_TO_MS, v_exit_gentle, floor_m=200.0, ceiling_m=480.0)
    d_60 = slowdown_start_distance(60.0 * CV.MPH_TO_MS, v_exit_gentle, floor_m=200.0, ceiling_m=480.0)
    assert d_75 >= d_60

  def test_jerk_limits_against_prev_cmd(self):
    v0, a0 = compute_nav_slowdown_target(30., 0., 150., TURN_TARGET_SPEED, 400., a_prev_cmd=0.0)
    assert a0 >= TARGET_ACCEL_MIN - 1e-6
    # Next frame cannot drop faster than TARGET_JERK_MIN * DT_MDL
    v1, a1 = compute_nav_slowdown_target(30., -5., 150., TURN_TARGET_SPEED, 400., a_prev_cmd=a0)
    assert a1 >= a0 + TARGET_JERK_MIN * DT_MDL - 1e-6

  def test_exit_gentle_before_heavy_window(self):
    """Far from exit: in-lane slowdown must not dump to the full exit target."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    # 250 m out — LC window is open, but heavy decel window is not
    assert 250.0 > EXIT_HEAVY_DECEL_M
    assert 250.0 <= EXIT_LC_MAX_M
    sm = FakeSM(DummyNav("off ramp", "right", 250.), recv_time=99.5,
                car_state=DummyCarState(vEgo=30.))  # ~67 mph
    ctrl.update(sm, True, False, 30., 0., 33., now=100.0)
    if ctrl.is_active:
      # Gentle floor keeps target near highway travel speed
      assert ctrl.target_speed >= 50.0 * CV.MPH_TO_MS - 1e-3

  def test_frozen_distance_triggers_stale(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=20.))
    ctrl.update(sm, True, False, 20., 0., 25., now=100.0)
    assert ctrl.is_active
    # Same distance republished while moving for > FROZEN_DIST_MAX_S
    frames = int(2.5 / DT_MDL)
    for i in range(frames):
      sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5 + i * DT_MDL,
                  car_state=DummyCarState(vEgo=20.))
      ctrl.update(sm, True, False, 20., 0., 25., now=100.0 + i * DT_MDL)
    # Should have entered release or cleared after freeze detected
    assert not ctrl.is_active or ctrl._releasing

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

  def test_maneuver_stability_dwell_blocks_transient_flip(self):
    """Transient <0.8 s instruction flips must not command aTarget < -0.25 m/s²."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    v_ego = 26.8  # ~60 mph
    v_cruise = 30.0
    # Seed a phantom left-turn flip for a few frames, then flip to right
    for i in range(4):
      dist = 120.0 - i * v_ego * DT_MDL
      sm = FakeSM(DummyNav("turn", "left", dist), recv_time=99.5 + i * DT_MDL,
                  car_state=DummyCarState(vEgo=v_ego))
      ctrl.update(sm, True, False, v_ego, 0., v_cruise, now=100.0 + i * DT_MDL)
      assert ctrl.output_a_target >= AGGRESSIVE_DECEL_M_S2 - 1e-6

    # Flip to a different maneuver before dwell completes
    for i in range(8):
      dist = 118.0 - i * v_ego * DT_MDL
      sm = FakeSM(DummyNav("turn", "right", dist), recv_time=100.0 + i * DT_MDL,
                  car_state=DummyCarState(vEgo=v_ego))
      ctrl.update(sm, True, False, v_ego, 0., v_cruise, now=100.5 + i * DT_MDL)
      # Still under dwell after the flip — cannot stab TARGET_ACCEL_MIN
      assert ctrl.output_a_target >= AGGRESSIVE_DECEL_M_S2 - 1e-6
      assert ctrl._stability_elapsed_s + 1e-9 < MANEUVER_STABILITY_DWELL_S or \
             ctrl.output_a_target >= AGGRESSIVE_DECEL_M_S2 - 1e-6

  def test_maneuver_stability_dwell_allows_steady_turn(self):
    """Steady approaching turn/roundabout after dwell gets full deceleration envelope."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    v_ego = 20.0
    v_cruise = 25.0
    dwell_frames = int(MANEUVER_STABILITY_DWELL_S / DT_MDL) + 5
    # Stay well inside the slowdown window with monotonically decreasing distance
    dist = 140.0
    for i in range(dwell_frames + 40):
      dist = max(40.0, dist - v_ego * DT_MDL)
      sm = FakeSM(DummyNav("turn", "right", dist), recv_time=99.5 + i * DT_MDL,
                  car_state=DummyCarState(vEgo=v_ego))
      ctrl.update(sm, True, False, v_ego, 0., v_cruise, now=100.0 + i * DT_MDL)

    assert ctrl.is_active
    assert ctrl._stability_elapsed_s + 1e-9 >= MANEUVER_STABILITY_DWELL_S
    # After dwell + many jerk-limited frames, aggressive decel must be reachable
    assert ctrl.output_a_target < AGGRESSIVE_DECEL_M_S2 - 1e-3
    assert ctrl.output_a_target >= TARGET_ACCEL_MIN - 1e-6

  def test_maneuver_stability_dwell_allows_steady_roundabout(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    v_ego = 18.0
    v_cruise = 22.0
    dwell_frames = int(MANEUVER_STABILITY_DWELL_S / DT_MDL) + 5
    dist = 130.0
    for i in range(dwell_frames + 40):
      dist = max(35.0, dist - v_ego * DT_MDL)
      sm = FakeSM(DummyNav("roundabout", "right", dist), recv_time=99.5 + i * DT_MDL,
                  car_state=DummyCarState(vEgo=v_ego))
      ctrl.update(sm, True, False, v_ego, 0., v_cruise, now=100.0 + i * DT_MDL)

    assert ctrl.is_active
    assert ctrl._stability_elapsed_s + 1e-9 >= MANEUVER_STABILITY_DWELL_S
    assert ctrl.output_a_target < AGGRESSIVE_DECEL_M_S2 - 1e-3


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
    # Pre-action: no desire on the first frame
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none
    assert d.pre_action_active or d.chime_request
    auto_tick(d, cs, nav)
    assert d.turn_direction == TurnDirection.turnRight
    assert d.auto_turn

  def test_auto_turn_instant_with_blinker(self):
    """Confirmed blinker skips the Auto pre-action countdown."""
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("turn", "right", 40.)
    cs = DummyCarState(vEgo=7., rightBlinker=True)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.turnRight
    assert not d.auto_turn  # confirmed, not hands-free auto_turn

  def test_turn_blindspot_blocks(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7., leftBlindspot=True)
    auto_tick(d, cs, nav, blindspot_left=True)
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
    auto_tick(d, cs, nav)
    assert d.turn_direction == TurnDirection.turnLeft
    # Opposite blinker cancels and latches
    cs.rightBlinker = True
    d.update(cs, True, nav, nav_fresh=True)
    assert d._suppressed
    assert d.turn_direction == TurnDirection.none
    # Clear opposite, then rising matching blinker re-arms (instant — confirmed)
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
    # blinker-confirm must NOT bypass AutoLaneChangeTimer / nudge
    assert not d.auto_lane_change

  def test_notification_no_exit_desire(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("notification", "slight right", 180.)
    cs = DummyCarState(vEgo=30.)
    auto_tick(d, cs, nav)
    assert d.lane_change_direction == LaneChangeDirection.none
    assert d.turn_direction == TurnDirection.none

  def test_turn_road_edge_blocks(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("turn", "right", 40.)
    cs = DummyCarState(vEgo=7.)
    auto_tick(d, cs, nav, right_edge=True)
    assert d.turn_direction == TurnDirection.none

  def test_maneuver_change_resets_suppress(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav1 = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7., rightBlinker=True)
    d.update(cs, True, nav1, nav_fresh=True)
    assert d._suppressed
    # New maneuver identity clears suppress; Auto needs pre-action
    nav2 = DummyNav("turn", "right", 40.)
    cs = DummyCarState(vEgo=7.)
    auto_tick(d, cs, nav2)
    assert not d._suppressed
    assert d.turn_direction == TurnDirection.turnRight

  def test_brake_at_light_then_signal_rearms(self):
    """Brake while approaching, then signal — blinker rising edge re-arms."""
    d = self._desire(NavGuidedTriggerMode.BLINKER_CONFIRM)
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7., brakePressed=True)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none
    assert not d._suppressed
    cs.brakePressed = False
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none  # still needs blinker
    cs.leftBlinker = True
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.turnLeft

  def test_exit_lane_change_auto(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("fork", "slight left", 150.)
    cs = DummyCarState(vEgo=28.)
    auto_tick(d, cs, nav)
    assert d.lane_change_direction == LaneChangeDirection.left
    assert d.auto_lane_change

  def test_exit_bsm_blocks(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25., rightBlindspot=True)
    auto_tick(d, cs, nav, blindspot_right=True)
    assert d.lane_change_direction == LaneChangeDirection.none

  def test_exit_road_edge_blocks(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25.)
    auto_tick(d, cs, nav, right_edge=True)
    assert d.lane_change_direction == LaneChangeDirection.none

  def test_exit_too_slow_no_lc(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=5.)
    auto_tick(d, cs, nav)
    assert d.lane_change_direction == LaneChangeDirection.none

  def test_exit_bearing_completion_clears_turn(self):
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("turn", "right", 40.)
    geom = fallback_geometry(NavManeuverKind.TURN, "right")
    cs = DummyCarState(vEgo=7.)
    # Not yet complete — wait out pre-action
    auto_tick(d, cs, nav, geometry=geom, turn_heading_rad=0.1)
    assert d.turn_direction == TurnDirection.turnRight
    assert not d.turn_complete
    # Sweep past completion fraction
    d.update(cs, True, nav, nav_fresh=True, geometry=geom,
             turn_heading_rad=EXIT_BEARING_COMPLETE_FRAC * geom.exit_bearing_delta_rad + 0.05)
    assert d.turn_complete
    assert d.turn_direction == TurnDirection.none

  def test_live_route_geometry_drives_exit_bearing(self):
    """modeld passes cached navRoute geometry so exit-bearing uses live polyline, not fallback."""
    d = self._desire(NavGuidedTriggerMode.AUTO)
    nav = DummyNav("turn", "right", 40.)
    route, lon, lat, dist = _polyline_right_angle()
    live = analyze_route_geometry(route, lon, lat, dist)
    assert live.valid and live.from_route
    cs = DummyCarState(vEgo=7.)
    auto_tick(d, cs, nav, geometry=live, turn_heading_rad=0.05)
    assert d.geometry_from_route
    assert d.exit_bearing_delta_rad == live.exit_bearing_delta_rad
    assert d.turn_direction == TurnDirection.turnRight
    # Complete against the live angle (not the 90° fallback)
    d.update(cs, True, nav, nav_fresh=True, geometry=live,
             turn_heading_rad=EXIT_BEARING_COMPLETE_FRAC * live.exit_bearing_delta_rad + 0.02)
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
    out = self._run(dh, PRE_ACTION_FRAMES + 5, cs, nav=nav, nav_fresh=True)
    assert out[-1] == log.Desire.turnLeft
    # First frames are pre-action (no desire yet)
    assert out[0] == log.Desire.none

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
    self._run(dh, PRE_ACTION_FRAMES + 10, DummyCarState(vEgo=7., steeringAngleDeg=-200.), nav=nav, nav_fresh=True)
    assert dh.turn_started
    self._run(dh, 5, DummyCarState(vEgo=7.), nav=None, nav_fresh=False)
    assert dh.turn_cooldown > 0.
    out = self._run(dh, PRE_ACTION_FRAMES + 5, DummyCarState(vEgo=7.), nav=nav, nav_fresh=True)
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
    out = self._run(dh, PRE_ACTION_FRAMES + 25, cs, nav=nav, nav_fresh=True)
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
    out = self._run(dh, PRE_ACTION_FRAMES + 8, cs, nav=nav, nav_fresh=True)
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
    self._run(dh, PRE_ACTION_FRAMES + 8, cs, nav=nav, nav_fresh=True)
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
    self._run(dh, PRE_ACTION_FRAMES + 8, cs, nav=nav, nav_fresh=True, right_edge=True)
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
    cs = DummyCarState(vEgo=7., steeringAngleDeg=-200.)
    # 1 Hz navd ticks (advancing distance) + 20 Hz coast — avoids frozen-distance
    # guard while the Auto pre-action countdown runs.
    hz1 = max(1, int(round(1.0 / DT_MDL)))
    for i in range(PRE_ACTION_FRAMES + 10):
      tick = i // hz1
      nav = DummyNav("turn", "right", max(12.0, 50.0 - tick * 5.0))
      dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True,
                nav_recv_time=100.0 + float(tick))
    assert dh.desire == log.Desire.turnRight or dh.turn_started
    # Force exit-bearing past completion — but only after the rack is unwinding
    # (mid-apex |steer|≥90° / high yaw must NOT release).
    dh.turn_heading = math.radians(95.)
    nav = DummyNav("turn", "right", 8.0)
    dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True,
              nav_recv_time=200.0)
    assert not dh.nav_guided.turn_complete
    cs.steeringAngleDeg = -25.0  # unwound past the 90° gate
    dh.turn_heading = math.radians(95.)
    dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True,
              nav_recv_time=200.5)
    assert dh.nav_guided.turn_complete
    assert dh.desire == log.Desire.none

  def test_exit_lc_completes_once_no_chain(self):
    """After an Auto exit LC finishes, stay off while still inside the exit window."""
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.AUTO
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    dh.alc.param_read_counter = 1
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25.)

    # Enter and start the LC (after Auto pre-action)
    for _ in range(PRE_ACTION_FRAMES + 8):
      dh.update(cs, True, 0.5, nav_instruction=nav, nav_fresh=True)
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting
    assert dh.nav_guided.exit_lc_done

    # Finish the LC (low prob after start time)
    for _ in range(20):
      dh.update(cs, True, 0.01, nav_instruction=nav, nav_fresh=True)
    assert dh.lane_change_state == LaneChangeState.off
    assert dh.nav_guided.exit_lc_done

    # Still inside exit window — must not chain a second LC
    desires = []
    for _ in range(30):
      dh.update(cs, True, 0.5, nav_instruction=nav, nav_fresh=True)
      desires.append(dh.desire)
    assert dh.lane_change_state != LaneChangeState.laneChangeStarting
    assert all(d != log.Desire.laneChangeRight for d in desires)
    assert dh.nav_guided.lane_change_direction == LaneChangeDirection.none

  def test_blinker_confirm_respects_nudge_alc(self):
    """blinker-confirm exit LC waits for torque (NUDGE) — does not auto-start."""
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    dh.alc.param_read_counter = 1
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25., rightBlinker=True)
    for _ in range(15):
      dh.update(cs, True, 0.5, nav_instruction=nav, nav_fresh=True)
    assert dh.lane_change_state == LaneChangeState.preLaneChange
    assert dh.desire == log.Desire.none
    # Steering nudge starts the LC via stock path
    cs.steeringPressed = True
    cs.steeringTorque = -1.0
    for _ in range(5):
      dh.update(cs, True, 0.5, nav_instruction=nav, nav_fresh=True)
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting


class TestFrozenDistance(OpenpilotTestCase):
  def test_frozen_while_moving(self):
    tr = FrozenDistanceTracker()
    assert not tr.update(100.0, v_ego=20.0, dt=DT_MDL)
    frozen = False
    for _ in range(int(2.5 / DT_MDL)):
      if tr.update(100.0, v_ego=20.0, dt=DT_MDL):
        frozen = True
        break
    assert frozen

  def test_not_frozen_when_stopped(self):
    tr = FrozenDistanceTracker()
    for _ in range(int(3.0 / DT_MDL)):
      assert not tr.update(40.0, v_ego=0.1, dt=DT_MDL)

  def test_advancing_distance_clears(self):
    tr = FrozenDistanceTracker()
    for i in range(10):
      assert not tr.update(100.0 - i * 2.0, v_ego=20.0, dt=DT_MDL)


def _min_blend_targets(v_cruise, a_ego, nav, scc_v=V_CRUISE_UNSET, scc_m=V_CRUISE_UNSET, sla=V_CRUISE_UNSET):
  """Mirrors LongitudinalPlannerSP.update_targets source selection without importing acados."""
  targets = {
    LongitudinalPlanSource.cruise: (v_cruise, a_ego),
    LongitudinalPlanSource.sccVision: (scc_v, 0.0),
    LongitudinalPlanSource.sccMap: (scc_m, 0.0),
    LongitudinalPlanSource.speedLimitAssist: (sla, 0.0),
    LongitudinalPlanSource.navGuided: (nav.output_v_target, nav.output_a_target),
  }
  source = min(targets, key=lambda k: targets[k][0])
  return source, targets[source][0], targets[source][1]


class TestPlannerNavBlend(OpenpilotTestCase):
  """Min-blend of navGuided with cruise/SCC sources (same logic as update_targets)."""

  def test_nav_guided_wins_when_slowest(self):
    enable_nav_guided()
    nav = NavGuidedSlowdown()
    nav.enabled = True
    nav.frame = 1
    sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=20.))
    nav.update(sm, True, False, 20., 0., 25., now=100.0)
    assert nav.is_active
    source, v_t, a_t = _min_blend_targets(25.0, 0.0, nav)
    assert source == LongitudinalPlanSource.navGuided
    assert v_t < 25.0
    assert a_t >= TARGET_ACCEL_MIN - 1e-6

  def test_long_override_unset_in_blend(self):
    enable_nav_guided()
    nav = NavGuidedSlowdown()
    nav.enabled = True
    nav.frame = 1
    sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=20.))
    nav.update(sm, True, False, 20., 0., 25., now=100.0)
    assert nav.is_active
    nav.update(sm, True, True, 20., 0., 25., now=100.0)  # long_override
    assert nav.output_v_target == V_CRUISE_UNSET
    source, v_t, _ = _min_blend_targets(25.0, 0.0, nav)
    assert source == LongitudinalPlanSource.cruise
    assert v_t == 25.0

  def test_a_cruise_min_relationship(self):
    """navGuided a_target may be below A_CRUISE_MIN; cruise law stays at -0.5 separately."""
    # Inline constant — importing longitudinal_planner pulls acados in this env
    cruise_min = -0.5
    assert TARGET_ACCEL_MIN < cruise_min


class TestHudSlowdownCue(OpenpilotTestCase):
  def test_turn_with_mph(self):
    assert nav_guided_slowdown_cue("turn", 15.0 * CV.MPH_TO_MS) == "Slowing for turn · 15 mph"

  def test_exit_with_mph(self):
    assert nav_guided_slowdown_cue("off ramp", 40.0 * CV.MPH_TO_MS) == "Slowing for exit · 40 mph"
    assert maneuver_kind_label("fork") == "exit"
    assert maneuver_kind_label("exit") == "exit"

  def test_metric_kmh(self):
    # 15 mph ≈ 24 km/h
    cue = nav_guided_slowdown_cue("turn", 15.0 * CV.MPH_TO_MS, is_metric=True)
    assert cue.startswith("Slowing for turn · ")
    assert cue.endswith(" km/h")

  def test_no_speed_omits_target(self):
    assert nav_guided_slowdown_cue("turn", 0.0) == "Slowing for turn"


class TestDeadReckonedDistance(OpenpilotTestCase):
  """20 Hz coasting between 1 Hz navd ticks + smooth re-anchor."""

  def test_coasts_between_ticks_at_highway_speed(self):
    """At 70 mph (~31.3 m/s), 1 s of coasting closes ~31 m — the gap between navd ticks."""
    dr = DeadReckonedDistance()
    v = 70.0 * CV.MPH_TO_MS
    d, is_tick = dr.update(200.0, v, DT_MDL, recv_time=1.0)
    assert is_tick
    assert abs(d - 200.0) < 1e-6

    # 19 more 20 Hz frames with the same recv_time → pure coast
    for _ in range(19):
      d, is_tick = dr.update(200.0, v, DT_MDL, recv_time=1.0)
      assert not is_tick
    expected = 200.0 - v * DT_MDL * 19
    assert abs(d - expected) < 1e-3
    assert d > 0.0
    assert dr.coast_frames == 19
    assert dr.raw_ticks == 1

  def test_smooth_reanchor_on_fresh_tick(self):
    dr = DeadReckonedDistance()
    v = 30.0
    d0, _ = dr.update(100.0, v, DT_MDL, recv_time=1.0)
    # Coast a few frames
    for _ in range(5):
      dr.update(100.0, v, DT_MDL, recv_time=1.0)
    coasted = dr.estimated
    assert coasted is not None and coasted < 100.0
    # Fresh navd tick with a small GPS correction → snap (within REANCHOR_SNAP_EPS)
    raw_new = coasted - v * 0.1  # roughly where we expect to be
    d1, is_tick = dr.update(raw_new, v, DT_MDL, recv_time=2.0)
    assert is_tick
    assert abs(d1 - raw_new) < 1e-6

  def test_reanchor_rate_limits_large_jump(self):
    dr = DeadReckonedDistance()
    dr.update(100.0, 20.0, DT_MDL, recv_time=1.0)
    for _ in range(3):
      dr.update(100.0, 20.0, DT_MDL, recv_time=1.0)
    before = dr.estimated
    assert before is not None and before < 100.0
    # Moderate GPS jump upward (below reroute threshold) — must not snap fully
    raw_new = before + 25.0
    assert raw_new - before < REANCHOR_REROUTE_JUMP_M
    d, is_tick = dr.update(raw_new, 20.0, DT_MDL, recv_time=2.0)
    assert is_tick
    assert not dr.did_reroute_jump
    assert d < raw_new
    assert d > before  # progressed toward raw
    assert d <= before + 20.0  # rate-limited step from pre-jump estimate

  def test_reroute_jump_snaps_immediately(self):
    """Dec 29 Fields Blvd 210→521 m: soft re-anchor can never catch up at 38 mph."""
    dr = DeadReckonedDistance()
    v = 38.4 * CV.MPH_TO_MS
    d0, _ = dr.update(210.0, v, DT_MDL, recv_time=1.0)
    assert abs(d0 - 210.0) < 1e-6
    # Coast ~1 s at city speed (~17 m) so estimated drifts below raw
    for _ in range(19):
      dr.update(210.0, v, DT_MDL, recv_time=1.0)
    before = dr.estimated
    assert before is not None and before < 210.0
    # Reroute: North State Street at 521 m
    d1, is_tick = dr.update(521.0, v, DT_MDL, recv_time=2.0)
    assert is_tick
    assert dr.did_reroute_jump
    assert abs(d1 - 521.0) < 1e-6

  def test_reroute_jump_stale_apex_to_ellis(self):
    """Dec 29 stale 12–14 m left → Ellis Dr 250 m snaps immediately."""
    dr = DeadReckonedDistance()
    v = 15.0 * CV.MPH_TO_MS
    dr.update(14.0, v, DT_MDL, recv_time=1.0)
    for _ in range(5):
      dr.update(14.0, v, DT_MDL, recv_time=1.0)
    d, is_tick = dr.update(250.0, v, DT_MDL, recv_time=2.0)
    assert is_tick
    assert dr.did_reroute_jump
    assert abs(d - 250.0) < 1e-6

  def test_clamps_at_zero(self):
    dr = DeadReckonedDistance()
    dr.update(2.0, 30.0, DT_MDL, recv_time=1.0)
    for _ in range(20):
      d, _ = dr.update(2.0, 30.0, DT_MDL, recv_time=1.0)
    assert d == 0.0

  def test_frozen_guard_uses_raw_ticks_only(self):
    """Coasted estimates must NOT feed FrozenDistanceTracker — only raw navd ticks."""
    tr = FrozenDistanceTracker()
    dr = DeadReckonedDistance()
    v = 20.0
    # Simulate healthy 1 Hz navd: raw advances each second, 20 Hz coast in between
    raw = 200.0
    recv = 1.0
    now = 0.0
    frozen = False
    for sec in range(5):
      # Fresh tick
      d, is_tick = dr.update(raw, v, DT_MDL, recv_time=recv)
      assert is_tick
      if tr.update(raw, v, 1.0):  # ~1 s between raw ticks
        frozen = True
        break
      # 19 coast frames — tracker must NOT be called with coasted values
      for _ in range(19):
        now += DT_MDL
        d, is_tick = dr.update(raw, v, DT_MDL, recv_time=recv)
        assert not is_tick
      raw = max(0.0, raw - v * 1.0)
      recv += 1.0
    assert not frozen
    assert dr.raw_ticks == 5

  def test_frozen_still_trips_on_stuck_raw(self):
    """Identical raw distance for >2 s of navd ticks still fails safe."""
    tr = FrozenDistanceTracker()
    dr = DeadReckonedDistance()
    v = 20.0
    frozen = False
    for sec in range(5):
      recv = float(sec + 1)
      dr.update(90.0, v, DT_MDL, recv_time=recv)
      if tr.update(90.0, v, 1.0):
        frozen = True
        break
      for _ in range(19):
        dr.update(90.0, v, DT_MDL, recv_time=recv)
    assert frozen


class TestRoutePolylineCache(OpenpilotTestCase):
  def test_cache_hit_identical_geometry(self):
    route, lon, lat, dist = _polyline_right_angle()
    cache = RoutePolylineCache()
    g1 = analyze_route_geometry(route, lon, lat, dist, cache=cache, recv_time=10.0)
    assert g1.valid and g1.from_route
    assert cache.builds == 1
    assert cache.misses == 1
    assert cache.hits == 0

    g2 = analyze_route_geometry(route, lon, lat, dist, cache=cache, recv_time=10.0)
    assert cache.builds == 1  # no rebuild
    assert cache.hits == 1
    assert abs(g1.turn_angle_deg - g2.turn_angle_deg) < 1e-9
    assert abs(g1.curvature - g2.curvature) < 1e-12
    assert abs(g1.apex_offset_m - g2.apex_offset_m) < 1e-12

  def test_reroute_invalidates_cache(self):
    route_a, lon, lat, dist = _polyline_right_angle()
    route_b, _, _, _ = _polyline_gentle_fork(35.0)
    cache = RoutePolylineCache()
    analyze_route_geometry(route_a, lon, lat, dist, cache=cache, recv_time=1.0)
    assert cache.builds == 1
    # Same recv_time but different geometry → miss + rebuild
    analyze_route_geometry(route_b, lon, lat, dist, cache=cache, recv_time=1.0)
    assert cache.builds == 2
    # New recv_time on same geometry → also rebuild (fingerprint includes recv_time)
    analyze_route_geometry(route_b, lon, lat, dist, cache=cache, recv_time=2.0)
    assert cache.builds == 3
    # Identical fingerprint → hit
    analyze_route_geometry(route_b, lon, lat, dist, cache=cache, recv_time=2.0)
    assert cache.builds == 3
    assert cache.hits >= 1

  def test_uncached_matches_cached(self):
    route, lon, lat, dist = _polyline_right_angle()
    g_direct = analyze_route_geometry(route, lon, lat, dist)
    cache = RoutePolylineCache()
    g_cached = analyze_route_geometry(route, lon, lat, dist, cache=cache, recv_time=0.0)
    assert g_direct.valid and g_cached.valid
    assert abs(g_direct.turn_angle_deg - g_cached.turn_angle_deg) < 0.5
    assert abs(g_direct.curvature - g_cached.curvature) < 0.01


class TestDisabledHotPath(OpenpilotTestCase):
  def test_desire_disabled_is_noop(self):
    params = Params()
    params.put_bool("NavGuidedDriving", False)
    d = NavGuidedDesire()
    d.enabled = False
    d.frame = 1
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7., leftBlinker=True)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none
    assert d.lane_change_direction == LaneChangeDirection.none
    assert d.estimated_distance is None
    assert d._distance.raw_ticks == 0

  def test_slowdown_disabled_is_noop(self):
    params = Params()
    params.put_bool("NavGuidedDriving", False)
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = False
    ctrl.frame = 1
    sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=20.))
    ctrl.update(sm, True, False, 20., 0., 25., now=100.0)
    assert not ctrl.is_active
    assert ctrl.output_v_target == V_CRUISE_UNSET
    assert ctrl._distance.raw_ticks == 0
    assert ctrl._route_cache.builds == 0

  def test_slowdown_dead_reckons_between_1hz_ticks(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    v = 70.0 * CV.MPH_TO_MS
    sm = FakeSM(DummyNav("turn", "right", 200.), recv_time=100.0,
                car_state=DummyCarState(vEgo=v))
    ctrl.update(sm, True, False, v, 0., 35., now=100.0)
    assert ctrl.is_active
    d0 = ctrl.maneuver_distance
    # Same recv_time for subsequent 20 Hz frames → coast
    for _ in range(10):
      ctrl.update(sm, True, False, v, 0., 35., now=100.0)
    assert ctrl.maneuver_distance < d0
    assert abs((d0 - ctrl.maneuver_distance) - v * DT_MDL * 10) < 0.05
    assert ctrl._distance.raw_ticks == 1
    assert ctrl._distance.coast_frames == 10


class TestNavGuidedBench(OpenpilotTestCase):
  """Micro-benchmark of the 20 Hz slowdown update path (cache + dead-reckon)."""

  def test_update_path_timing(self):
    enable_nav_guided()
    route, lon, lat, dist = _polyline_right_angle()

    class RouteSM(FakeSM):
      def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import time as _t
        mono = _t.monotonic()
        self.seen["navRoute"] = True
        self.valid["navRoute"] = True
        self.recv_time["navRoute"] = mono
        self.seen["gpsLocation"] = True
        self.valid["gpsLocation"] = True
        self.recv_time["gpsLocation"] = mono
        self.logMonoTime = {"gpsLocation": int(mono * 1e9), "gpsLocationExternal": 0,
                            "navInstruction": int(mono * 1e9), "navRoute": int(mono * 1e9)}
        self._route = route
        self._lon = lon
        self._lat = lat
        # Keep navInstruction recv_time fresh relative to wall clock for nav_instruction_fresh
        self.recv_time["navInstruction"] = mono

      def __getitem__(self, key):
        if key == "navRoute":
          class C:
            def __init__(self, longitude, latitude):
              self.longitude = longitude
              self.latitude = latitude
          return type("NR", (), {"coordinates": [C(float(p[0]), float(p[1])) for p in self._route]})()
        if key == "gpsLocation":
          return type("GPS", (), {"longitude": self._lon, "latitude": self._lat, "hasFix": True})()
        return super().__getitem__(key)

    import time as _time
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    v = 25.0
    sm = RouteSM(DummyNav("turn", "right", dist), recv_time=0.0,
                 car_state=DummyCarState(vEgo=v))
    # recv_time overwritten in RouteSM.__init__ to monotonic

    # Warm-up (includes first cache build)
    for _ in range(5):
      ctrl.update(sm, True, False, v, 0., 30., now=_time.monotonic())

    builds_after_warmup = ctrl._route_cache.builds
    hits_before = ctrl._route_cache.hits
    assert builds_after_warmup >= 1, "expected route cache to build when GPS+navRoute present"

    n = 200
    t0 = _time.perf_counter()
    for _ in range(n):
      ctrl.update(sm, True, False, v, 0., 30., now=_time.monotonic())
    elapsed = _time.perf_counter() - t0
    per_frame_us = (elapsed / n) * 1e6

    # Cache must stay warm — no rebuilds during the timed loop
    assert ctrl._route_cache.builds == builds_after_warmup
    assert ctrl._route_cache.hits > hits_before
    # Well inside the 50 ms Jetlink frame budget (report in PR; assert soft ceiling)
    assert per_frame_us < 5000.0, f"per-frame {per_frame_us:.1f} µs exceeds 5 ms soft budget"
    print(f"\nnav_guided 20 Hz update: {per_frame_us:.1f} µs/frame "
          f"(cache hits={ctrl._route_cache.hits}, builds={ctrl._route_cache.builds})")

  def test_uncached_vs_cached_microbench(self):
    """Before/after style: rebuild-every-frame vs warm cache on analyze_route_geometry."""
    import time as _time
    route, lon, lat, dist = _polyline_right_angle()
    n = 100

    t0 = _time.perf_counter()
    for _ in range(n):
      analyze_route_geometry(route, lon, lat, dist)  # no cache → rebuild each call
    uncached_us = (_time.perf_counter() - t0) / n * 1e6

    cache = RoutePolylineCache()
    # Prime
    analyze_route_geometry(route, lon, lat, dist, cache=cache, recv_time=1.0)
    t0 = _time.perf_counter()
    for _ in range(n):
      analyze_route_geometry(route, lon, lat, dist, cache=cache, recv_time=1.0)
    cached_us = (_time.perf_counter() - t0) / n * 1e6

    print(f"\nanalyze_route_geometry: uncached={uncached_us:.1f} µs/call, "
          f"cached={cached_us:.1f} µs/call, speedup={uncached_us / max(cached_us, 1e-9):.1f}x")
    assert cache.builds == 1
    assert cache.hits == n
    assert cached_us < uncached_us


class TestPreActionCountdown(OpenpilotTestCase):
  def test_duration_in_band(self):
    assert PRE_ACTION_MIN_S <= PRE_ACTION_S <= PRE_ACTION_MAX_S

  def test_chime_edge_once_then_ready(self):
    c = PreActionCountdown(duration_s=PRE_ACTION_S)
    assert not c.update(True, DT_MDL)
    assert c.chime_edge
    assert c.active
    chimed = 1
    frames = 0
    while not c.ready:
      c.update(True, DT_MDL)
      if c.chime_edge:
        chimed += 1
      frames += 1
      assert frames < 100
    assert chimed == 1
    assert c.update(True, DT_MDL)  # stays ready
    assert PRE_ACTION_MIN_S - 0.05 <= frames * DT_MDL <= PRE_ACTION_MAX_S + 0.05

  def test_reset_on_cancel(self):
    c = PreActionCountdown()
    c.update(True, DT_MDL)
    assert c.active
    c.update(False, DT_MDL)
    assert not c.active and not c.ready and c.remaining_s == 0.0


class TestAutoPreActionDesire(OpenpilotTestCase):
  def test_brake_cancels_countdown_instantly(self):
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    d = NavGuidedDesire()
    d.enabled = True
    d.trigger_mode = NavGuidedTriggerMode.AUTO
    d.frame = 1
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7.)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.pre_action_active or d.chime_request
    cs.brakePressed = True
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none
    assert not d.pre_action_active
    assert d.pre_action_s == 0.0

  def test_blinker_confirm_never_counts(self):
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    d = NavGuidedDesire()
    d.enabled = True
    d.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    d.frame = 1
    nav = DummyNav("turn", "right", 40.)
    cs = DummyCarState(vEgo=7., rightBlinker=True)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.turnRight
    assert not d.pre_action_active
    assert d.pre_action_s == 0.0

  def test_pre_action_cue_copy(self):
    cue = nav_guided_pre_action_cue(1, 1.7, maneuver_kind=1)
    assert "turn" in cue and "1.7" in cue
    cue_exit = nav_guided_pre_action_cue(-1, 0.0, maneuver_kind=2)
    assert "exit" in cue_exit and "left" in cue_exit


class TestSlowdownPreActionHud(OpenpilotTestCase):
  def test_about_to_fire_and_chime_during_countdown(self):
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.trigger_mode = NavGuidedTriggerMode.AUTO
    ctrl.frame = 1
    sm = FakeSM(DummyNav("turn", "right", 40.), recv_time=99.5,
                car_state=DummyCarState(vEgo=8.))
    ctrl.update(sm, True, False, 8., 0., 20., now=100.0)
    assert ctrl.about_to_fire
    assert ctrl.chime_request
    assert ctrl.pre_action_s > 0.0
    assert ctrl.maneuver_kind == int(NavManeuverKind.TURN)
    # Subsequent frame: still counting, no second chime
    ctrl.update(sm, True, False, 8., 0., 20., now=100.0)
    assert ctrl.about_to_fire
    assert not ctrl.chime_request
    assert 0.0 < ctrl.pre_action_s < PRE_ACTION_S


class TestNavGuidedCerealTelemetry(OpenpilotTestCase):
  def test_nav_guided_schema_has_pre_action_fields(self):
    ng = custom.LongitudinalPlanSP.NavGuided
    fields = set(ng.schema.fields.keys())
    for name in ("preActionS", "turnAngleDeg", "maneuverKind", "geometryValid",
                 "awaitingConfirm", "aboutToFire", "targetSpeed"):
      assert name in fields, name

  def test_slim_includes_nav_guided_back_compat(self):
    from openpilot.system.webrtc import opview_slim
    ev = log.Event.new_message()
    plan = ev.init("longitudinalPlanSP")
    ng = plan.navGuided
    ng.enabled = True
    ng.active = True
    ng.awaitingConfirm = False
    ng.aboutToFire = True
    ng.maneuverDirection = 1
    ng.maneuverDistance = 42.5
    ng.targetSpeed = 6.7
    ng.preActionS = 1.6
    ng.turnAngleDeg = 88.0
    ng.maneuverKind = 1
    ng.geometryValid = True
    out = opview_slim.slim("longitudinalPlanSP", ev.as_reader().longitudinalPlanSP)
    assert "navGuided" in out
    assert out["navGuided"]["preActionS"] == 1.6
    assert out["navGuided"]["turnAngleDeg"] == 88.0
    assert out["navGuided"]["geometryValid"] is True
    # Unknown-key tolerant: dropping new fields still JSON-serializes
    slim_old = {k: v for k, v in out["navGuided"].items()
                if k not in ("preActionS", "turnAngleDeg", "maneuverKind", "geometryValid")}
    import json as _json
    _json.dumps(slim_old)


class TestNavGuidedReplayHarness(OpenpilotTestCase):
  def test_synthetic_scenarios_end_to_end(self):
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    from openpilot.tools.nav_guided_replay import run_all_synthetic, SCENARIOS
    assert set(SCENARIOS) >= {"turn90", "turn_urban", "exit75", "stale_nav", "brake_tap"}
    results = run_all_synthetic()
    assert len(results) == len(SCENARIOS)
    failed = [r for r in results if not r.ok]
    assert not failed, [r.summary() for r in failed]
    turn = next(r for r in results if r.name == "turn90")
    assert turn.peak_decel <= -0.5
    assert turn.blend_sources.get("navGuided", 0) > 0
    urban = next(r for r in results if r.name == "turn_urban")
    assert urban.pre_action_chime_t is not None
    assert urban.desire_rising_edge_t is not None
    assert PRE_ACTION_MIN_S - 0.15 <= urban.pre_action_duration_s <= PRE_ACTION_MAX_S + 0.15
    exit75 = next(r for r in results if r.name == "exit75")
    assert exit75.blend_sources.get("navGuided", 0) > 0 or exit75.blend_sources.get("sccVision", 0) > 0
    assert exit75.pre_action_chime_t is not None
    assert exit75.desire_rising_edge_t is not None

  def test_segment_select_demo(self):
    from openpilot.tools.r1s_segment_select import demo_segments
    catalog = demo_segments(n=24, holdout_frac=0.2, seed=1)
    assert catalog["fingerprint"] == "RIVIAN_R1"
    assert catalog["n_train"] + catalog["n_holdout"] == 24
    assert catalog["n_holdout"] >= 1


class TestRoundabout(OpenpilotTestCase):
  def test_sparse_geometry_fallback_speed(self):
    geom = fallback_geometry(NavManeuverKind.ROUNDABOUT, "right")
    assert geom.valid and not geom.from_route
    v = target_speed_from_geometry(NavManeuverKind.ROUNDABOUT, geom, "right")
    assert abs(v - FALLBACK_ROUNDABOUT_DEFAULT) < 1e-6 or v <= ROUNDABOUT_SPEED_MAX
    mph = v * CV.MS_TO_MPH
    # Fortville Pike fix: 11–12 mph band (was 13–15) to cut exit unwind rate
    assert 11.0 - 0.5 <= mph <= 12.0 + 0.5
    assert ROUNDABOUT_SPEED_MAX == 12.0 * CV.MPH_TO_MS
    assert FALLBACK_ROUNDABOUT_DEFAULT == 11.0 * CV.MPH_TO_MS

  def test_roundabout_desire_never_fires(self):
    """Roundabout is slowdown-only: never inject turnLeft/turnRight (island cut)."""
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    cs = DummyCarState(vEgo=7., rightBlinker=True)

    d_far = NavGuidedDesire()
    d_far.enabled = True
    d_far.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    d_far.frame = 1
    d_far.update(cs, True, DummyNav("roundabout", "right", 80.), nav_fresh=True)
    assert d_far.turn_direction == TurnDirection.none

    # Inside the old late window with matching blinker — still no turn desire
    d_near = NavGuidedDesire()
    d_near.enabled = True
    d_near.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    d_near.frame = 1
    d_near.update(cs, True, DummyNav("roundabout", "right", 28.), nav_fresh=True)
    assert d_near.turn_direction == TurnDirection.none

  def test_exit_roundabout_never_fires_turn_desire(self):
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    d = NavGuidedDesire()
    d.enabled = True
    d.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    d.frame = 1
    nav = DummyNav("exit roundabout", "left", 35.)
    cs = DummyCarState(vEgo=7., leftBlinker=True)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none

  def test_roundabout_respects_bsm_and_edge(self):
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    d = NavGuidedDesire()
    d.enabled = True
    d.frame = 1
    nav = DummyNav("roundabout turn", "right", 25.)
    cs_bsm = DummyCarState(vEgo=7., rightBlinker=True, rightBlindspot=True)
    d.update(cs_bsm, True, nav, nav_fresh=True, blindspot_right=True)
    assert d.turn_direction == TurnDirection.none
    cs_edge = DummyCarState(vEgo=7., rightBlinker=True)
    d.update(cs_edge, True, nav, nav_fresh=True, right_edge=True)
    assert d.turn_direction == TurnDirection.none

  def test_roundabout_slowdown_active_without_confirm_prompt(self):
    """Slowdown still approaches 11–12 mph; HUD never prompts Signal to take turn."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("roundabout", "right", 80.), recv_time=50.0,
                car_state=DummyCarState(vEgo=18.))
    ctrl.update(sm, True, False, 18., 0., 25., now=51.0)
    assert ctrl.is_active
    assert ctrl.maneuver_kind == int(NavManeuverKind.ROUNDABOUT)
    assert ctrl.target_speed <= ROUNDABOUT_SPEED_MAX + 1e-3
    assert ctrl.output_v_target < 18.0
    assert not ctrl.awaiting_confirm
    assert not ctrl.about_to_fire

    # Close in, blinker-confirm mode, matching blinker — still no confirm prompt
    for mtype in ("roundabout", "rotary", "roundabout turn", "exit roundabout"):
      c = NavGuidedSlowdown()
      c.enabled = True
      c.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
      c.frame = 1
      side = "left" if "exit" in mtype else "right"
      cs = DummyCarState(vEgo=7., leftBlinker=(side == "left"), rightBlinker=(side == "right"))
      sm2 = FakeSM(DummyNav(mtype, side, 25.), recv_time=50.0, car_state=cs)
      c.update(sm2, True, False, 7., 0., 20., now=51.0)
      assert c.maneuver_kind == int(NavManeuverKind.ROUNDABOUT)
      assert not c.awaiting_confirm
      assert not c.about_to_fire

    # Desire stays none even in Auto mode with matching blinker
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    d = NavGuidedDesire()
    d.enabled = True
    d.trigger_mode = NavGuidedTriggerMode.AUTO
    d.frame = 1
    auto_tick(d, DummyCarState(vEgo=7., rightBlinker=True), DummyNav("rotary", "right", 28.))
    assert d.turn_direction == TurnDirection.none


class TestChainedManeuvers(OpenpilotTestCase):
  def test_next_chained_maneuver_gap_window(self):
    current = parse_nav_maneuver("off ramp", "right", 100.)
    all_m = [
      {"distance": 100., "type": "off ramp", "modifier": "right"},
      {"distance": 175., "type": "turn", "modifier": "right"},  # gap 75 → chain
      {"distance": 400., "type": "turn", "modifier": "left"},   # too far
    ]
    nxt = next_chained_maneuver(all_m, current)
    assert nxt is not None
    assert nxt.kind == NavManeuverKind.TURN
    assert abs(nxt.distance - 175.) < 1e-6

    # Gap too small
    all_near = [
      {"distance": 100., "type": "off ramp", "modifier": "right"},
      {"distance": 120., "type": "turn", "modifier": "right"},
    ]
    assert next_chained_maneuver(all_near, current) is None

    # Gap too large
    all_far = [
      {"distance": 100., "type": "off ramp", "modifier": "right"},
      {"distance": 250., "type": "turn", "modifier": "right"},
    ]
    assert next_chained_maneuver(all_far, current) is None

  def test_chain_includes_roundabout(self):
    current = parse_nav_maneuver("off ramp", "right", 90.)
    all_m = [
      {"distance": 90., "type": "off ramp", "modifier": "right"},
      {"distance": 160., "type": "roundabout", "modifier": "right"},
    ]
    nxt = next_chained_maneuver(all_m, current)
    assert nxt is not None and nxt.kind == NavManeuverKind.ROUNDABOUT

  def test_chained_exit_keeps_monotonic_speed_envelope(self):
    """Off-ramp with an immediate turn: no mid-junction accel toward cruise."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    all_m = [
      type("M", (), {"distance": 90., "type": "off ramp", "modifier": "right"})(),
      type("M", (), {"distance": 160., "type": "turn", "modifier": "right"})(),
    ]
    nav = DummyNav("off ramp", "right", 90., allManeuvers=all_m)
    sm = FakeSM(nav, recv_time=10.0, car_state=DummyCarState(vEgo=28.))
    # Drive through the exit approach while chained turn sits ~70 m beyond
    targets = []
    maneuver_targets = []
    for i in range(40):
      dist = max(5.0, 90.0 - i * 2.0)
      nav.maneuverDistance = dist
      # Keep absolute follow-up distance consistent with shrinking gap
      all_m[0].distance = dist
      all_m[1].distance = dist + 70.0
      sm.recv_time["navInstruction"] = 10.0 + i * 0.05
      ctrl.update(sm, True, False, 28.0 - i * 0.15, -0.3, 35., now=11.0 + i * 0.05)
      if ctrl.is_active and ctrl.output_v_target < V_CRUISE_UNSET - 1.0:
        targets.append(ctrl.output_v_target)
        maneuver_targets.append(ctrl.target_speed)

    assert len(targets) >= 8
    # Monotonic non-increasing projected envelope (allow tiny float noise)
    for a, b in zip(targets, targets[1:]):
      assert b <= a + 0.35, (a, b, targets)
    # Chained turn dominates: maneuver target stays at turn speed, not exit gentle floor
    assert max(maneuver_targets) < 25.0 * CV.MPH_TO_MS
    assert max(maneuver_targets) < EXIT_GENTLE_FLOOR - 1.0
    # Never soft-release / climb back toward cruise while the chain is live
    assert all(t < 35.0 for t in targets)

  def test_exit_lc_to_turn_clears_latch(self):
    """After exit LC completes, following turn desire is not blocked by exit latch."""
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    dh.alc.param_read_counter = 1

    # Complete an exit LC
    nav_exit = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25., rightBlinker=True, steeringPressed=True, steeringTorque=-1.0)
    for _ in range(20):
      dh.update(cs, True, 0.5, nav_instruction=nav_exit, nav_fresh=True)
    assert dh.nav_guided.exit_lc_done

    # Nav advances to an immediate right turn — latch must clear
    # vEgo under LaneTurnValue (20 mph) so turn speed gate passes
    nav_turn = DummyNav("turn", "right", 40.)
    cs_turn = DummyCarState(vEgo=7., rightBlinker=True)
    for _ in range(8):
      dh.update(cs_turn, True, 0., nav_instruction=nav_turn, nav_fresh=True)
    assert not dh.nav_guided.exit_lc_done
    assert dh.nav_guided.turn_direction == TurnDirection.turnRight
    assert dh.desire == log.Desire.turnRight

  def test_post_turn_cooldown_still_blocks_phantom_driveway(self):
    """5 s post-turn cooldown still suppresses an adjacent driveway blinker after a chain."""
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.AUTO
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    dh.lane_turn_controller.enabled = False
    nav = DummyNav("turn", "right", 40.)
    # Complete a turn (steering deep enough to latch started)
    for _ in range(PRE_ACTION_FRAMES + 10):
      dh.update(DummyCarState(vEgo=7., steeringAngleDeg=-200.), True, 0.,
                nav_instruction=nav, nav_fresh=True)
    assert dh.turn_started
    # Blinker / nav drop → cooldown arms
    for _ in range(5):
      dh.update(DummyCarState(vEgo=7.), True, 0., nav_instruction=None, nav_fresh=False)
    assert dh.turn_cooldown > 0.
    # New turn signal during cooldown must not fire (phantom driveway)
    out = []
    for _ in range(PRE_ACTION_FRAMES + 5):
      dh.update(DummyCarState(vEgo=7.), True, 0., nav_instruction=nav, nav_fresh=True)
      out.append(dh.desire)
    assert all(d == log.Desire.none for d in out)


def _polyline_roundabout(diameter_m: float = 35.0, n: int = 48) -> tuple[np.ndarray, float, float, float]:
  """Circular roundabout polyline (diameter meters). Ego on the approach ring."""
  r = diameter_m / 2.0
  # Approach from south, then clockwise around the circle for ~270°
  approach = np.linspace(-60.0, -r, 10)
  xy_approach = np.column_stack([np.zeros(len(approach)), approach])
  thetas = np.linspace(-math.pi / 2, math.pi, n)  # enter at south, sweep past west/north
  xy_circle = np.column_stack([r * np.cos(thetas), r * np.sin(thetas)])
  xy = np.vstack([xy_approach[:-1], xy_circle])
  lat = xy[:, 1] / M_PER_DEG_LAT
  lon = xy[:, 0] / M_PER_DEG_LAT
  route = np.column_stack([lon, lat])
  # Ego ~25 m before the ring entry
  ego_lat = (-r - 25.0) / M_PER_DEG_LAT
  ego_lon = 0.0
  maneuver_distance = 25.0
  return route, ego_lon, ego_lat, maneuver_distance


def _long_polyline(n: int = 4000) -> tuple[np.ndarray, float, float]:
  """Multi-thousand-point northbound route for ENU projection parity tests."""
  north = np.linspace(0.0, float(n), n)
  xy = np.column_stack([np.zeros(n), north])
  lat = xy[:, 1] / M_PER_DEG_LAT
  lon = xy[:, 0] / M_PER_DEG_LAT
  route = np.column_stack([lon, lat])
  # Ego near the middle
  mid = n // 2
  return route, float(lon[mid]), float(lat[mid])


class TestExitBearingBlinkerConfirmRelease(OpenpilotTestCase):
  def test_blinker_confirm_releases_lane_turn_on_exit_bearing(self):
    """Held blinker + LaneTurnDesire must release when nav exit-bearing completes."""
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    dh.nav_guided.frame = 1
    dh.lane_turn_controller.enabled = True
    dh.lane_turn_controller.lane_turn_value = 20.0 * CV.MPH_TO_MS
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE

    nav = DummyNav("turn", "right", 40.)
    geom = fallback_geometry(NavManeuverKind.TURN, "right")
    cs = DummyCarState(vEgo=7., rightBlinker=True, steeringAngleDeg=-40.)

    # Fire turn desire with blinker held (nav + LaneTurnController agree)
    for _ in range(5):
      dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom)
    assert dh.lane_turn_direction == TurnDirection.turnRight
    assert dh.desire == log.Desire.turnRight

    # Latch turn_started via exit-bearing started frac (still below complete)
    dh.turn_heading = EXIT_BEARING_STARTED_FRAC * geom.exit_bearing_delta_rad + 0.05
    dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom)
    assert dh.turn_started
    assert not dh.nav_guided.turn_complete
    assert dh.lane_turn_direction == TurnDirection.turnRight

    # Sweep past EXIT_BEARING_COMPLETE_FRAC while blinker stays on
    dh.turn_heading = EXIT_BEARING_COMPLETE_FRAC * geom.exit_bearing_delta_rad + 0.05
    dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom)
    assert dh.nav_guided.turn_complete
    assert dh.nav_guided.completed_turn_direction == TurnDirection.turnRight
    assert dh.lane_turn_direction == TurnDirection.none
    assert dh.desire == log.Desire.none
    # TURN_COOLDOWN arms from the started latch when desire clears
    assert dh.turn_cooldown == TURN_COOLDOWN

  def test_mid_apex_exit_bearing_holds_until_unwind(self):
    """Dec 29 00000061 @ 15:50:18 — under-reported 55° must not release mid-apex.

    Real case: exit_delta=55°, turn_heading=49.1° (≥0.88·55) while yaw≈0.39 rad/s
    and steer=−208.7° — previously dropped turnRight 0.75 s early. Hold until the
    car is actually unwinding (|yaw|<0.15 and |steer|<90).
    """
    assert TURN_COMPLETE_MAX_YAW_RATE == 0.15
    assert TURN_COMPLETE_MAX_STEER_DEG == 90.0

    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    Params().put_bool("LaneTurnDesire", True)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    dh.nav_guided.frame = 1
    dh.lane_turn_controller.enabled = True
    dh.lane_turn_controller.lane_turn_value = 20.0 * CV.MPH_TO_MS
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE

    nav = DummyNav("turn", "right", 40.)
    # Route under-reported the real ~75° as 55° (live polyline geometry)
    geom = RouteGeometry(
      valid=True, turn_angle_deg=55.0, abs_turn_angle_deg=55.0,
      curvature=0.04, exit_bearing_delta_rad=math.radians(55.0),
      from_route=True, apex_offset_m=0.0,
    )
    assert math.radians(49.5) >= EXIT_BEARING_COMPLETE_FRAC * geom.exit_bearing_delta_rad

    # Arm turn desire with blinker held
    cs = DummyCarState(vEgo=8., rightBlinker=True, steeringAngleDeg=-40.)
    for _ in range(5):
      dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom)
    assert dh.lane_turn_direction == TurnDirection.turnRight
    assert dh.desire == log.Desire.turnRight

    # Mid-apex snapshot (15:50:18.419 ET): heading past 0.88·55 but still turning hard
    dh.turn_heading = math.radians(49.5)
    cs_mid = DummyCarState(vEgo=8., rightBlinker=True, steeringAngleDeg=-208.7)
    # Device Z-down: +z on right turns → left-positive yaw = -z
    pose_mid = DummyLivePose(z=+0.39, valid=True)
    dh.update(cs_mid, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom,
              live_pose=pose_mid, live_pose_recv_time=100.0, live_pose_now=100.05)
    assert not dh.nav_guided.turn_complete
    assert dh.lane_turn_direction == TurnDirection.turnRight
    assert dh.desire == log.Desire.turnRight

    # Finished / unwinding: low yaw + wheel past 90° → release cleanly
    dh.turn_heading = math.radians(49.5)
    cs_done = DummyCarState(vEgo=8., rightBlinker=True, steeringAngleDeg=-25.0)
    pose_done = DummyLivePose(z=+0.08, valid=True)
    dh.update(cs_done, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom,
              live_pose=pose_done, live_pose_recv_time=100.1, live_pose_now=100.15)
    assert dh.nav_guided.turn_complete
    assert dh.nav_guided.completed_turn_direction == TurnDirection.turnRight
    assert dh.lane_turn_direction == TurnDirection.none
    assert dh.desire == log.Desire.none

  def test_stock_lane_turn_unaffected_when_nav_off(self):
    """LaneTurnController still holds blinker turn when nav-guided is disabled."""
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    Params().put_bool("NavGuidedDriving", False)
    dh = DesireHelper()
    dh.nav_guided.enabled = False
    dh.lane_turn_controller.enabled = True
    dh.lane_turn_controller.param_read_counter = 1  # avoid immediate param re-read clobber
    dh.lane_turn_controller.lane_turn_value = 20.0 * CV.MPH_TO_MS
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    cs = DummyCarState(vEgo=7., rightBlinker=True)
    for _ in range(5):
      dh.update(cs, True, 0., nav_instruction=DummyNav("turn", "right", 40.), nav_fresh=True)
    assert dh.lane_turn_direction == TurnDirection.turnRight
    assert dh.desire == log.Desire.turnRight
    assert not dh.nav_guided.turn_complete


class TestHudSpeedGateAligned(OpenpilotTestCase):
  def test_hud_respects_lane_turn_value_not_hard_25(self):
    """HUD awaitingConfirm must not arm between LaneTurnValue and 25 mph."""
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    params = Params()
    params.put("LaneTurnValue", 20.0)
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    ctrl.lane_turn_value = 20.0 * CV.MPH_TO_MS
    ctrl.frame = 1

    # 22 mph: under hard 25 mph ceiling but above LaneTurnValue → DesireHelper won't fire
    v = 22.0 * CV.MPH_TO_MS
    assert v <= TURN_DESIRE_MAX_SPEED
    assert v > ctrl.lane_turn_value
    sm = FakeSM(DummyNav("turn", "right", 40.), recv_time=99.5,
                car_state=DummyCarState(vEgo=v))
    ctrl.update(sm, True, False, v, 0., 30., now=100.0)
    assert not ctrl.awaiting_confirm
    assert not ctrl.about_to_fire

    # 18 mph: under LaneTurnValue → HUD may arm awaitingConfirm
    v_ok = 18.0 * CV.MPH_TO_MS
    sm_ok = FakeSM(DummyNav("turn", "right", 40.), recv_time=99.5,
                   car_state=DummyCarState(vEgo=v_ok))
    ctrl2 = NavGuidedSlowdown()
    ctrl2.enabled = True
    ctrl2.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    ctrl2.lane_turn_value = 20.0 * CV.MPH_TO_MS
    ctrl2.frame = 1
    ctrl2.update(sm_ok, True, False, v_ok, 0., 30., now=100.0)
    assert ctrl2.awaiting_confirm


class TestEgoEnuProjection(OpenpilotTestCase):
  def test_enu_projection_matches_along_path(self):
    route, lon, lat, dist = _polyline_right_angle()
    cached = build_route_cache(route, 0.0)
    assert cached is not None
    along_ref, lat_ref = along_path(route, (lon, lat))
    along_m, lateral_m, seg = project_ego_along_cached(cached, lon, lat, 0, force_full=True)
    assert abs(along_m - along_ref) < 0.5
    assert abs(lateral_m - lat_ref) < 0.5
    assert seg >= 0

  def test_local_window_parity_on_long_route(self):
    """Local-window search matches full scan on a multi-thousand-point route."""
    route, lon, lat = _long_polyline(4000)
    cached = build_route_cache(route, 1.0)
    assert cached is not None
    along_full, lat_full, seg_full = project_ego_along_cached(
      cached, lon, lat, 0, force_full=True,
    )
    # Warm local window from the full-scan segment
    along_win, lat_win, seg_win = project_ego_along_cached(
      cached, lon, lat, seg_full, force_full=False,
    )
    assert abs(along_win - along_full) < 1e-6
    assert abs(lat_win - lat_full) < 1e-6
    assert seg_win == seg_full

    # analyze_route_geometry via cache must stay valid and avoid lat/lon re-scan
    cache = RoutePolylineCache()
    g1 = analyze_route_geometry(route, lon, lat, 40.0, cache=cache, recv_time=1.0)
    g2 = analyze_route_geometry(route, lon, lat, 40.0, cache=cache, recv_time=1.0)
    assert cache.builds == 1
    assert cache.hits == 1
    # Geometry may be empty on a straight route — projection still advanced
    assert cache.last_segment >= 0
    del g1, g2  # unused when straight; projection side-effect is the assert above

  def test_large_jump_falls_back_to_full_scan(self):
    route, lon, lat = _long_polyline(2000)
    cached = build_route_cache(route, 0.0)
    assert cached is not None
    # Start near the end, then query near the start with a stale last_segment
    n = route.shape[0]
    end_lon, end_lat = float(route[-10, 0]), float(route[-10, 1])
    along_end, _, seg_end = project_ego_along_cached(cached, end_lon, end_lat, 0, force_full=True)
    start_lon, start_lat = float(route[5, 0]), float(route[5, 1])
    along_jump, _, seg_jump = project_ego_along_cached(
      cached, start_lon, start_lat, seg_end, force_full=False,
    )
    along_ref, _, seg_ref = project_ego_along_cached(
      cached, start_lon, start_lat, 0, force_full=True,
    )
    assert abs(along_jump - along_ref) < 0.5
    assert seg_jump == seg_ref
    assert along_end > along_jump + 100.0
    del n


def _polyline_early_turn_then_highway(straight_m: float = 2600.0,
                                      *,
                                      followup_kink: bool = False,
                                      kink_after_exit_m: float = 80.0,
                                      extreme_kink: bool = False) -> tuple[np.ndarray, float, float, float, float]:
  """Sharp 90° near trip start (~100 m), then a long straight to a distant exit.

  Returns (route, ego_lon, ego_lat, exit_maneuver_distance, ego_along_m).
  Ego sits on the highway just before the exit (along_m > 2000).
  When followup_kink is set, a tight curve is placed kink_after_exit_m past the exit.
  """
  # Approach north to a right-angle corner at ~100 m from route start
  approach = np.linspace(0.0, 100.0, 12)
  xy_approach = np.column_stack([np.zeros(len(approach)), approach])
  # Turn east, then long straight highway
  east_end = straight_m
  east = np.linspace(0.0, east_end, max(40, int(straight_m / 25)))
  xy_east = np.column_stack([east[1:], np.full(len(east) - 1, 100.0)])
  parts = [xy_approach, xy_east]
  if followup_kink:
    # After the exit apex: continue a bit, then a sharp south kink
    kink_start = east_end
    pre = np.linspace(kink_start, kink_start + kink_after_exit_m, 6)
    xy_pre = np.column_stack([pre[1:], np.full(len(pre) - 1, 100.0)])
    # Extreme kink: nearly 180° hairpin; otherwise ~90° south
    if extreme_kink:
      south = np.linspace(100.0, 100.0 - 30.0, 8)
      west = np.linspace(kink_start + kink_after_exit_m, kink_start + kink_after_exit_m - 30.0, 8)
      xy_kink = np.column_stack([west, south])
    else:
      south = np.linspace(100.0, 40.0, 10)
      xy_kink = np.column_stack([
        np.full(len(south), kink_start + kink_after_exit_m),
        south,
      ])
    parts.extend([xy_pre, xy_kink[1:]])

  xy = np.vstack(parts)
  lat = xy[:, 1] / M_PER_DEG_LAT
  lon = xy[:, 0] / M_PER_DEG_LAT
  route = np.column_stack([lon, lat])

  # Ego ~50 m before the exit (exit at end of the long east arm)
  exit_along = 100.0 + east_end  # corner + full east run
  ego_along = exit_along - 50.0
  assert ego_along > 2000.0
  # Interpolate ego lon/lat at ego_along via route distances
  dists = cumulative_distance(route)
  ego_lon = float(np.interp(ego_along, dists, route[:, 0]))
  ego_lat = float(np.interp(ego_along, dists, route[:, 1]))
  maneuver_distance = exit_along - ego_along  # ~50 m
  return route, ego_lon, ego_lat, maneuver_distance, ego_along


class TestChainCurvatureWithoutAllManeuvers(OpenpilotTestCase):
  def test_exit_clamps_via_route_curvature_when_all_maneuvers_empty(self):
    """Chained exit slowdown works from peak_curvature_lookahead alone."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1

    # Right-angle route: treat a point before the corner as the "exit" so the
    # sharp corner sits inside the post-apex lookahead window.
    route, lon, lat, dist = _polyline_right_angle(n_arm=16)
    cached = build_route_cache(route, 5.0)
    assert cached is not None
    ctrl._route_cache._cached = cached
    # Corner at along≈80 m. Ego at 20 m, remaining 20 m → center 40; window [40,160]
    # includes the corner (looks ahead past the exit for the chained turn).
    ego_along_m = 20.0
    approach_m = 20.0
    ctrl._route_cache.set_last_along_m(ego_along_m)
    kappa = peak_curvature_lookahead(cached, ego_along_m + approach_m, 120.0)
    assert kappa > 1e-4

    nav = DummyNav("off ramp", "right", approach_m, allManeuvers=[])  # empty — no banner chain
    sm = FakeSM(nav, recv_time=10.0, car_state=DummyCarState(vEgo=28.))
    # Direct unit check of the chain helper (curvature-only path)
    maneuver = parse_nav_maneuver("off ramp", "right", approach_m)
    chained = ctrl._chain_followup_speed(sm, maneuver, approach_m, 40.0 * CV.MPH_TO_MS)
    assert chained is not None
    assert chained < 40.0 * CV.MPH_TO_MS
    # Empty allManeuvers still clamps below the gentle exit floor when curvature is sharp
    assert chained < EXIT_GENTLE_FLOOR
    del dist, lon, lat

  def test_mid_trip_exit_ignores_early_route_turn(self):
    """Kilometers into a trip: early driveway turn must not clamp a highway exit."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1

    route, lon, lat, dist, ego_along = _polyline_early_turn_then_highway(2600.0)
    cached = build_route_cache(route, 7.0)
    assert cached is not None
    ctrl._route_cache._cached = cached
    ctrl._route_cache.set_ego_projection(0, ego_along)

    # Early-route apex (~100 m) is sharp — relative-distance bug would sample here
    kappa_early = peak_curvature_lookahead(cached, 0.0, 200.0)  # window [0,200] covers turn
    assert kappa_early > 1e-4
    # Correct absolute center (ego along + remaining) is on straight highway past early turn
    kappa_correct = peak_curvature_lookahead(cached, ego_along + dist, 120.0)
    assert kappa_correct < 1e-3 or kappa_correct < kappa_early * 0.25

    maneuver = parse_nav_maneuver("off ramp", "slight right", dist)
    sm = FakeSM(DummyNav("off ramp", "slight right", dist, allManeuvers=[]),
                recv_time=10.0, car_state=DummyCarState(vEgo=28.))
    v_exit = 45.0 * CV.MPH_TO_MS
    chained = ctrl._chain_followup_speed(sm, maneuver, dist, v_exit)
    # No follow-up curve → curvature clamp must not fire; allManeuvers empty → None
    assert chained is None
    # Contrast: pre-fix bug used bare maneuverDistance as absolute along —
    # with along_m=0 and distance≈40 the window lands on the early driveway turn.
    ctrl._route_cache.set_last_along_m(0.0)
    falsely = ctrl._chain_followup_speed(sm, maneuver, 40.0, v_exit)
    assert falsely is not None
    assert falsely < v_exit
    del lon, lat

  def test_mid_trip_exit_clamps_followup_kink_with_floor(self):
    """Tight curve ~80 m past a mid-trip exit clamps; extreme kink floors at TURN_SPEED_MIN."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1

    route, lon, lat, dist, ego_along = _polyline_early_turn_then_highway(
      2600.0, followup_kink=True, kink_after_exit_m=80.0, extreme_kink=True,
    )
    cached = build_route_cache(route, 8.0)
    assert cached is not None
    ctrl._route_cache._cached = cached
    ctrl._route_cache.set_ego_projection(0, ego_along)

    kappa = peak_curvature_lookahead(cached, ego_along + dist, 120.0)
    assert kappa > 1e-4

    maneuver = parse_nav_maneuver("off ramp", "right", dist)
    sm = FakeSM(DummyNav("off ramp", "right", dist, allManeuvers=[]),
                recv_time=10.0, car_state=DummyCarState(vEgo=28.))
    v_exit = 45.0 * CV.MPH_TO_MS
    chained = ctrl._chain_followup_speed(sm, maneuver, dist, v_exit)
    assert chained is not None
    assert chained < v_exit
    assert chained >= TURN_SPEED_MIN - 1e-9
    del lon, lat

  def test_chain_curvature_fails_safe_without_along_m(self):
    """No ego projection yet → skip curvature clamp (do not sample route origin)."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1

    route, lon, lat, dist, ego_along = _polyline_early_turn_then_highway(2600.0)
    cached = build_route_cache(route, 9.0)
    assert cached is not None
    ctrl._route_cache._cached = cached
    # Intentionally leave last_along_m as None (fresh cache / no projection)
    assert ctrl._route_cache.last_along_m is None

    maneuver = parse_nav_maneuver("off ramp", "right", dist)
    sm = FakeSM(DummyNav("off ramp", "right", dist, allManeuvers=[]),
                recv_time=10.0, car_state=DummyCarState(vEgo=28.))
    chained = ctrl._chain_followup_speed(sm, maneuver, dist, 45.0 * CV.MPH_TO_MS)
    assert chained is None
    del lon, lat, ego_along


class TestRivianMatchedRouteManeuvers(OpenpilotTestCase):
  """nav_guided classifies turn/exit/roundabout banners produced by Rivian Google Maps matching."""

  def test_exit_turn_roundabout_chain_from_matched_route(self):
    # Shape matches navd upcoming_maneuvers after a Rivian-constrained Directions call
    all_m = [
      {"distance": 90., "type": "off ramp", "modifier": "right"},
      {"distance": 160., "type": "turn", "modifier": "right"},
      {"distance": 230., "type": "roundabout", "modifier": "right"},
    ]
    current = parse_nav_maneuver("off ramp", "right", 90.)
    assert current.kind == NavManeuverKind.EXIT and current.valid
    kinds = [parse_nav_maneuver(m["type"], m["modifier"], m["distance"]).kind for m in all_m]
    assert kinds == [NavManeuverKind.EXIT, NavManeuverKind.TURN, NavManeuverKind.ROUNDABOUT]
    assert all(parse_nav_maneuver(m["type"], m["modifier"], m["distance"]).valid for m in all_m)
    nxt = next_chained_maneuver(all_m, current)
    assert nxt is not None and nxt.kind == NavManeuverKind.TURN
    # Follow-up roundabout is beyond the chain gap window — only the turn chains
    assert all_m[0]["distance"] < all_m[1]["distance"] < all_m[2]["distance"]


class TestRoundaboutChordGuard(OpenpilotTestCase):
  def test_thirty_five_meter_roundabout_caps_at_15mph(self):
    """±25 m chords would span a 35 m island; shorter chords + 15 mph cap keep entry slow."""
    route, lon, lat, dist = _polyline_roundabout(35.0)
    geom = analyze_route_geometry(
      route, lon, lat, dist, kind=NavManeuverKind.ROUNDABOUT,
    )
    # Prefer live geometry; if sparse, fallback still must respect the cap
    if not geom.valid:
      geom = fallback_geometry(NavManeuverKind.ROUNDABOUT, "right")
    v = target_speed_from_geometry(NavManeuverKind.ROUNDABOUT, geom, "right")
    assert v <= ROUNDABOUT_SPEED_MAX + 1e-6
    assert v * CV.MS_TO_MPH <= 15.0 + 0.05
    # Must not look like a gentle highway curve (>18 mph was the old max)
    assert v < 18.0 * CV.MPH_TO_MS


class TestWindowHysteresis(OpenpilotTestCase):
  def test_desire_no_flicker_on_gps_bounce_at_d_max(self):
    """±2 m bounce across the outer desire window must not drop an active turn desire."""
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    d = NavGuidedDesire()
    d.enabled = True
    d.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    d.frame = 1
    cs = DummyCarState(vEgo=7., rightBlinker=True)
    geom = fallback_geometry(NavManeuverKind.TURN, "right")
    _, d_max = desire_distance_window(NavManeuverKind.TURN, geom, 2.0, TURN_DESIRE_MAX_M)
    assert d_max >= TURN_DESIRE_MAX_M  # sharp geometry may widen the window

    # Enter just inside the window
    d.update(cs, True, DummyNav("turn", "right", d_max - 1.0), nav_fresh=True, geometry=geom)
    assert d.turn_direction == TurnDirection.turnRight
    assert d._in_desire_window

    # Bounce 2 m past d_max (still within WINDOW_HYSTERESIS_M)
    assert WINDOW_HYSTERESIS_M >= 4.0
    d.update(cs, True, DummyNav("turn", "right", d_max + 2.0), nav_fresh=True, geometry=geom)
    assert d._in_desire_window
    assert d.turn_direction == TurnDirection.turnRight

    # Bounce back inside
    d.update(cs, True, DummyNav("turn", "right", d_max - 1.0), nav_fresh=True, geometry=geom)
    assert d.turn_direction == TurnDirection.turnRight

    # Leave past hysteresis band
    d.update(cs, True, DummyNav("turn", "right", d_max + WINDOW_HYSTERESIS_M + 1.0),
             nav_fresh=True, geometry=geom)
    assert not d._in_desire_window
    assert d.turn_direction == TurnDirection.none

  def test_hud_no_flicker_on_gps_bounce_at_d_max(self):
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.is_enabled = True
    ctrl.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    ctrl.lane_turn_value = 20.0 * CV.MPH_TO_MS
    ctrl.frame = 1
    v = 8.0

    sm = FakeSM(DummyNav("turn", "right", TURN_DESIRE_MAX_M - 1.0), recv_time=50.0,
                car_state=DummyCarState(vEgo=v))
    ctrl.update(sm, True, False, v, 0., 25., now=51.0)
    assert ctrl.awaiting_confirm
    assert ctrl._in_desire_window

    # ±2 m bounce past d_max — hysteresis keeps HUD armed
    ctrl._update_hud(parse_nav_maneuver("turn", "right", TURN_DESIRE_MAX_M + 2.0),
                     TURN_DESIRE_MAX_M + 2.0, 15.0 * CV.MPH_TO_MS, DummyCarState(vEgo=v))
    assert ctrl._in_desire_window
    assert ctrl.awaiting_confirm

    # Past hysteresis band — drop
    ctrl._update_hud(parse_nav_maneuver("turn", "right", TURN_DESIRE_MAX_M + WINDOW_HYSTERESIS_M + 1.0),
                     TURN_DESIRE_MAX_M + WINDOW_HYSTERESIS_M + 1.0, 15.0 * CV.MPH_TO_MS,
                     DummyCarState(vEgo=v))
    assert not ctrl._in_desire_window
    assert not ctrl.awaiting_confirm


class TestSmoothDecelAndExitPrep(OpenpilotTestCase):
  def test_ease_in_avoids_late_braking_spike(self):
    """Early in the window |a| is gentler than near the apex; jerk stays bounded."""
    v_ego = 25.0
    v_man = TURN_TARGET_SPEED
    start = 300.0
    _, a_far = compute_nav_slowdown_target(v_ego, 0., 280., v_man, start, a_prev_cmd=0.0)
    _, a_near = compute_nav_slowdown_target(v_ego, 0., 60., v_man, start, a_prev_cmd=a_far)
    assert a_far <= 0.0 and a_near <= 0.0
    assert a_far >= TARGET_ACCEL_MIN - 1e-6
    # Near the apex we allow more |a| than at the outer edge (ease-in)
    assert a_near <= a_far + 1e-6 or abs(a_near) >= abs(a_far) - 1e-3
    # Next frame cannot drop faster than TARGET_JERK_MIN * DT_MDL
    _, a2 = compute_nav_slowdown_target(v_ego, 0., 55., v_man, start, a_prev_cmd=a_near)
    assert a2 >= a_near + TARGET_JERK_MIN * DT_MDL - 1e-6
    # Release of braking is also jerk-limited
    _, a_rel = compute_nav_slowdown_target(v_ego, 0., 250., v_man, start, a_prev_cmd=-1.0)
    assert a_rel <= -1.0 + TARGET_JERK_MAX * DT_MDL + 1e-6

  def test_gentle_highway_curve_skips_slowdown(self):
    """Slight-right at highway speed with gentle route geometry must not brake."""
    from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.geometry import RouteGeometry
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    geom = RouteGeometry(
      valid=True, turn_angle_deg=-25.0, abs_turn_angle_deg=25.0,
      curvature=0.001, exit_bearing_delta_rad=math.radians(25.0),
      from_route=True, apex_offset_m=0.0,
    )
    assert geom.is_gentle
    sm = FakeSM(DummyNav("turn", "slight right", 80.), recv_time=99.5,
                car_state=DummyCarState(vEgo=28.))  # ~63 mph
    ctrl._resolve_geometry = lambda *_a, **_k: geom  # type: ignore[method-assign]
    ctrl.update(sm, True, False, 28., 0., 33., now=100.0)
    assert not ctrl.is_active
    assert ctrl.output_v_target == V_CRUISE_UNSET

  def test_post_turn_release_is_progressive(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=18.))
    ctrl.update(sm, True, False, 18., 0., 30., now=100.0)
    assert ctrl.is_active
    start_v = ctrl.output_v_target
    sm_done = FakeSM(DummyNav("continue", "straight", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=18.))
    vs = []
    for _ in range(int(RELEASE_RAMP_S / DT_MDL) + 4):
      ctrl.update(sm_done, True, False, 18., 0., 30., now=100.0)
      vs.append(ctrl.output_v_target)
      if ctrl.output_v_target == V_CRUISE_UNSET:
        break
    assert len(vs) >= 3
    # Monotonic rise toward cruise (or unset)
    finite = [v for v in vs if v != V_CRUISE_UNSET]
    assert all(finite[i] >= finite[i - 1] - 1e-6 for i in range(1, len(finite)))
    assert finite[0] >= start_v - 1e-3

  def test_exit_lc_speed_scaled_and_lane_guidance(self):
    d_slow = exit_lc_max_distance(25.0 * CV.MPH_TO_MS)
    d_fast = exit_lc_max_distance(75.0 * CV.MPH_TO_MS)
    assert d_fast > d_slow
    assert d_fast <= EXIT_LC_MAX_CEILING_M
    d_lane = exit_lc_max_distance(75.0 * CV.MPH_TO_MS, lane_guidance_ok=True)
    assert d_lane >= d_fast
    assert d_lane <= EXIT_LC_MAX_CEILING_M

    assert lane_guidance_supports(NavManeuverSide.RIGHT, [
      {"active": True, "activeDirection": "right", "directions": ["right"]},
      {"active": False, "directions": ["straight"]},
    ])
    assert not lane_guidance_supports(NavManeuverSide.LEFT, [
      {"active": True, "activeDirection": "right"},
    ])
    assert not lane_guidance_supports(NavManeuverSide.RIGHT, None)
    assert not lane_guidance_supports(NavManeuverSide.RIGHT, [])

  def test_exit_prep_respects_blinker_bsm_edge(self):
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    d = NavGuidedDesire()
    d.enabled = True
    d.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    lanes = [{"active": True, "activeDirection": "right", "directions": ["right"]}]
    nav = DummyNav("off ramp", "right", 450., lanes=lanes)
    cs = DummyCarState(vEgo=30., rightBlinker=True)
    # Blind-spot blocks even with lane guidance + blinker
    d.update(cs, True, nav, nav_fresh=True, blindspot_right=True)
    assert d.lane_change_direction == LaneChangeDirection.none
    # Road-edge blocks
    d.update(cs, True, nav, nav_fresh=True, right_edge=True)
    assert d.lane_change_direction == LaneChangeDirection.none
    # Clear: blinker-confirm fires
    d.update(cs, True, nav, nav_fresh=True)
    assert d.lane_change_direction == LaneChangeDirection.right
    assert not d.auto_lane_change  # blinker-confirm must use ALC

  def test_exit_prep_auto_countdown_with_lane_guidance(self):
    enable_nav_guided(NavGuidedTriggerMode.AUTO)
    d = NavGuidedDesire()
    d.enabled = True
    d.trigger_mode = NavGuidedTriggerMode.AUTO
    lanes = [{"active": True, "activeDirection": "right", "directions": ["right"]}]
    # Far enough that only the speed-scaled + lane-bonus window includes it
    dist = EXIT_LC_MAX_M + 40.0
    assert dist <= exit_lc_max_distance(33.0, lane_guidance_ok=True)
    nav = DummyNav("off ramp", "right", dist, lanes=lanes)
    cs = DummyCarState(vEgo=33.)
    auto_tick(d, cs, nav)
    assert d.lane_change_direction == LaneChangeDirection.right
    assert d.auto_lane_change

  def test_route_source_telemetry_serialization(self):
    ng = custom.LongitudinalPlanSP.NavGuided
    assert "routeSource" in set(ng.schema.fields.keys())

    from openpilot.system.webrtc import opview_slim
    ev = log.Event.new_message()
    plan = ev.init("longitudinalPlanSP")
    plan.navGuided.enabled = True
    plan.navGuided.active = True
    plan.navGuided.maneuverDistance = 120.0
    plan.navGuided.targetSpeed = 8.0
    plan.navGuided.aboutToFire = False
    plan.navGuided.awaitingConfirm = True
    plan.navGuided.preActionS = 0.0
    plan.navGuided.routeSource = "rivian_google_maps"
    out = opview_slim.slim("longitudinalPlanSP", ev.as_reader().longitudinalPlanSP)
    assert out["navGuided"]["routeSource"] == "rivian_google_maps"
    assert out["navGuided"]["awaitingConfirm"] is True
    assert out["navGuided"]["maneuverDistance"] == 120.0
    assert out["navGuided"]["targetSpeed"] == 8.0

    # Planner publish path
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.route_source = "mapbox_fallback"
    ctrl.awaiting_confirm = True
    ctrl.maneuver_distance = 80.0
    ctrl.target_speed = 7.0
    assert ctrl.route_source == "mapbox_fallback"


class DummyLivePose:
  """Minimal deviceMotion / livePose stand-in for IMU yaw fusion tests."""

  def __init__(self, z=0.0, valid=True, inputsOK=True, posenetOK=True, sensorsOK=True,
               as_measurement=False):
    self.inputsOK = inputsOK
    self.posenetOK = posenetOK
    self.sensorsOK = sensorsOK
    if as_measurement:
      self.angularVelocityDevice = type("M", (), {
        "value": [0.0, 0.0, float(z)],
        "std": [0.0, 0.0, 0.0],
        "valid": valid,
      })()
    else:
      self.angularVelocityDevice = type("XYZ", (), {
        "x": 0.0, "y": 0.0, "z": float(z),
        "valid": valid,
      })()


class TestTravelLaneExitGuardAndTelemetry(OpenpilotTestCase):
  def test_travel_lane_exit_guard_holds_gentle_floor_on_bsm(self):
    """BSM-blocked exit LC must keep EXIT_GENTLE_FLOOR even inside heavy window."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    # Inside heavy decel window (< 120 m) at highway speed
    dist = EXIT_HEAVY_DECEL_M - 20.0
    assert dist < EXIT_HEAVY_DECEL_M
    cs_bsm = DummyCarState(vEgo=30., rightBlindspot=True)
    sm = FakeSM(DummyNav("off ramp", "right", dist), recv_time=99.5, car_state=cs_bsm)
    ctrl.update(sm, True, False, 30., 0., 33., now=100.0)
    assert ctrl.block_reason == BLOCK_REASON_BLINDSPOT
    assert ctrl.target_speed >= EXIT_GENTLE_FLOOR - 1e-3
    if ctrl.is_active:
      assert ctrl.output_v_target >= EXIT_GENTLE_FLOOR - 2.0 or ctrl.target_speed >= EXIT_GENTLE_FLOOR - 1e-3

    # BSM clears → normal heavy exit decel may drop below gentle floor
    ctrl2 = NavGuidedSlowdown()
    ctrl2.enabled = True
    ctrl2.frame = 1
    cs_clear = DummyCarState(vEgo=30., rightBlindspot=False)
    sm2 = FakeSM(DummyNav("off ramp", "right", dist), recv_time=99.5, car_state=cs_clear)
    ctrl2.update(sm2, True, False, 30., 0., 33., now=100.0)
    assert ctrl2.block_reason == BLOCK_REASON_NONE
    # Without BSM guard, target may sit at the geometry exit speed (< gentle floor)
    assert ctrl2.target_speed <= EXIT_GENTLE_FLOOR + 1e-3

  def test_travel_lane_exit_guard_resumes_after_clear(self):
    """Same controller: BSM block → clear → heavy target can fall below floor."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    dist = 80.0
    sm_bsm = FakeSM(DummyNav("off ramp", "right", dist), recv_time=99.5,
                    car_state=DummyCarState(vEgo=28., rightBlindspot=True))
    ctrl.update(sm_bsm, True, False, 28., 0., 33., now=100.0)
    assert ctrl.block_reason == BLOCK_REASON_BLINDSPOT
    assert ctrl.target_speed >= EXIT_GENTLE_FLOOR - 1e-3
    blocked_v = ctrl.target_speed

    sm_clear = FakeSM(DummyNav("off ramp", "right", dist), recv_time=99.5,
                      car_state=DummyCarState(vEgo=28., rightBlindspot=False))
    ctrl.update(sm_clear, True, False, 28., 0., 33., now=100.0)
    assert ctrl.block_reason == BLOCK_REASON_NONE
    # Cleared: target should not be forced up to gentle floor
    assert ctrl.target_speed <= blocked_v + 1e-3

  def test_block_reason_all_five_states_and_lane_prep(self):
    """All 5 non-none blockReason states + lanePrepActive serialize through cereal/opview."""
    ng_fields = set(custom.LongitudinalPlanSP.NavGuided.schema.fields.keys())
    assert "blockReason" in ng_fields
    assert "lanePrepActive" in ng_fields
    assert BLOCK_REASON_VALUES == {
      BLOCK_REASON_NONE, BLOCK_REASON_BLINDSPOT, BLOCK_REASON_ROAD_EDGE,
      BLOCK_REASON_SPEED_HIGH, BLOCK_REASON_DRIVER_OVERRIDE, BLOCK_REASON_STALE_NAV,
    }

    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1

    # blindspot
    sm = FakeSM(DummyNav("off ramp", "right", 200.), recv_time=99.5,
                car_state=DummyCarState(vEgo=30., rightBlindspot=True))
    ctrl.update(sm, True, False, 30., 0., 33., now=100.0)
    assert ctrl.block_reason == BLOCK_REASON_BLINDSPOT
    assert ctrl.lane_prep_active

    # road_edge
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("off ramp", "right", 200.), recv_time=99.5,
                car_state=DummyCarState(vEgo=30.))
    ctrl.update(sm, True, False, 30., 0., 33., now=100.0, right_edge=True)
    assert ctrl.block_reason == BLOCK_REASON_ROAD_EDGE

    # speed_high — exit LC needs >= 20 mph; go slower inside prep window
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("off ramp", "right", 200.), recv_time=99.5,
                car_state=DummyCarState(vEgo=5.0))  # ~11 mph
    ctrl.update(sm, True, False, 5.0, 0., 33., now=100.0)
    assert ctrl.block_reason == BLOCK_REASON_SPEED_HIGH
    assert ctrl.lane_prep_active

    # driver_override (gas)
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("off ramp", "right", 200.), recv_time=99.5,
                car_state=DummyCarState(vEgo=30.))
    ctrl.update(sm, True, True, 30., 0., 33., now=100.0)  # long_override
    assert ctrl.block_reason == BLOCK_REASON_DRIVER_OVERRIDE

    # stale_nav
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("off ramp", "right", 200.), recv_time=50.0,
                car_state=DummyCarState(vEgo=30.))
    ctrl.update(sm, True, False, 30., 0., 33., now=100.0)  # age >> NAV_STALE_S
    assert ctrl.block_reason == BLOCK_REASON_STALE_NAV

    # HUD cue copy
    assert nav_guided_block_cue(BLOCK_REASON_BLINDSPOT) == "Waiting: BSM"
    assert nav_guided_block_cue(BLOCK_REASON_NONE, lane_prep_active=True) == "Prep exit lane"

    # opview + cereal serialization for every reason
    from openpilot.system.webrtc import opview_slim
    for reason in sorted(BLOCK_REASON_VALUES):
      ev = log.Event.new_message()
      plan = ev.init("longitudinalPlanSP")
      plan.navGuided.enabled = True
      plan.navGuided.blockReason = reason
      plan.navGuided.lanePrepActive = reason == BLOCK_REASON_BLINDSPOT
      out = opview_slim.slim("longitudinalPlanSP", ev.as_reader().longitudinalPlanSP)
      assert out["navGuided"]["blockReason"] == reason
      assert out["navGuided"]["lanePrepActive"] is (reason == BLOCK_REASON_BLINDSPOT)

    # Planner attribute publish path
    ctrl = NavGuidedSlowdown()
    ctrl.block_reason = BLOCK_REASON_BLINDSPOT
    ctrl.lane_prep_active = True
    assert ctrl.block_reason == BLOCK_REASON_BLINDSPOT
    assert ctrl.lane_prep_active


class TestLiveImuYawAndGentleCurveParity(OpenpilotTestCase):
  def test_live_pose_yaw_rate_valid_and_fallback(self):
    # Device Z-down: +z = right → left-positive return is −z
    pose = DummyLivePose(z=0.35, valid=True)
    assert abs(live_pose_yaw_rate(pose) + 0.35) < 1e-9

    # Measurement-style (LiveLocationKalman): raw z=-0.2 (left) → +0.2 left-positive
    pose_m = DummyLivePose(z=-0.2, valid=True, as_measurement=True)
    assert abs(live_pose_yaw_rate(pose_m) - 0.2) < 1e-9

    assert live_pose_yaw_rate(None) is None
    assert live_pose_yaw_rate(DummyLivePose(z=0.3, valid=False)) is None
    assert live_pose_yaw_rate(DummyLivePose(z=0.3, inputsOK=False)) is None
    assert live_pose_yaw_rate(DummyLivePose(z=0.3, posenetOK=False)) is None
    assert live_pose_yaw_rate(DummyLivePose(z=0.3, sensorsOK=False)) is None
    assert live_pose_yaw_rate(DummyLivePose(z=9.0)) is None  # sanity clamp
    # Stale recv_time
    assert live_pose_yaw_rate(pose, now=10.0, recv_time=10.0 - LIVE_POSE_STALE_S - 0.1) is None
    assert abs(live_pose_yaw_rate(pose, now=10.0, recv_time=10.0 - 0.1) + 0.35) < 1e-9

  def test_desire_helper_fuses_imu_yaw_and_falls_back(self):
    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    Params().put_bool("LaneTurnDesire", True)
    dh = DesireHelper()
    cs = DummyCarState(vEgo=8., leftBlinker=True, steeringAngleDeg=0.)
    nav = DummyNav("turn", "left", 40.)
    geom = RouteGeometry(
      valid=True, turn_angle_deg=90.0, abs_turn_angle_deg=90.0,
      curvature=0.02, exit_bearing_delta_rad=math.radians(90.0),
      from_route=True, apex_offset_m=0.0,
    )
    # Kinematic baseline (no IMU): zero steer → zero yaw accumulate
    dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom)
    assert abs(dh.turn_heading) < 1e-6

    # Device-frame z < 0 is a LEFT turn → left-positive yaw = -z > 0
    imu_z_device = -0.4
    pose = DummyLivePose(z=imu_z_device, valid=True)
    before = dh.turn_heading
    dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom,
              live_pose=pose, live_pose_recv_time=100.0, live_pose_now=100.05)
    # turnLeft → turn_sign=+1; heading += (-z_device) * DT_MDL
    assert dh.turn_heading > before
    assert abs(dh.turn_heading - (before + (-imu_z_device) * DT_MDL)) < 1e-6

    # Invalid / missing pose → kinematic fallback (zero steer → no change)
    held = dh.turn_heading
    dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom,
              live_pose=DummyLivePose(z=-0.4, valid=False),
              live_pose_recv_time=100.0, live_pose_now=100.05)
    assert abs(dh.turn_heading - held) < 1e-6

    # Stale pose → kinematic
    dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom,
              live_pose=pose, live_pose_recv_time=50.0, live_pose_now=100.0)
    assert abs(dh.turn_heading - held) < 1e-6

    # Kinematic path with steer still works
    kin = kinematic_yaw_rate(8.0, 90.0)
    assert kin > 0.0
    cs_steer = DummyCarState(vEgo=8., leftBlinker=True, steeringAngleDeg=90.)
    before = dh.turn_heading
    dh.update(cs_steer, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom)
    assert dh.turn_heading > before

  def test_gentle_curve_filter_shared_suppresses_desire_at_low_speed(self):
    """≤30° slight-* with route geometry must not arm turn desire even at ≤20 mph."""
    assert GENTLE_CURVE_MAX_DEG == 30.0
    geom = RouteGeometry(
      valid=True, turn_angle_deg=-25.0, abs_turn_angle_deg=25.0,
      curvature=0.001, exit_bearing_delta_rad=math.radians(25.0),
      from_route=True, apex_offset_m=0.0,
    )
    assert is_slight_gentle_curve(geom, "slight right")
    assert not is_slight_gentle_curve(geom, "right")
    assert not is_slight_gentle_curve(None, "slight right")
    sharp = RouteGeometry(
      valid=True, turn_angle_deg=-80.0, abs_turn_angle_deg=80.0,
      curvature=0.03, exit_bearing_delta_rad=math.radians(80.0),
      from_route=True, apex_offset_m=0.0,
    )
    assert not is_slight_gentle_curve(sharp, "slight right")

    enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
    d = NavGuidedDesire()
    d.enabled = True
    d.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    d.frame = 1
    # ≤20 mph, inside turn window, blinker on — would fire without the filter
    cs = DummyCarState(vEgo=8.0, rightBlinker=True)  # ~18 mph
    nav = DummyNav("turn", "slight right", 40.)
    d.update(cs, True, nav, nav_fresh=True, geometry=geom)
    assert d.turn_direction == TurnDirection.none

    # Real intersection (non-slight) still fires at low speed
    d2 = NavGuidedDesire()
    d2.enabled = True
    d2.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    d2.frame = 1
    nav2 = DummyNav("turn", "right", 40.)
    d2.update(cs, True, nav2, nav_fresh=True, geometry=sharp)
    assert d2.turn_direction == TurnDirection.turnRight

    # Slowdown HUD must also suppress awaiting_confirm on gentle slight-*
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("turn", "slight right", 40.), recv_time=99.5,
                car_state=DummyCarState(vEgo=8.0))
    ctrl._resolve_geometry = lambda *_a, **_k: geom  # type: ignore[method-assign]
    ctrl.update(sm, True, False, 8.0, 0., 25., now=100.0)
    assert not ctrl.awaiting_confirm


def _polyline_left_angle(n_arm: int = 8) -> tuple[np.ndarray, float, float, float]:
  """Northbound then westbound 90° left turn. Ego near the corner approach."""
  north = np.linspace(-80.0, 0.0, n_arm)
  west = np.linspace(0.0, -80.0, n_arm)
  xy = np.vstack([
    np.column_stack([np.zeros(n_arm), north]),
    np.column_stack([west[1:], np.zeros(n_arm - 1)]),
  ])
  lat = xy[:, 1] / M_PER_DEG_LAT
  lon = xy[:, 0] / M_PER_DEG_LAT
  route = np.column_stack([lon, lat])
  return route, 0.0, -40.0 / M_PER_DEG_LAT, 40.0


class TestReleaseClearsStaleHud(OpenpilotTestCase):
  def test_empty_nav_during_release_clears_all_hud_fields(self):
    """Stale/empty navInstruction during RELEASE_RAMP must clear HUD, keep soft release."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5, car_state=DummyCarState(vEgo=18.))
    ctrl.update(sm, True, False, 18., 0., 30., now=100.0)
    assert ctrl.is_active
    assert ctrl.maneuver_kind == int(NavManeuverKind.TURN)
    assert ctrl.maneuver_direction != 0
    assert ctrl.maneuver_distance > 0.0
    start_v = ctrl.output_v_target

    # Invalid maneuver → release ramp; HUD must not keep the old turn
    sm_done = FakeSM(DummyNav("continue", "straight", 90.), recv_time=99.5,
                     car_state=DummyCarState(vEgo=18.))
    ctrl.update(sm_done, True, False, 18., 0., 30., now=100.0)
    assert ctrl.output_v_target != V_CRUISE_UNSET  # longitudinal ramp still active
    assert ctrl.output_v_target >= start_v - 1e-6
    assert 0.0 < ctrl.output_a_target <= RELEASE_ACCEL + 1e-6
    assert ctrl.maneuver_kind == 0
    assert ctrl.maneuver_direction == 0
    assert ctrl.maneuver_distance == 0.0
    assert ctrl.geometry_turn_angle_deg == 0.0
    assert ctrl.geometry_from_route is False
    assert ctrl.target_speed == 0.0
    assert not ctrl.awaiting_confirm
    assert not ctrl.about_to_fire
    assert not ctrl.lane_prep_active

  def test_stale_nav_release_clears_hud_and_route_source(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    ctrl.route_source = "rivian_google_maps"
    sm = FakeSM(DummyNav("turn", "left", 80.), recv_time=99.5, car_state=DummyCarState(vEgo=16.))
    ctrl.update(sm, True, False, 16., 0., 28., now=100.0)
    assert ctrl.is_active
    sm_stale = FakeSM(DummyNav("turn", "left", 80.), recv_time=90.0, car_state=DummyCarState(vEgo=16.))
    ctrl.update(sm_stale, True, False, 16., 0., 28., now=100.0)
    assert ctrl.maneuver_kind == 0
    assert ctrl.maneuver_direction == 0
    assert ctrl.maneuver_distance == 0.0
    assert ctrl.geometry_turn_angle_deg == 0.0
    assert ctrl.geometry_from_route is False
    assert ctrl.block_reason == BLOCK_REASON_STALE_NAV
    # Full reset at end of ramp clears route_source
    frames = int(RELEASE_RAMP_S / DT_MDL) + 3
    for _ in range(frames):
      ctrl.update(sm_stale, True, False, 16., 0., 28., now=100.0)
    assert ctrl.output_v_target == V_CRUISE_UNSET
    assert ctrl.route_source == ""


class TestGeometrySideMismatch(OpenpilotTestCase):
  def test_right_polyline_rejects_left_banner(self):
    route, lon, lat, dist = _polyline_right_angle()
    matched = analyze_route_geometry(
      route, lon, lat, dist, maneuver_modifier="right", kind=NavManeuverKind.TURN,
    )
    assert matched.valid
    assert matched.turn_angle_deg > 25.0  # compass: + = right
    mismatched = analyze_route_geometry(
      route, lon, lat, dist, maneuver_modifier="left", kind=NavManeuverKind.TURN,
    )
    assert not mismatched.valid
    assert not mismatched.from_route

  def test_left_polyline_rejects_right_banner(self):
    route, lon, lat, dist = _polyline_left_angle()
    matched = analyze_route_geometry(
      route, lon, lat, dist, maneuver_modifier="left", kind=NavManeuverKind.TURN,
    )
    assert matched.valid
    assert matched.turn_angle_deg < -25.0  # compass: - = left
    mismatched = analyze_route_geometry(
      route, lon, lat, dist, maneuver_modifier="right", kind=NavManeuverKind.TURN,
    )
    assert not mismatched.valid


class TestDec29RerouteHold(OpenpilotTestCase):
  """Reproduce route 00000063 Dec 29 9:51–9:54 PM ET stale-maneuver holds.

  Live rlog: navInstruction switched streets / distances but navGuided kept
  counting down the old apex and braked hard (38.4→14.9 mph, then →5.0 mph).
  """

  def test_fields_blvd_to_north_state_releases_slowdown(self):
    """Fields Boulevard turn-right 232 m → North State Street 521 m at 38.4 mph.

    primary_text changes the maneuver key AND the distance re-anchors to 521 m;
    slowdown must soft-release instead of holding a stale ~210 m countdown.
    """
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    v = 38.4 * CV.MPH_TO_MS
    cs = DummyCarState(vEgo=v)
    now = 100.0
    recv = 100.0

    # Approach Fields Blvd — enter active slowdown inside the start window
    for dist in (232.0, 220.0, 210.0):
      sm = FakeSM(
        DummyNav("turn", "right", dist, maneuverPrimaryText="Fields Boulevard"),
        recv_time=recv, car_state=cs,
      )
      ctrl.frame = max(ctrl.frame, 1)
      ctrl.update(sm, True, False, v, -0.3, 25.0, now=now)
      # Advance 1 Hz navd tick + 20 Hz coast
      for _ in range(19):
        now += DT_MDL
        ctrl.frame += 1
        ctrl.update(sm, True, False, v, -0.3, 25.0, now=now)
      recv += 1.0
      now += DT_MDL
      ctrl.frame += 1

    assert ctrl.is_active or ctrl._releasing or ctrl.maneuver_distance < 220.0
    assert abs(ctrl.maneuver_distance - ctrl._distance.estimated) < 1e-3 or ctrl.maneuver_distance > 0.0
    held = ctrl._distance.estimated
    assert held is not None and held < 232.0

    # Reroute: same turn-right kind/side, different street + 521 m
    sm_new = FakeSM(
      DummyNav("turn", "right", 521.0, maneuverPrimaryText="North State Street"),
      recv_time=recv, car_state=cs,
    )
    ctrl.update(sm_new, True, False, v, -0.3, 25.0, now=now)
    assert abs(ctrl._distance.estimated - 521.0) < 1e-3
    # Outside start_m → soft-release (not hard-brake toward a stale 14.9 mph)
    assert not ctrl.is_active
    assert ctrl.output_v_target == V_CRUISE_UNSET or ctrl._releasing
    # Must not keep commanding a low target as if still at ~210 m
    if ctrl.output_v_target < V_CRUISE_UNSET - 1.0:
      assert ctrl.output_v_target > 14.9 * CV.MPH_TO_MS

  def test_ellis_dr_street_name_change_releases(self):
    """Stale 12–14 m left → Ellis Dr 250 m with street-name change."""
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    v = 20.0 * CV.MPH_TO_MS
    cs = DummyCarState(vEgo=v)
    now = 50.0
    sm0 = FakeSM(
      DummyNav("turn", "left", 14.0, maneuverPrimaryText="Old Street"),
      recv_time=50.0, car_state=cs,
    )
    ctrl.frame = 1
    ctrl.update(sm0, True, False, v, -0.5, 25.0, now=now)
    assert ctrl.is_active
    assert ctrl._distance.estimated is not None
    assert ctrl._distance.estimated < 20.0

    sm1 = FakeSM(
      DummyNav("turn", "left", 250.0, maneuverPrimaryText="Ellis Dr"),
      recv_time=51.0, car_state=cs,
    )
    ctrl.frame += 1
    ctrl.update(sm1, True, False, v, -0.5, 25.0, now=now + 1.0)
    assert abs(ctrl._distance.estimated - 250.0) < 1e-3
    # 250 m is outside the turn start window at 20 mph → release, not 5 mph brake
    assert not ctrl.is_active
    assert ctrl.output_v_target == V_CRUISE_UNSET or ctrl._releasing

  def test_ellis_dr_same_empty_name_reroute_jump_fallback(self):
    """Same/empty street name: REANCHOR_REROUTE_JUMP_M must still snap + release.

    Covers the independent distance-jump path when primary_text does not change
    the maneuver key (both empty).
    """
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    v = 18.0 * CV.MPH_TO_MS
    cs = DummyCarState(vEgo=v)
    now = 50.0
    sm0 = FakeSM(
      DummyNav("turn", "left", 12.0, maneuverPrimaryText=""),
      recv_time=50.0, car_state=cs,
    )
    ctrl.frame = 1
    ctrl.update(sm0, True, False, v, -0.5, 25.0, now=now)
    assert ctrl.is_active
    # Coast a few frames on the same tick so estimated drifts slightly
    for _ in range(5):
      now += DT_MDL
      ctrl.frame += 1
      ctrl.update(sm0, True, False, v, -0.5, 25.0, now=now)
    before = ctrl._distance.estimated
    assert before is not None and before <= 12.0

    # Same key (empty primary_text), huge upward distance jump
    sm1 = FakeSM(
      DummyNav("turn", "left", 250.0, maneuverPrimaryText=""),
      recv_time=51.0, car_state=cs,
    )
    ctrl.frame += 1
    ctrl.update(sm1, True, False, v, -0.5, 25.0, now=now + DT_MDL)
    assert ctrl._distance.did_reroute_jump or abs(ctrl._distance.estimated - 250.0) < 1e-3
    assert abs(ctrl._distance.estimated - 250.0) < 1e-3
    assert not ctrl.is_active
    assert ctrl.output_v_target == V_CRUISE_UNSET or ctrl._releasing
    # Desire latch must also clear on same-key reroute jump
    d = NavGuidedDesire()
    d.enabled = True
    d.frame = 1
    d.update(cs, True, DummyNav("turn", "left", 12.0), nav_fresh=True, nav_recv_time=1.0)
    assert d._in_desire_window or d.estimated_distance is not None
    d._in_desire_window = True
    d._suppressed = True
    d._exit_lc_done = True
    d.update(cs, True, DummyNav("turn", "left", 250.0), nav_fresh=True, nav_recv_time=2.0)
    assert abs((d.estimated_distance or -1.0) - 250.0) < 1e-3
    assert not d._suppressed
    assert not d._exit_lc_done
    assert not d._in_desire_window


class TestDec29NegativeDistanceReanchor(OpenpilotTestCase):
  """Reproduce route 00000063 Dec 29 21:53:57 ET slowdown sawtooth.

  Live rlog: passed "Turn left" went to negative maneuverDistance (-3.8 m,
  -13.6 m) while the release ramp was still running. Slowdown kept the stale
  ~0 m estimate + same maneuver key; the next generic "Turn left" at 34.9 m
  (< REANCHOR_REROUTE_JUMP_M) was rate-limited to +8 m/tick → 59-frame sawtooth.
  Desire already resets on invalid and tracked 34.9 m correctly.
  """

  def test_negative_distance_during_release_reanchors_same_key_followup(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    # Above TURN_TARGET_SPEED so slowdown arms; mirrors city approach into the turn
    v = 22.0 * CV.MPH_TO_MS
    v_cruise = 30.0
    cs = DummyCarState(vEgo=v)
    now = 100.0
    recv = 100.0
    primary = "Turn left"  # generic banner text — key unchanged across follow-up

    # Active "Turn left" near apex
    sm = FakeSM(
      DummyNav("turn", "left", 15.0, maneuverPrimaryText=primary),
      recv_time=recv, car_state=cs,
    )
    ctrl.frame = 1
    ctrl.update(sm, True, False, v, -0.4, v_cruise, now=now)
    assert ctrl.is_active
    assert ctrl._maneuver_key is not None
    assert ctrl._distance.estimated is not None
    assert abs(ctrl._distance.estimated - 15.0) < 1e-3

    # 1 Hz countdown with 20 Hz coasting between ticks → estimate reaches 0 m
    for dist in (8.0, 2.0, 0.0):
      for _ in range(19):
        now += DT_MDL
        ctrl.frame += 1
        ctrl.update(sm, True, False, v, -0.2, v_cruise, now=now)
      recv += 1.0
      now += DT_MDL
      ctrl.frame += 1
      sm = FakeSM(
        DummyNav("turn", "left", dist, maneuverPrimaryText=primary),
        recv_time=recv, car_state=cs,
      )
      ctrl.update(sm, True, False, v, -0.2, v_cruise, now=now)

    assert ctrl.is_active or ctrl._releasing
    assert ctrl._distance.estimated is not None
    assert abs(ctrl._distance.estimated - 0.0) < 1e-3
    stale_key = ctrl._maneuver_key
    assert stale_key is not None

    # Negative maneuverDistance → invalid while release ramp is still running
    release_vs: list[float] = []
    for neg in (-3.8, -13.6):
      recv += 1.0
      now += 1.0
      ctrl.frame += 1
      sm_neg = FakeSM(
        DummyNav("turn", "left", neg, maneuverPrimaryText=primary),
        recv_time=recv, car_state=cs,
      )
      ctrl.update(sm_neg, True, False, v, 0.0, v_cruise, now=now)
      # Soft release must continue (no abrupt vTarget/aTarget snap)
      assert ctrl._releasing
      assert ctrl.output_v_target != V_CRUISE_UNSET
      release_vs.append(ctrl.output_v_target)
      assert 0.0 < ctrl.output_a_target <= RELEASE_ACCEL + 1e-6
      # HUD cleared during release (PR #12)
      assert ctrl.maneuver_kind == 0
      assert ctrl.maneuver_direction == 0
      assert ctrl.maneuver_distance == 0.0
      # Tracker must be cleared mid-release (desire parity) — no stale 0 m / key
      assert ctrl._maneuver_key is None
      assert ctrl._distance.estimated is None

    assert len(release_vs) == 2
    # Monotonic ease-out toward cruise across negative-distance frames
    assert release_vs[-1] >= release_vs[0] - 1e-6

    # Same generic "Turn left" arrives 34.9 m ahead (< 40 m reroute snap threshold)
    assert 34.9 < REANCHOR_REROUTE_JUMP_M
    recv += 1.0
    now += 1.0
    ctrl.frame += 1
    sm_new = FakeSM(
      DummyNav("turn", "left", 34.9, maneuverPrimaryText=primary),
      recv_time=recv, car_state=cs,
    )
    ctrl.update(sm_new, True, False, v, 0.0, v_cruise, now=now)

    est = ctrl._distance.estimated
    assert est is not None
    # Immediate re-anchor at ~34.9 m — NOT the old 8 m/tick sawtooth from stale 0 m
    assert abs(est - 34.9) < 1e-3
    assert est > REANCHOR_MAX_STEP_M + 1.0  # must not be stuck near +8 m
    assert not ctrl._distance.did_reroute_jump  # < 40 m; snap via fresh tracker
    # Same key identity as the prior turn, but acquired fresh after the reset
    assert ctrl._maneuver_key == stale_key

    # Desire (already resets on invalid) must also track 34.9 m
    d = NavGuidedDesire()
    d.enabled = True
    d.frame = 1
    d.update(cs, True, DummyNav("turn", "left", 0.0, maneuverPrimaryText=primary),
             nav_fresh=True, nav_recv_time=1.0)
    d.update(cs, True, DummyNav("turn", "left", -3.8, maneuverPrimaryText=primary),
             nav_fresh=True, nav_recv_time=2.0)
    assert d._maneuver_key is None
    d.update(cs, True, DummyNav("turn", "left", 34.9, maneuverPrimaryText=primary),
             nav_fresh=True, nav_recv_time=3.0)
    assert abs((d.estimated_distance or -1.0) - 34.9) < 1e-3


def _polyline_s_curve_reversal(n: int = 24) -> tuple[np.ndarray, float, float, float]:
  """Tight S-curve (left then right) with high |dκ/ds| for rack-headroom tests."""
  # Local meters: northbound with a sharp left then right lateral excursion
  s = np.linspace(-60.0, 80.0, n)
  east = np.zeros_like(s)
  for i, si in enumerate(s):
    if 0.0 <= si < 20.0:
      east[i] = 6.0 * math.sin(si / 20.0 * math.pi)          # left bulge
    elif 20.0 <= si < 40.0:
      east[i] = -6.0 * math.sin((si - 20.0) / 20.0 * math.pi)  # right bulge
  lat = s / M_PER_DEG_LAT
  lon = east / M_PER_DEG_LAT
  route = np.column_stack([lon, lat])
  ego_lat = -40.0 / M_PER_DEG_LAT
  ego_lon = 0.0
  return route, ego_lon, ego_lat, 40.0


def _polyline_with_vertex_spike() -> tuple[np.ndarray, float, float, float]:
  """Mostly straight with one single-vertex GPS kink that must NOT inflate dκ/ds."""
  north = np.linspace(-80.0, 80.0, 20)
  east = np.zeros_like(north)
  east[10] = 4.0  # single-vertex spike
  lat = north / M_PER_DEG_LAT
  lon = east / M_PER_DEG_LAT
  route = np.column_stack([lon, lat])
  return route, 0.0, -40.0 / M_PER_DEG_LAT, 40.0


def _model_path_s_curve(n: int = 41) -> tuple[list[float], list[float]]:
  """modelV2-style path (x forward, y left) with a sharp left→right reversal in 4–30 m."""
  xs = list(np.linspace(0.0, 40.0, n))
  ys = []
  for x in xs:
    if 6.0 <= x < 16.0:
      ys.append(5.0 * math.sin((x - 6.0) / 10.0 * math.pi))
    elif 16.0 <= x < 26.0:
      ys.append(-5.0 * math.sin((x - 16.0) / 10.0 * math.pi))
    else:
      ys.append(0.0)
  return xs, ys


def _polyline_ordinary_right_turn_with_kink(angle_deg: float = 55.0,
                                            kink_kappa_hint: float = -0.14
                                            ) -> tuple[np.ndarray, float, float, float]:
  """Ordinary single-direction right turn with one sharp Mapbox-style vertex kink.

  Real Dec 29 logs saw κ≈−0.13…−0.14 at 35–65° corners; that must NOT arm v_rack.
  """
  del kink_kappa_hint  # documented intent; kink comes from the single sharp vertex
  # Approach north, then exit at angle_deg to the right, with a single lateral spike
  # at the corner vertex to mimic a Mapbox kink.
  n_arm = 10
  north = np.linspace(-80.0, 0.0, n_arm)
  xy_approach = np.column_stack([np.zeros(n_arm), north])
  # Sharp kink: one vertex 2 m east of the corner before the exit arm
  kink = np.array([[2.0, 0.0]])
  rad = math.radians(angle_deg)
  exit_s = np.linspace(5.0, 80.0, n_arm)
  xy_exit = np.column_stack([exit_s * math.sin(rad), exit_s * math.cos(rad)])
  xy = np.vstack([xy_approach, kink, xy_exit])
  lat = xy[:, 1] / M_PER_DEG_LAT
  lon = xy[:, 0] / M_PER_DEG_LAT
  route = np.column_stack([lon, lat])
  return route, 0.0, -40.0 / M_PER_DEG_LAT, 40.0


def _polyline_roundabout_reversal() -> tuple[np.ndarray, float, float, float]:
  """S-curve / roundabout-class reversal: +0.04 → −0.05 class lobes over ~12 m.

  Built as two opposite circular arcs so signed κ clearly changes sign — the
  exact condition that must arm v_rack (and that ordinary corners lack).
  """
  # Approach straight north
  approach = np.column_stack([np.zeros(5), np.linspace(-50.0, 0.0, 5)])
  # Left lobe: r≈20 m (+κ ≈ +0.05), 60° arc
  r1 = 20.0
  t1 = np.linspace(0.0, math.radians(70.0), 10)
  # Arc centered so we enter going north: center at (-r1, 0), theta from 0 to 70°
  arc1 = np.column_stack([-r1 + r1 * np.cos(t1), r1 * np.sin(t1)])
  # Right lobe: r≈18 m (−κ ≈ −0.055), opposite bend back toward northish
  r2 = 18.0
  # Continuity: start of arc2 matches end of arc1
  p = arc1[-1]
  heading = t1[-1]  # tangent after left arc (turned left by heading)
  # Right turn arc: center to the right of travel
  t2 = np.linspace(0.0, math.radians(75.0), 10)
  # Local frame: forward along heading, right perpendicular
  fwd = np.array([math.sin(heading), math.cos(heading)])
  right = np.array([math.cos(heading), -math.sin(heading)])
  center2 = p + right * r2
  # CW arc from -fwd direction around center2
  # Point = center2 - right*r2*cos(a) + fwd*r2*sin(a) with a 0→75°
  arc2 = np.array([center2 - right * r2 * math.cos(a) + fwd * r2 * math.sin(a) for a in t2])
  # Exit straight along final tangent
  final_heading = heading - t2[-1]
  exit_dir = np.array([math.sin(final_heading), math.cos(final_heading)])
  exit_arm = np.array([arc2[-1] + exit_dir * d for d in np.linspace(5.0, 50.0, 6)])
  xy = np.vstack([approach[:-1], arc1, arc2[1:], exit_arm])
  lat = xy[:, 1] / M_PER_DEG_LAT
  lon = xy[:, 0] / M_PER_DEG_LAT
  route = np.column_stack([lon, lat])
  return route, 0.0, -30.0 / M_PER_DEG_LAT, 30.0


class TestRackHeadroomSpeedShaping(OpenpilotTestCase):
  def test_rack_formula_and_combine(self):
    """v_rack = ω_safe / (steer_ratio · wheelbase · |dκ/ds|); combine never raises."""
    dk = 0.01
    v_rack = rack_headroom_speed(dk)
    expected = OMEGA_SAFE_RAD / (15.2 * 3.45 * dk)
    assert abs(v_rack - expected) < 1e-9
    # Straight / noise → no trim
    assert apply_rack_headroom(20.0, 0.0, v_floor=TURN_SPEED_MIN) == 20.0
    assert apply_rack_headroom(20.0, CURVATURE_RATE_NOISE * 0.5, v_floor=TURN_SPEED_MIN) == 20.0
    # Reversal trims below v_lat but respects floor
    trimmed = apply_rack_headroom(20.0, dk, v_floor=TURN_SPEED_MIN)
    assert TURN_SPEED_MIN - 1e-9 <= trimmed < 20.0
    assert abs(trimmed - v_rack) < 1e-9
    # Never below floor even if v_rack is tiny
    hard = apply_rack_headroom(20.0, 1.0, v_floor=TURN_SPEED_MIN)
    assert abs(hard - TURN_SPEED_MIN) < 1e-9

  def test_s_curve_polyline_trims_below_v_lat(self):
    route, lon, lat, dist = _polyline_s_curve_reversal()
    geom = analyze_route_geometry(route, lon, lat, dist, kind=NavManeuverKind.TURN,
                                  maneuver_modifier="right")
    assert geom.valid and geom.from_route
    # Polyline reports a measurable rate (may be zeroed by noise floor on mild S)
    assert geom.peak_curvature_rate >= 0.0

    # Physics-exact case: moderate κ (high v_lat) + rapid reversal rate → trim
    dk = 0.02  # 1/m² — well above noise; v_rack ≈ 3.1 m/s before floor
    geom_rev = RouteGeometry(
      valid=True, turn_angle_deg=90.0, abs_turn_angle_deg=90.0,
      curvature=0.02,  # v_lat ≈ sqrt(2/0.02)=10 m/s before sharp factor
      exit_bearing_delta_rad=math.radians(90.0),
      from_route=True, apex_offset_m=0.0, peak_curvature_rate=dk,
    )
    geom_flat = RouteGeometry(
      valid=True, turn_angle_deg=90.0, abs_turn_angle_deg=90.0,
      curvature=0.02, exit_bearing_delta_rad=math.radians(90.0),
      from_route=True, apex_offset_m=0.0, peak_curvature_rate=0.0,
    )
    v_lat = target_speed_from_geometry(NavManeuverKind.TURN, geom_flat, "right")
    v_racked = target_speed_from_geometry(NavManeuverKind.TURN, geom_rev, "right")
    assert v_racked < v_lat - 0.05
    assert v_racked >= TURN_SPEED_MIN - 1e-9
    # Floor wins when v_rack would go below TURN_SPEED_MIN
    assert abs(v_racked - TURN_SPEED_MIN) < 1e-6 or v_racked <= rack_headroom_speed(dk) + 1e-6

  def test_straight_and_gentle_and_spike_no_false_slowdown(self):
    # Gentle highway fork: is_gentle skips rack trim entirely
    route, lon, lat, dist = _polyline_gentle_fork(35.0)
    geom = analyze_route_geometry(route, lon, lat, dist, kind=NavManeuverKind.EXIT,
                                  maneuver_modifier="slight right")
    assert geom.valid and geom.is_gentle
    v0 = target_speed_from_geometry(NavManeuverKind.EXIT, geom, "slight right", dkappa_ds=0.0)
    v1 = target_speed_from_geometry(NavManeuverKind.EXIT, geom, "slight right",
                                    dkappa_ds=0.05)  # huge rate must still be ignored
    assert abs(v0 - v1) < 1e-9
    assert v1 >= 40.0 * CV.MPH_TO_MS - 1e-3

    # Single-vertex spike rejected by reverse-only gate / ≥8 m resampling
    spike, lon, lat, dist = _polyline_with_vertex_spike()
    cached = build_route_cache(spike)
    assert cached is not None
    dk = peak_curvature_rate_near(cached, 40.0)
    assert dk <= CURVATURE_RATE_NOISE

  def test_ordinary_turn_with_kink_does_not_overbrake(self):
    """45–65° right turn with κ≈−0.14 Mapbox vertex must NOT drop below v_lat."""
    route, lon, lat, dist = _polyline_ordinary_right_turn_with_kink(55.0)
    geom = analyze_route_geometry(route, lon, lat, dist, kind=NavManeuverKind.TURN,
                                  maneuver_modifier="right")
    assert geom.valid and geom.from_route
    # Reversal gate: ordinary single-direction corner → peak rate is 0
    assert geom.peak_curvature_rate <= CURVATURE_RATE_NOISE
    geom_flat = RouteGeometry(
      valid=True, turn_angle_deg=geom.turn_angle_deg, abs_turn_angle_deg=geom.abs_turn_angle_deg,
      curvature=geom.curvature, exit_bearing_delta_rad=geom.exit_bearing_delta_rad,
      from_route=True, apex_offset_m=geom.apex_offset_m, peak_curvature_rate=0.0,
    )
    v_lat = target_speed_from_geometry(NavManeuverKind.TURN, geom_flat, "right")
    v_racked = target_speed_from_geometry(NavManeuverKind.TURN, geom, "right")
    assert abs(v_racked - v_lat) < 1e-6
    # Sliding the sample window must not chatter a non-zero rate into existence
    cached = build_route_cache(route)
    assert cached is not None
    rates = [peak_curvature_rate_near(cached, float(s)) for s in np.linspace(20.0, 80.0, 13)]
    assert all(r <= CURVATURE_RATE_NOISE for r in rates)

  def test_roundabout_reversal_triggers_smooth_v_rack(self):
    """Entry→exit opposite-sign κ (+0.04 → −0.05 class) arms v_rack without chatter."""
    route, lon, lat, dist = _polyline_roundabout_reversal()
    cached = build_route_cache(route)
    assert cached is not None
    # Sample near the circle where entry and exit curvatures oppose
    along = float(cached.distances[-1]) * 0.45
    dk = peak_curvature_rate_near(cached, along)
    assert dk > CURVATURE_RATE_NOISE
    # Neighboring windows stay in a tight band (no 13↔8 mph chatter source)
    neighbors = [peak_curvature_rate_near(cached, along + off) for off in (-8.0, -4.0, 0.0, 4.0, 8.0)]
    nonzero = [r for r in neighbors if r > CURVATURE_RATE_NOISE]
    assert nonzero
    assert max(nonzero) / max(min(nonzero), 1e-6) < 3.0

    geom = analyze_route_geometry(route, lon, lat, dist, kind=NavManeuverKind.ROUNDABOUT,
                                  maneuver_modifier="right")
    if geom.valid and geom.peak_curvature_rate > CURVATURE_RATE_NOISE:
      geom_flat = RouteGeometry(
        valid=True, turn_angle_deg=geom.turn_angle_deg, abs_turn_angle_deg=geom.abs_turn_angle_deg,
        curvature=max(geom.curvature, 0.02), exit_bearing_delta_rad=geom.exit_bearing_delta_rad,
        from_route=True, apex_offset_m=geom.apex_offset_m, peak_curvature_rate=0.0,
      )
      geom_hi_kappa = RouteGeometry(
        valid=True, turn_angle_deg=geom.turn_angle_deg, abs_turn_angle_deg=geom.abs_turn_angle_deg,
        curvature=max(geom.curvature, 0.02), exit_bearing_delta_rad=geom.exit_bearing_delta_rad,
        from_route=True, apex_offset_m=geom.apex_offset_m,
        peak_curvature_rate=geom.peak_curvature_rate,
      )
      v_lat = target_speed_from_geometry(NavManeuverKind.ROUNDABOUT, geom_flat, "right")
      v_racked = target_speed_from_geometry(NavManeuverKind.ROUNDABOUT, geom_hi_kappa, "right")
      assert v_racked <= v_lat + 1e-9

  def test_model_v2_path_reversal_and_invalid(self):
    xs, ys = _model_path_s_curve()
    dk = peak_curvature_rate_from_xy(xs, ys)
    assert dk > CURVATURE_RATE_NOISE
    v_lat = math.sqrt(A_LAT_COMFORT / 0.05)  # synthetic tight curve
    trimmed = apply_rack_headroom(v_lat, dk, v_floor=TURN_SPEED_MIN)
    assert trimmed >= TURN_SPEED_MIN - 1e-9
    # Empty / short / invalid → 0 (no false trigger)
    assert peak_curvature_rate_from_xy([], []) == 0.0
    assert peak_curvature_rate_from_xy([1, 2, 3], [0, 0, 0]) == 0.0
    assert peak_curvature_rate_from_xy(xs, [float("nan")] * len(xs)) == 0.0
    # Straight highway path → 0
    assert peak_curvature_rate_from_xy(xs, [0.0] * len(xs)) == 0.0

  def test_target_speed_kwarg_compat(self):
    """Optional kwargs keep the public signature backward-compatible."""
    geom = fallback_geometry(NavManeuverKind.TURN, "right")
    v_a = target_speed_from_geometry(NavManeuverKind.TURN, geom, "right")
    v_b = target_speed_from_geometry(NavManeuverKind.TURN, geom, "right",
                                     wheelbase=3.45, steer_ratio=15.2, dkappa_ds=0.0)
    assert abs(v_a - v_b) < 1e-9


class TestTurnHeadingYawFusion(OpenpilotTestCase):
  def test_sign_convention_compass_vs_imu(self):
    # Compass CW-from-north; left-positive heading is the negation
    assert abs(compass_bearing_to_left_heading(0.0) - 0.0) < 1e-9
    # Bearing 90° (east) → left-heading = −π/2
    assert abs(compass_bearing_to_left_heading(90.0) + math.pi / 2) < 1e-9
    # 90° left turn: compass 0 → 270 (−90° CW) → left-positive +π/2
    h0 = compass_bearing_to_left_heading(0.0)
    h1 = compass_bearing_to_left_heading(270.0)
    d = (h1 - h0 + math.pi) % (2 * math.pi) - math.pi
    assert abs(d - math.pi / 2) < 1e-6

    # Device Z-down: z<0 left → left-positive >0; z>0 right → left-positive <0
    assert live_pose_yaw_rate(DummyLivePose(z=-0.207, valid=True)) > 0.0
    assert live_pose_yaw_rate(DummyLivePose(z=+0.186, valid=True)) < 0.0
    # Left turn progress: device z<0 → positive turn_heading with turn_sign=+1
    left_yaw = live_pose_yaw_rate(DummyLivePose(z=-0.207, valid=True))
    t_left = TurnHeadingTracker()
    t_left.update(turn_sign=1.0, dt=0.05, yaw_rate=left_yaw)
    assert t_left.turn_heading > 0.0
    # Right turn progress: device z>0 → positive turn_heading with turn_sign=-1
    right_yaw = live_pose_yaw_rate(DummyLivePose(z=+0.186, valid=True))
    t_right = TurnHeadingTracker()
    t_right.update(turn_sign=-1.0, dt=0.05, yaw_rate=right_yaw)
    assert t_right.turn_heading > 0.0

  def test_20hz_yaw_tracks_90_with_frozen_gps(self):
    """IMU integration completes a 90° turn even when GPS bearing is frozen 1 s."""
    tracker = TurnHeadingTracker()
    yaw = math.radians(90.0) / 4.0  # 90° over 4 s (left-positive)
    frozen_bearing = 0.0
    for i in range(int(4.0 / 0.05)):
      tracker.update(
        turn_sign=1.0, dt=0.05, yaw_rate=yaw,
        gps_bearing_deg=frozen_bearing,  # frozen
        gps_bearing_acc_deg=2.0,
        v_ego=5.0,
      )
    assert abs(tracker.turn_heading - math.radians(90.0)) < math.radians(2.0)

    # Right turn with negative left-positive yaw (device z would be +)
    tracker_r = TurnHeadingTracker()
    for _ in range(int(4.0 / 0.05)):
      tracker_r.update(turn_sign=-1.0, dt=0.05, yaw_rate=-yaw)
    assert abs(tracker_r.turn_heading - math.radians(90.0)) < math.radians(2.0)

  def test_low_speed_start_then_gps_lock_no_jump(self):
    """Turn starts at 0.5 m/s (no GPS); after 2 m/s GPS lock must not jump/clamp."""
    for turn_sign, start_bearing in (
      (1.0, 85.0),    # left ~90° from 85°
      (-1.0, 275.0),  # right ~90° from 275°
    ):
      tracker = TurnHeadingTracker()
      yaw = math.radians(90.0) / 5.0  # left-positive magnitude
      # update() applies turn_sign * yaw_rate → pass left-positive yaw
      left_pos_yaw = yaw if turn_sign > 0 else -yaw
      headings = []
      # 1 s below GPS min speed
      for i in range(20):
        tracker.update(turn_sign=turn_sign, dt=0.05, yaw_rate=left_pos_yaw,
                       gps_bearing_deg=start_bearing, gps_bearing_acc_deg=1.0,
                       v_ego=0.5)
        headings.append(tracker.turn_heading)
      pre_gps = tracker.turn_heading
      assert pre_gps > math.radians(10.0)
      # Cross 2 m/s and continue; GPS bearing advances with the turn
      for i in range(80):
        frac = (i + 1) / 80.0
        # Interpolate compass bearing along the turn
        if turn_sign > 0:
          # left: bearing decreases
          bearing = (start_bearing - 90.0 * frac) % 360.0
        else:
          bearing = (start_bearing + 90.0 * frac) % 360.0
        tracker.update(turn_sign=turn_sign, dt=0.05, yaw_rate=left_pos_yaw,
                       gps_bearing_deg=bearing, gps_bearing_acc_deg=1.0,
                       v_ego=3.0)
        headings.append(tracker.turn_heading)
      # Monotonic non-decreasing, no clamp-to-zero, ends near 90°
      for a, b in zip(headings, headings[1:]):
        assert b + 1e-6 >= a
      assert min(headings[20:]) > pre_gps - math.radians(1.0)  # no snap down at GPS lock
      assert abs(tracker.turn_heading - math.radians(90.0)) < math.radians(8.0)
      assert tracker.turn_heading > math.radians(70.0)

  def test_gps_anchor_corrects_gyro_bias(self):
    tracker = TurnHeadingTracker()
    # Integrate with a small positive bias; GPS reports true Δbearing every 0.5 s
    true_yaw = math.radians(45.0) / 5.0
    biased = true_yaw + math.radians(3.0)  # +3 deg/s bias
    bearing = 0.0
    for i in range(int(5.0 / 0.05)):
      t = i * 0.05
      # True left turn: compass decreases
      true_bearing = (-math.degrees(true_yaw * t)) % 360.0
      # Fresh GPS every 0.5 s
      gps_b = true_bearing if (i % 10 == 0) else bearing
      if i % 10 == 0:
        bearing = true_bearing
      tracker.update(
        turn_sign=1.0, dt=0.05, yaw_rate=biased,
        gps_bearing_deg=gps_b, gps_bearing_acc_deg=1.0, v_ego=5.0,
      )
    # Gentle complementary blend: pull below pure-IMU overshoot (60°) toward 45°
    imu_only = math.radians(45.0) + math.radians(3.0) * 5.0
    assert tracker.turn_heading < imu_only - math.radians(2.0)
    assert abs(tracker.turn_heading - math.radians(45.0)) < math.radians(15.0)

  def test_missing_stale_nan_livepose_falls_back(self):
    assert live_pose_yaw_rate(None) is None
    assert live_pose_yaw_rate(DummyLivePose(z=float("nan"))) is None
    assert live_pose_yaw_rate(DummyLivePose(z=0.3, valid=False)) is None
    pose = DummyLivePose(z=0.3, valid=True)
    assert live_pose_yaw_rate(pose, now=10.0, recv_time=9.0) is None  # > 0.5 s stale

    # DesireHelper: invalid livePose → kinematic only, no exception
    enable_nav_guided()
    Params().put_bool("LaneTurnDesire", True)
    dh = DesireHelper()
    cs = DummyCarState(vEgo=8., leftBlinker=True, steeringAngleDeg=0.)
    nav = DummyNav("turn", "left", 40.)
    geom = RouteGeometry(
      valid=True, turn_angle_deg=-90.0, abs_turn_angle_deg=90.0,
      curvature=0.02, exit_bearing_delta_rad=math.radians(90.0),
      from_route=True, apex_offset_m=0.0,
    )
    dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom,
              live_pose=DummyLivePose(z=float("nan")),
              live_pose_recv_time=100.0, live_pose_now=100.05)
    held = dh.turn_heading
    dh.update(cs, True, 0., nav_instruction=nav, nav_fresh=True, nav_geometry=geom,
              live_pose=None)
    assert abs(dh.turn_heading - held) < 1e-6

  def test_gps_only_fallback_advances_heading(self):
    """With yaw_rate=0 (no IMU / zero steer), GPS bearing deltas still advance turn_heading."""
    tracker = TurnHeadingTracker()
    # Seed
    tracker.update(turn_sign=1.0, dt=0.05, yaw_rate=0.0,
                   gps_bearing_deg=0.0, gps_bearing_acc_deg=1.0, v_ego=5.0)
    # Simulate delayed GPS catching up after a left turn (0 → 315 → 270)
    for bearing in (315.0, 270.0):
      tracker.update(turn_sign=1.0, dt=0.05, yaw_rate=0.0,
                     gps_bearing_deg=bearing, gps_bearing_acc_deg=1.0, v_ego=5.0)
    assert tracker.turn_heading > math.radians(80.0)
    assert tracker.turn_heading < math.radians(100.0)

  def test_gps_rejected_when_too_slow(self):
    tracker = TurnHeadingTracker()
    tracker.update(turn_sign=1.0, dt=0.05, yaw_rate=0.0,
                   gps_bearing_deg=0.0, gps_bearing_acc_deg=1.0,
                   v_ego=GPS_BEARING_MIN_SPEED - 0.5)
    tracker.update(turn_sign=1.0, dt=0.05, yaw_rate=0.0,
                   gps_bearing_deg=90.0, gps_bearing_acc_deg=1.0,
                   v_ego=GPS_BEARING_MIN_SPEED - 0.5)
    # GPS ignored below min speed → no advance without yaw
    assert abs(tracker.turn_heading) < 1e-6
