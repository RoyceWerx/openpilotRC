"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from __future__ import annotations

from openpilot.cereal import log, custom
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
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.slowdown import (
  EXIT_SLOWDOWN_START_M,
  EXIT_TARGET_SPEED,
  TARGET_ACCEL_MIN,
  TURN_SLOWDOWN_START_M,
  TURN_TARGET_SPEED,
  compute_nav_slowdown_target,
  NavGuidedSlowdown,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.desire import NavGuidedDesire

TurnDirection = custom.ModelDataV2SP.TurnDirection
LaneChangeDirection = log.LaneChangeDirection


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

  def __init__(self, nav: DummyNav, recv_time: float, *, seen: bool = True, valid: bool = True):
    self.seen = {"navInstruction": seen}
    self.valid = {"navInstruction": valid}
    self.recv_time = {"navInstruction": recv_time}
    self._nav = nav

  def __getitem__(self, key):
    return self._nav


def enable_nav_guided(mode: NavGuidedTriggerMode = NavGuidedTriggerMode.BLINKER_CONFIRM):
  params = Params()
  params.put_bool("NavGuidedDriving", True)
  params.put("NavGuidedTriggerMode", int(mode))
  params.put_bool("LaneTurnDesire", True)
  params.put("LaneTurnValue", 20.0)
  params.put("AutoLaneChangeTimer", int(AutoLaneChangeMode.NUDGE))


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


class TestNavSlowdown(OpenpilotTestCase):
  def test_no_slowdown_far_away(self):
    v_t, a_t = compute_nav_slowdown_target(30., 0., TURN_SLOWDOWN_START_M + 50., TURN_TARGET_SPEED, TURN_SLOWDOWN_START_M)
    assert v_t == V_CRUISE_UNSET
    assert a_t == 0.0

  def test_no_slowdown_already_slow(self):
    v_t, a_t = compute_nav_slowdown_target(TURN_TARGET_SPEED - 1., 0., 80., TURN_TARGET_SPEED, TURN_SLOWDOWN_START_M)
    assert v_t == V_CRUISE_UNSET

  def test_comfortable_decel_bounds(self):
    v_ego = 25.0  # m/s ~56 mph
    v_t, a_t = compute_nav_slowdown_target(v_ego, 0., 100., TURN_TARGET_SPEED, TURN_SLOWDOWN_START_M)
    assert v_t < v_ego
    assert v_t != V_CRUISE_UNSET
    assert a_t >= TARGET_ACCEL_MIN - 1e-6
    assert a_t <= 0.0

  def test_exit_window_extends_beyond_turn(self):
    # 250 m is past the turn slowdown window but still inside the exit window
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

  def test_stale_nav_falls_back(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    sm = FakeSM(DummyNav("turn", "left", 80.), recv_time=90.0)
    ctrl.update(sm, True, False, 20., 0., 25., now=100.0)  # 10 s stale
    assert not ctrl.is_active
    assert ctrl.output_v_target == V_CRUISE_UNSET

  def test_active_turn_slowdown(self):
    enable_nav_guided()
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1  # skip param re-read edge
    sm = FakeSM(DummyNav("turn", "right", 90.), recv_time=99.5)
    ctrl.update(sm, True, False, 20., 0., 25., now=100.0)
    assert ctrl.is_active
    assert ctrl.output_v_target < 25.
    assert ctrl.output_a_target >= TARGET_ACCEL_MIN - 1e-6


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
    # Fresh default from params_keys.h (OpenpilotPrefix gives a clean params db)
    raw = params.get("NavGuidedTriggerMode", return_default=True)
    assert int(raw) == int(NavGuidedTriggerMode.BLINKER_CONFIRM)
    assert params.get_bool("NavGuidedDriving") is False

  def test_blinker_confirm_turn_waits_for_blinker(self):
    d = self._desire(NavGuidedTriggerMode.BLINKER_CONFIRM)
    nav = DummyNav("turn", "left", 50.)
    cs = DummyCarState(vEgo=8., leftBlinker=False)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none

    cs.leftBlinker = True
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.turnLeft

  def test_hands_free_turn_auto(self):
    d = self._desire(NavGuidedTriggerMode.HANDS_FREE)
    nav = DummyNav("turn", "right", 40.)
    cs = DummyCarState(vEgo=7.)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.turnRight
    assert d.hands_free_turn

  def test_turn_blindspot_blocks(self):
    d = self._desire(NavGuidedTriggerMode.HANDS_FREE)
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7., leftBlindspot=True)
    d.update(cs, True, nav, blindspot_left=True, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none

  def test_driver_override_opposite_blinker(self):
    d = self._desire(NavGuidedTriggerMode.HANDS_FREE)
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7., rightBlinker=True)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none
    assert d._suppressed

  def test_driver_override_brake(self):
    d = self._desire(NavGuidedTriggerMode.HANDS_FREE)
    nav = DummyNav("turn", "left", 40.)
    cs = DummyCarState(vEgo=7., brakePressed=True)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.turn_direction == TurnDirection.none

  def test_stale_nav_no_desire(self):
    d = self._desire(NavGuidedTriggerMode.HANDS_FREE)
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

  def test_exit_lane_change_hands_free(self):
    d = self._desire(NavGuidedTriggerMode.HANDS_FREE)
    nav = DummyNav("fork", "slight left", 150.)
    cs = DummyCarState(vEgo=28.)
    d.update(cs, True, nav, nav_fresh=True)
    assert d.lane_change_direction == LaneChangeDirection.left
    assert d.auto_lane_change

  def test_exit_bsm_blocks(self):
    d = self._desire(NavGuidedTriggerMode.HANDS_FREE)
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25., rightBlindspot=True)
    d.update(cs, True, nav, blindspot_right=True, nav_fresh=True)
    assert d.lane_change_direction == LaneChangeDirection.none

  def test_exit_road_edge_blocks(self):
    d = self._desire(NavGuidedTriggerMode.HANDS_FREE)
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25.)
    d.update(cs, True, nav, right_edge=True, nav_fresh=True)
    assert d.lane_change_direction == LaneChangeDirection.none

  def test_exit_too_slow_no_lc(self):
    d = self._desire(NavGuidedTriggerMode.HANDS_FREE)
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=5.)  # below LC min speed
    d.update(cs, True, nav, nav_fresh=True)
    assert d.lane_change_direction == LaneChangeDirection.none


class TestNavDesireHelperIntegration(OpenpilotTestCase):
  def _run(self, dh, frames, cs, nav=None, nav_fresh=False, left_edge=False, right_edge=False):
    out = []
    for _ in range(frames):
      dh.update(cs, True, 0.5, left_edge_detected=left_edge, right_edge_detected=right_edge,
                nav_instruction=nav, nav_fresh=nav_fresh)
      out.append(dh.desire)
    return out

  def test_hands_free_turn_through_desire_helper(self):
    enable_nav_guided(NavGuidedTriggerMode.HANDS_FREE)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.HANDS_FREE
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
    dh.lane_turn_controller.enabled = False  # isolate nav path from stock blinker lane-turn
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("turn", "right", 40.)
    assert self._run(dh, 5, DummyCarState(vEgo=7.), nav=nav, nav_fresh=True)[-1] == log.Desire.none
    assert self._run(dh, 5, DummyCarState(vEgo=7., rightBlinker=True), nav=nav, nav_fresh=True)[-1] == log.Desire.turnRight

  def test_post_turn_cooldown_blocks_nav_turn(self):
    enable_nav_guided(NavGuidedTriggerMode.HANDS_FREE)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.HANDS_FREE
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("turn", "right", 40.)
    # Complete a turn (latch started)
    self._run(dh, 10, DummyCarState(vEgo=7., steeringAngleDeg=-200.), nav=nav, nav_fresh=True)
    assert dh.turn_started
    # End maneuver
    self._run(dh, 5, DummyCarState(vEgo=7.), nav=None, nav_fresh=False)
    assert dh.turn_cooldown > 0.
    # New turn during cooldown should be suppressed
    out = self._run(dh, 10, DummyCarState(vEgo=7.), nav=nav, nav_fresh=True)
    assert all(d == log.Desire.none for d in out)

  def test_waiting_at_light_repulse(self):
    """Hands-free turn while stopped: DesireHelper re-pulses with a none gap."""
    enable_nav_guided(NavGuidedTriggerMode.HANDS_FREE)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.HANDS_FREE
    dh.nav_guided.frame = 1
    dh.turn_repulse = 10
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("turn", "left", 30.)
    cs = DummyCarState(vEgo=0.2, steeringAngleDeg=5.)
    out = self._run(dh, 25, cs, nav=nav, nav_fresh=True)
    assert log.Desire.turnLeft in out
    assert log.Desire.none in out  # re-pulse gap while waiting

  def test_hands_free_exit_lc(self):
    enable_nav_guided(NavGuidedTriggerMode.HANDS_FREE)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.HANDS_FREE
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    dh.alc.param_read_counter = 1
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25.)
    out = self._run(dh, 8, cs, nav=nav, nav_fresh=True)
    assert dh.lane_change_state == LaneChangeState.laneChangeStarting
    assert out[-1] == log.Desire.laneChangeRight

  def test_exit_lc_bsm_blocks_in_helper(self):
    enable_nav_guided(NavGuidedTriggerMode.HANDS_FREE)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.HANDS_FREE
    dh.nav_guided.frame = 1
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    nav = DummyNav("off ramp", "right", 120.)
    cs = DummyCarState(vEgo=25., rightBlindspot=True)
    self._run(dh, 8, cs, nav=nav, nav_fresh=True)
    assert dh.desire == log.Desire.none
    assert dh.lane_change_state != LaneChangeState.laneChangeStarting

  def test_exit_lc_road_edge_blocks(self):
    enable_nav_guided(NavGuidedTriggerMode.HANDS_FREE)
    dh = DesireHelper()
    dh.nav_guided.enabled = True
    dh.nav_guided.trigger_mode = NavGuidedTriggerMode.HANDS_FREE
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
