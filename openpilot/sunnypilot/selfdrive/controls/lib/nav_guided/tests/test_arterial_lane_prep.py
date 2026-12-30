"""Arterial multi-lane turn-pocket lanePrepActive (250–400 m, lanes required)."""
from __future__ import annotations

from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.desire import (
  ARTERIAL_LANE_PREP_MAX_M,
  ARTERIAL_LANE_PREP_MIN_M,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.helpers import (
  NavGuidedTriggerMode,
  NavManeuverKind,
  nav_guided_block_cue,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.slowdown import NavGuidedSlowdown
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.tests.test_nav_guided import (
  DummyCarState,
  DummyNav,
  FakeSM,
  enable_nav_guided,
)


def _right_turn_lanes():
  return [
    {"directions": ["straight"], "active": False, "activeDirection": ""},
    {"directions": ["straight", "right"], "active": True, "activeDirection": "right"},
    {"directions": ["right"], "active": True, "activeDirection": "right"},
  ]


def test_arterial_prep_requires_matching_lanes():
  enable_nav_guided()
  ctrl = NavGuidedSlowdown()
  ctrl.enabled = True
  ctrl.frame = 1

  # No lanes → fail-safe, no prep even at 300 m
  sm = FakeSM(DummyNav("turn", "right", 300.0, lanes=[]), recv_time=99.5,
              car_state=DummyCarState(vEgo=15.0))
  ctrl.update(sm, True, False, 15.0, 0.0, 20.0, now=100.0)
  assert not ctrl.lane_prep_active

  # Single-lane road (len==1) → never trigger multi-lane arterial prep
  ctrl = NavGuidedSlowdown()
  ctrl.enabled = True
  ctrl.frame = 1
  single = [{"directions": ["right"], "active": True, "activeDirection": "right"}]
  sm = FakeSM(DummyNav("turn", "right", 300.0, lanes=single), recv_time=99.5,
              car_state=DummyCarState(vEgo=15.0))
  ctrl.update(sm, True, False, 15.0, 0.0, 20.0, now=100.0)
  assert not ctrl.lane_prep_active

  # Matching multi-lane (>=2) at 300 m → prep
  ctrl = NavGuidedSlowdown()
  ctrl.enabled = True
  ctrl.frame = 1
  sm = FakeSM(DummyNav("turn", "right", 300.0, lanes=_right_turn_lanes()), recv_time=99.5,
              car_state=DummyCarState(vEgo=15.0))
  ctrl.update(sm, True, False, 15.0, 0.0, 20.0, now=100.0)
  assert ctrl.lane_prep_active
  assert ctrl.maneuver_kind == int(NavManeuverKind.TURN)


def test_arterial_prep_distance_window():
  enable_nav_guided()
  for dist, expect in (
    (ARTERIAL_LANE_PREP_MAX_M + 20.0, False),  # too far
    (350.0, True),
    (ARTERIAL_LANE_PREP_MIN_M, True),
    (ARTERIAL_LANE_PREP_MIN_M - 20.0, False),  # inside desire window, not prep band
    (80.0, False),
  ):
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    sm = FakeSM(DummyNav("turn", "right", dist, lanes=_right_turn_lanes()), recv_time=99.5,
                car_state=DummyCarState(vEgo=12.0))
    ctrl.update(sm, True, False, 12.0, 0.0, 20.0, now=100.0)
    assert ctrl.lane_prep_active is expect, f"dist={dist}"


def test_arterial_prep_preserves_level2_gates():
  """lanePrepActive is observational — BSM still sets blockReason; never bypasses."""
  enable_nav_guided()
  ctrl = NavGuidedSlowdown()
  ctrl.enabled = True
  ctrl.frame = 1
  sm = FakeSM(DummyNav("turn", "right", 300.0, lanes=_right_turn_lanes()), recv_time=99.5,
              car_state=DummyCarState(vEgo=12.0, rightBlindspot=True))
  ctrl.update(sm, True, False, 12.0, 0.0, 20.0, now=100.0)
  assert ctrl.lane_prep_active
  assert ctrl.block_reason == "blindspot"

  # Stale nav clears prep
  ctrl = NavGuidedSlowdown()
  ctrl.enabled = True
  ctrl.frame = 1
  sm = FakeSM(DummyNav("turn", "right", 300.0, lanes=_right_turn_lanes()), recv_time=50.0,
              car_state=DummyCarState(vEgo=12.0))
  ctrl.update(sm, True, False, 12.0, 0.0, 20.0, now=100.0)
  assert ctrl.block_reason == "stale_nav"
  assert not ctrl.lane_prep_active


def test_arterial_hud_cue_copy():
  assert nav_guided_block_cue("none", lane_prep_active=True, maneuver_kind=int(NavManeuverKind.TURN)) == \
    "Prep turn lane"
  assert nav_guided_block_cue("none", lane_prep_active=True, maneuver_kind=int(NavManeuverKind.EXIT)) == \
    "Prep exit lane"


def test_exit_prep_unchanged():
  enable_nav_guided(NavGuidedTriggerMode.BLINKER_CONFIRM)
  ctrl = NavGuidedSlowdown()
  ctrl.enabled = True
  ctrl.frame = 1
  sm = FakeSM(DummyNav("off ramp", "right", 200.0), recv_time=99.5,
              car_state=DummyCarState(vEgo=30.0))
  ctrl.update(sm, True, False, 30.0, 0.0, 33.0, now=100.0)
  assert ctrl.lane_prep_active
  assert Params().get_bool("NavGuidedDriving")
