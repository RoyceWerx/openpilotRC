"""Unit tests for SCC-Vision exit soft-release (planner handoff) + leaving-state slew."""
import sys
from unittest import mock

import pytest

# Stub Params before vision_controller loads libparams_c.so
sys.modules.setdefault("openpilot.common.params", mock.MagicMock())
_params_mod = sys.modules["openpilot.common.params"]
_params_mod.Params = mock.MagicMock(return_value=mock.MagicMock(get_bool=mock.MagicMock(return_value=True)))

from openpilot.common.realtime import DT_MDL  # noqa: E402
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.scc_vision_exit import (  # noqa: E402
  EXIT_RELEASE_JERK_MAX,
  SccVisionExitRelease,
)
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.vision_controller import (  # noqa: E402
  EXIT_RELEASE_JERK_MAX as VISION_LEAVE_JERK_MAX,
  SmartCruiseControlVision,
  VisionState,
)


@pytest.fixture
def scc_v():
  return SmartCruiseControlVision()


@pytest.fixture
def exit_rel():
  return SccVisionExitRelease()


def test_leaving_state_slew_limits_upward_jerk(scc_v):
  scc_v.state = VisionState.leaving
  scc_v.is_active = True
  scc_v._prev_a_cmd = -0.4

  a_slewed = scc_v._apply_exit_release_slew(0.5)
  assert (a_slewed - (-0.4)) / DT_MDL <= VISION_LEAVE_JERK_MAX + 1e-6
  unslewed = (0.5 - (-0.4)) / DT_MDL
  assert unslewed > 2.2


def test_leaving_braking_bypasses_slew(scc_v):
  scc_v.state = VisionState.leaving
  scc_v._prev_a_cmd = 0.3
  assert scc_v._apply_exit_release_slew(-1.5) == -1.5


def test_planner_exit_handoff_slews_upward_atarget(exit_rel):
  """SCC-Vision active→inactive: upward cruise-resume aTarget capped at <= 2.0 m/s³."""
  exit_rel.last_plan_a = 0.5  # previous plan was already near leaving accel
  exit_rel.observe_vision(
    vision_active=False, vision_v_target=15.0,
    v_ego=14.0, v_cruise=30.0, long_enabled=True, long_override=False, arm_release=True,
  )
  assert exit_rel.releasing
  assert exit_rel.a_slewing
  assert abs(exit_rel.prev_plan_a - 0.5) < 1e-9  # seeded from last_plan_a

  inj = exit_rel.inject_release_target(30.0, 14.0)
  assert inj is not None
  v_rel, a_rel = inj
  assert v_rel < 30.0
  assert a_rel > 0.0

  a_raw = 1.0  # would be 10 m/s³ at DT_MDL=0.05
  a_out = exit_rel.slew_plan_a_target(a_raw)
  assert (a_out - 0.5) / DT_MDL <= EXIT_RELEASE_JERK_MAX + 1e-6
  assert a_out < a_raw

  prev = a_out
  peak = (a_out - 0.5) / DT_MDL
  for _ in range(int(3.0 / DT_MDL)):
    a_next = exit_rel.slew_plan_a_target(a_raw)
    peak = max(peak, (a_next - prev) / DT_MDL)
    prev = a_next
    if abs(a_next - a_raw) < 1e-4:
      break
  assert peak <= EXIT_RELEASE_JERK_MAX + 1e-6
  assert abs(prev - a_raw) < 1e-4


def test_planner_exit_seeds_from_last_plan_a_not_vision_a(exit_rel):
  """vision_a=+0.50 while prev plan_a=-0.32: exit must slew up, not self-cancel."""
  # Simulate prior planner ticks while vision was active (plan more negative than vision leaving)
  exit_rel.last_plan_a = -0.32
  exit_rel.prev_plan_a = -0.32
  exit_rel._was_active = True

  # active→inactive: vision leaving accel was +0.50, but plan was -0.32
  exit_rel.observe_vision(
    vision_active=False, vision_v_target=15.0,
    v_ego=14.0, v_cruise=30.0, long_enabled=True, long_override=False, arm_release=True,
  )
  assert exit_rel.releasing
  assert exit_rel.a_slewing
  assert abs(exit_rel.prev_plan_a - (-0.32)) < 1e-9  # NOT +0.50

  # Exit frame: cruise/MPC asks for +0.40 (upward from -0.32)
  a_out = exit_rel.slew_plan_a_target(0.40)
  assert exit_rel.a_slewing is True  # must not self-cancel
  assert exit_rel.releasing is True
  assert (a_out - (-0.32)) / DT_MDL <= EXIT_RELEASE_JERK_MAX + 1e-6
  assert a_out < 0.40
  assert a_out > -0.32


def test_planner_exit_braking_bypasses_immediately(exit_rel):
  exit_rel.last_plan_a = 0.4
  exit_rel.observe_vision(
    vision_active=False, vision_v_target=15.0,
    v_ego=14.0, v_cruise=30.0, long_enabled=True, long_override=False, arm_release=True,
  )
  a_brake = exit_rel.slew_plan_a_target(-1.2)
  assert a_brake == -1.2
  assert exit_rel.a_slewing is False
  assert exit_rel.releasing is False


def test_planner_override_cancels_release(exit_rel):
  exit_rel.last_plan_a = 0.5
  exit_rel.observe_vision(
    vision_active=False, vision_v_target=15.0,
    v_ego=14.0, v_cruise=30.0, long_enabled=True, long_override=False, arm_release=True,
  )
  assert exit_rel.releasing
  exit_rel.observe_vision(
    vision_active=False, vision_v_target=15.0,
    v_ego=14.0, v_cruise=30.0, long_enabled=True, long_override=True, arm_release=False,
  )
  assert exit_rel.releasing is False
