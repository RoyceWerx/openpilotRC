"""Focused unit tests for SCC-Vision upward-only exit release slew (PR #16).

Mocks Params/libparams so the slew invariants can be verified without a full scons build.
"""
import sys
from unittest import mock

import pytest

# Stub Params before vision_controller (and OpenpilotTestCase-free import path) loads libparams_c.so
sys.modules.setdefault("openpilot.common.params", mock.MagicMock())
_params_mod = sys.modules["openpilot.common.params"]
_params_mod.Params = mock.MagicMock(return_value=mock.MagicMock(get_bool=mock.MagicMock(return_value=True)))

from openpilot.common.realtime import DT_MDL  # noqa: E402
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.vision_controller import (  # noqa: E402
  EXIT_RELEASE_JERK_MAX,
  SmartCruiseControlVision,
  VisionState,
)


@pytest.fixture
def scc_v():
  return SmartCruiseControlVision()


def test_exit_release_slew_limits_upward_jerk(scc_v):
  scc_v.state = VisionState.leaving
  scc_v.is_active = True
  scc_v._was_active = True
  scc_v._prev_a_cmd = -0.4
  scc_v._soft_releasing = False

  a_slewed = scc_v._apply_exit_release_slew(0.5)
  max_step = EXIT_RELEASE_JERK_MAX * DT_MDL
  assert a_slewed <= -0.4 + max_step + 1e-9
  assert (a_slewed - (-0.4)) / DT_MDL <= EXIT_RELEASE_JERK_MAX + 1e-6

  # Unslewed spike would be (0.5 - (-0.4)) / DT_MDL = 18 m/s³ >> 2.2
  unslewed_jerk = (0.5 - (-0.4)) / DT_MDL
  assert unslewed_jerk > 2.2
  assert (a_slewed - (-0.4)) / DT_MDL <= 2.2 + 1e-6

  scc_v._prev_a_cmd = a_slewed
  peak_jerk = (a_slewed - (-0.4)) / DT_MDL
  for _ in range(int(2.0 / DT_MDL)):
    a_next = scc_v._apply_exit_release_slew(0.5)
    peak_jerk = max(peak_jerk, (a_next - scc_v._prev_a_cmd) / DT_MDL)
    scc_v._prev_a_cmd = a_next
    if abs(a_next - 0.5) < 1e-6:
      break
  assert peak_jerk <= EXIT_RELEASE_JERK_MAX + 1e-6
  assert abs(scc_v._prev_a_cmd - 0.5) < 1e-6


def test_exit_release_braking_bypasses_slew(scc_v):
  scc_v.state = VisionState.leaving
  scc_v.is_active = True
  scc_v._was_active = True
  scc_v._prev_a_cmd = 0.3
  scc_v._soft_releasing = True

  a_brake = scc_v._apply_exit_release_slew(-1.5)
  assert a_brake == -1.5
  assert scc_v._soft_releasing is False


def test_non_releasing_upward_not_slewed_when_inactive(scc_v):
  scc_v.state = VisionState.enabled
  scc_v.is_active = False
  scc_v._was_active = False
  scc_v._soft_releasing = False
  scc_v._prev_a_cmd = 0.0
  assert scc_v._apply_exit_release_slew(0.4) == 0.4
