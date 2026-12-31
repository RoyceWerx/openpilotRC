"""Unit tests for background vs realtime core affinity helpers."""
from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch


def _install_stubs():
  stubs = {
    "setproctitle": MagicMock(getproctitle=MagicMock(return_value="test")),
    "openpilot.common.utils": MagicMock(MovingAverage=MagicMock),
    "openpilot.common.hardware": MagicMock(PC=True),
  }
  for name, mod in stubs.items():
    sys.modules.setdefault(name, mod)
  return stubs


_install_stubs()

from openpilot.common.realtime import (  # noqa: E402
  BACKGROUND_AFFINITY_CORES,
  config_background_process,
)


# Big cores reserved for safety-critical / UI realtime work on SDM845.
RT_BIG_CORES = {4, 5, 6, 7}


class TestRealtimeAffinity(unittest.TestCase):
  def test_background_cores_stay_off_realtime_big_cores(self):
    self.assertEqual(BACKGROUND_AFFINITY_CORES, [0, 1, 2, 3])
    self.assertTrue(set(BACKGROUND_AFFINITY_CORES).isdisjoint(RT_BIG_CORES))

  def test_config_background_process_defaults_to_little_cores(self):
    with patch("openpilot.common.realtime.set_core_affinity") as set_aff:
      config_background_process()
    set_aff.assert_called_once_with([0, 1, 2, 3])

  def test_config_background_process_accepts_override_cores(self):
    with patch("openpilot.common.realtime.set_core_affinity") as set_aff:
      config_background_process([0, 1])
    set_aff.assert_called_once_with([0, 1])


if __name__ == "__main__":
  unittest.main()
