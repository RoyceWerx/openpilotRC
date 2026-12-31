"""mapsd must pin off the realtime big cores before doing map work."""
from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch


def _install_stubs():
  stubs = {
    "msgq": MagicMock(),
    "msgq.visionipc": MagicMock(),
    "openpilot.cereal": MagicMock(),
    "openpilot.cereal.messaging": MagicMock(),
    "openpilot.cereal.visionipc": MagicMock(),
    "openpilot.common.swaglog": MagicMock(cloudlog=MagicMock()),
    "openpilot.selfdrive.navigation.helpers": MagicMock(latest_gps_source=MagicMock()),
    "openpilot.selfdrive.navigation.pmtiles": MagicMock(PMTiles=MagicMock),
    "openpilot.selfdrive.navigation.renderer": MagicMock(SIZE=256, MapRenderer=MagicMock),
    "openpilot.selfdrive.navigation.route": MagicMock(RouteTracker=MagicMock),
    "openpilot.selfdrive.navigation.tiles": MagicMock(RemoteTiles=MagicMock),
    "numpy": MagicMock(),
  }
  # Force stubs even if a sibling test already imported a real module.
  for name, mod in stubs.items():
    sys.modules[name] = mod
  # Keep realtime importable; only the background helper is asserted via patch.
  sys.modules.setdefault("setproctitle", MagicMock(getproctitle=MagicMock(return_value="test")))
  sys.modules.setdefault("openpilot.common.utils", MagicMock(MovingAverage=MagicMock))
  sys.modules.setdefault("openpilot.common.hardware", MagicMock(PC=True))
  return stubs


_STUBS = _install_stubs()

from openpilot.selfdrive.navigation import mapsd  # noqa: E402


class TestMapsdScheduling(unittest.TestCase):
  def test_configure_process_scheduling_pins_background_cores(self):
    with patch.object(mapsd, "config_background_process") as cfg:
      mapsd.configure_process_scheduling()
      cfg.assert_called_once_with()

  def test_configure_process_scheduling_swallows_affinity_errors(self):
    with patch.object(mapsd, "config_background_process", side_effect=OSError("offline")):
      with patch.object(mapsd, "cloudlog") as clog:
        mapsd.configure_process_scheduling()  # must not raise
        clog.exception.assert_called()


if __name__ == "__main__":
  unittest.main()
