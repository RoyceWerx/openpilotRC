"""webrtcd must pin off the realtime big cores before streaming work."""
from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch


def _install_stubs():
  stubs = {
    "openpilot.system.webrtc.opview_nav": MagicMock(),
    "openpilot.system.webrtc.opview_web": MagicMock(local_ip=MagicMock(return_value="127.0.0.1")),
    "openpilot.system.webrtc.viewer": MagicMock(),
    "openpilot.system.webrtc.device.bitrate": MagicMock(),
    "openpilot.system.webrtc.device.messaging": MagicMock(),
    "openpilot.system.webrtc.helpers": MagicMock(),
    "openpilot.system.webrtc.schema": MagicMock(),
    "openpilot.common.params": MagicMock(Params=MagicMock),
    "openpilot.common.swaglog": MagicMock(cloudlog=MagicMock()),
    "openpilot.cereal": MagicMock(),
    "openpilot.cereal.messaging": MagicMock(),
    "openpilot.cereal.log": MagicMock(),
  }
  for name, mod in stubs.items():
    sys.modules[name] = mod
  sys.modules.setdefault("setproctitle", MagicMock(getproctitle=MagicMock(return_value="test")))
  sys.modules.setdefault("openpilot.common.utils", MagicMock(MovingAverage=MagicMock))
  sys.modules.setdefault("openpilot.common.hardware", MagicMock(PC=True))
  return stubs


_install_stubs()

from openpilot.system.webrtc import webrtcd  # noqa: E402


class TestWebrtcdScheduling(unittest.TestCase):
  def test_configure_process_scheduling_pins_background_cores(self):
    with patch.object(webrtcd, "config_background_process") as cfg:
      webrtcd.configure_process_scheduling()
      cfg.assert_called_once_with()

  def test_configure_process_scheduling_swallows_affinity_errors(self):
    with patch.object(webrtcd, "config_background_process", side_effect=OSError("offline")):
      with patch.object(webrtcd, "cloudlog") as clog:
        webrtcd.configure_process_scheduling()  # must not raise
        clog.exception.assert_called()


if __name__ == "__main__":
  unittest.main()
