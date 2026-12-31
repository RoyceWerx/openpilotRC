"""Focused unit tests for pigeond SOS almanac-store log hygiene.

The 5-minute UBX-UPD-SOS create NACKs when a flash backup already exists
(typical after restore-on-boot). That failure does not affect live GPS fix and
must not spam cloudlog.error — while real config/init NACKs stay loud.
"""
from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch


def _install_stubs():
  stubs = {
    "requests": MagicMock(),
    "openpilot.cereal": MagicMock(),
    "openpilot.cereal.log": MagicMock(),
    "openpilot.cereal.messaging": MagicMock(),
    "openpilot.common.api": MagicMock(),
    "openpilot.common.time_helpers": MagicMock(system_time_valid=MagicMock(return_value=True)),
    "openpilot.common.params": MagicMock(Params=MagicMock),
    "openpilot.common.serial": MagicMock(Serial=MagicMock),
    "openpilot.common.swaglog": MagicMock(cloudlog=MagicMock()),
    "openpilot.common.hardware": MagicMock(COMMA_HARDWARE=True),
    "openpilot.common.gpio": MagicMock(),
    "openpilot.common.hardware.comma.pins": MagicMock(GPIO=MagicMock()),
  }
  for name, mod in stubs.items():
    sys.modules[name] = mod
  return stubs


_install_stubs()

# Re-import so pigeond binds to these stubs even if another test imported first.
if "openpilot.system.ubloxd.pigeond" in sys.modules:
  del sys.modules["openpilot.system.ubloxd.pigeond"]

from openpilot.system.ubloxd import pigeond  # noqa: E402


class FakePigeon:
  def __init__(self, responses: list[bytes]):
    self.sent: list[bytes] = []
    self._responses = list(responses)

  def send(self, dat: bytes) -> None:
    self.sent.append(dat)

  def receive(self) -> bytes:
    if self._responses:
      return self._responses.pop(0)
    return b""

  def wait_for_ack(self, *args, **kwargs):
    return pigeond.TTYPigeon.wait_for_ack(self, *args, **kwargs)


class TestAlmanacStore(unittest.TestCase):
  def setUp(self):
    pigeond._last_almanac_fail_log = None
    pigeond.cloudlog.reset_mock()

  def test_sos_create_constant_matches_legacy_bytes(self):
    self.assertEqual(
      pigeond.UBLOX_SOS_CREATE,
      b"\xb5\x62\x09\x14\x04\x00\x00\x00\x00\x00\x21\xec",
    )
    self.assertEqual(
      pigeond.UBLOX_SOS_CLEAR,
      b"\xb5\x62\x09\x14\x04\x00\x01\x00\x00\x00\x22\xf0",
    )

  def test_wait_for_ack_logs_error_by_default_on_nack(self):
    pigeon = FakePigeon([pigeond.UBLOX_NACK])
    self.assertFalse(pigeon.wait_for_ack())
    pigeond.cloudlog.error.assert_called_with("Received NACK from ublox")

  def test_wait_for_ack_can_silence_nack_errors(self):
    pigeon = FakePigeon([pigeond.UBLOX_SOS_NACK])
    self.assertFalse(
      pigeon.wait_for_ack(ack=pigeond.UBLOX_SOS_ACK, nack=pigeond.UBLOX_SOS_NACK, log_errors=False)
    )
    pigeond.cloudlog.error.assert_not_called()

  def test_save_almanac_clears_then_creates_and_succeeds(self):
    pigeon = FakePigeon([pigeond.UBLOX_SOS_ACK, pigeond.UBLOX_SOS_ACK])
    self.assertTrue(pigeond.save_almanac(pigeon))
    self.assertEqual(pigeon.sent[0], pigeond.UBLOX_SOS_CLEAR)
    self.assertEqual(pigeon.sent[1], pigeond.UBLOX_SOS_CREATE)
    pigeond.cloudlog.info.assert_called_with("Done storing almanac")
    pigeond.cloudlog.error.assert_not_called()

  def test_save_almanac_failure_is_warning_not_error(self):
    pigeon = FakePigeon([pigeond.UBLOX_SOS_NACK, pigeond.UBLOX_SOS_NACK])
    self.assertFalse(pigeond.save_almanac(pigeon))
    pigeond.cloudlog.warning.assert_called_with("Error storing almanac")
    pigeond.cloudlog.error.assert_not_called()

  def test_save_almanac_failure_is_rate_limited(self):
    with patch("openpilot.system.ubloxd.pigeond.time.monotonic", return_value=1_000.0):
      pigeond.save_almanac(FakePigeon([pigeond.UBLOX_SOS_NACK, pigeond.UBLOX_SOS_NACK]))
    pigeond.cloudlog.warning.assert_called_once_with("Error storing almanac")
    self.assertEqual(pigeond._last_almanac_fail_log, 1_000.0)
    pigeond.cloudlog.warning.reset_mock()

    with patch("openpilot.system.ubloxd.pigeond.time.monotonic", return_value=1_000.0 + 30.0):
      pigeond.save_almanac(FakePigeon([pigeond.UBLOX_SOS_NACK, pigeond.UBLOX_SOS_NACK]))
    pigeond.cloudlog.warning.assert_not_called()

    with patch(
      "openpilot.system.ubloxd.pigeond.time.monotonic",
      return_value=1_000.0 + pigeond.ALMANAC_FAIL_LOG_INTERVAL_SEC,
    ):
      pigeond.save_almanac(FakePigeon([pigeond.UBLOX_SOS_NACK, pigeond.UBLOX_SOS_NACK]))
    pigeond.cloudlog.warning.assert_called_once_with("Error storing almanac")

  def test_clear_almanac_backup_sends_clear_command(self):
    pigeon = FakePigeon([pigeond.UBLOX_SOS_ACK])
    self.assertTrue(pigeond.clear_almanac_backup(pigeon))
    self.assertEqual(pigeon.sent, [pigeond.UBLOX_SOS_CLEAR])


if __name__ == "__main__":
  unittest.main()
