"""Unit tests for local livestream bitrate ladder defaults."""
import os

from openpilot.system.webrtc.device import bitrate as bitrate_mod


def test_stream_bitrate_ladder_defaults(monkeypatch):
  monkeypatch.delenv("STREAM_BITRATE", raising=False)
  ladder = bitrate_mod.stream_bitrate_ladder()
  assert ladder == [
    bitrate_mod.STREAM_BITRATE_FLOOR,
    bitrate_mod.STREAM_BITRATE_MED,
    bitrate_mod.DEFAULT_STREAM_BITRATE,
  ]
  assert ladder[0] == 4_000_000
  assert ladder[-1] == 8_000_000
  assert ladder[0] < ladder[1] <= ladder[2]


def test_stream_bitrate_ladder_respects_env(monkeypatch):
  monkeypatch.setenv("STREAM_BITRATE", "10000000")
  ladder = bitrate_mod.stream_bitrate_ladder()
  assert ladder[-1] == 10_000_000
  assert ladder[0] == bitrate_mod.STREAM_BITRATE_FLOOR
  assert ladder[0] < ladder[1] <= ladder[2]


def test_livestream_controller_starts_at_high(monkeypatch):
  monkeypatch.delenv("STREAM_BITRATE", raising=False)
  published: list[int] = []

  class FakeParams:
    def put(self, key, value):
      published.append(int(value))

  ctrl = bitrate_mod.LivestreamBitrateController(lambda: {}, FakeParams(), enabled=True)
  assert ctrl.level == 2
  assert ctrl.bitrates[-1] == 8_000_000
  assert ctrl.bitrates[0] == 4_000_000
  assert published == [8_000_000]
  assert ctrl.label_to_bitrate["low"] == 4_000_000
  assert ctrl.label_to_bitrate["high"] == 8_000_000


def test_set_quality_manual_and_auto(monkeypatch):
  monkeypatch.delenv("STREAM_BITRATE", raising=False)
  published: list[int] = []

  class FakeParams:
    def put(self, key, value):
      published.append(int(value))

  ctrl = bitrate_mod.LivestreamBitrateController(lambda: {}, FakeParams())
  published.clear()
  ctrl.set_quality("low")
  assert published == [4_000_000]
  assert ctrl._auto is False
  ctrl.set_quality("auto")
  assert ctrl._auto is True
