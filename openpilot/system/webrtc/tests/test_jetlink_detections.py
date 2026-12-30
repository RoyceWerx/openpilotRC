"""Unit tests for the optional Jetlink detections UDP → opview data-channel relay."""
import json
import socket
import sys
import time
from unittest.mock import MagicMock, patch

import pytest

from openpilot.system.webrtc import opview_slim
from openpilot.system.webrtc.device.jetlink_detections import (
  JETLINK_DETECTIONS_MAX_BYTES,
  JETLINK_DETECTIONS_STALE_S,
  JetlinkDetectionsReceiver,
  normalize_jetlink_detections,
)


def _ensure_messaging():
  """Import messaging with native-only deps stubbed; leave opview_nav / rivian real."""
  if "openpilot.system.webrtc.device.messaging" in sys.modules:
    from openpilot.system.webrtc.device import messaging as webrtc_messaging
    return webrtc_messaging
  sys.modules.setdefault("openpilot.common.params", MagicMock(Params=MagicMock()))
  sys.modules.setdefault(
    "openpilot.sunnypilot.selfdrive.controls.lib.lane_centering",
    MagicMock(LaneCentering=MagicMock(lane_guard="lane_guard"), get_lane_centering=MagicMock(return_value=None)),
  )
  sys.modules.setdefault("openpilot.jetlink_adapter", MagicMock())
  from openpilot.system.webrtc.device import messaging as webrtc_messaging
  return webrtc_messaging


def _valid_payload(**overrides):
  data = {
    "v": 1,
    "ts_ms": 123456.789,
    "hz": 5.0,
    "status": "ok",
    "det_ms": 12.3456,
    "objs": [
      {"id": 1, "cls": "car", "conf": 0.91234, "box": [0.11, 0.22, 0.33, 0.44]},
      {"id": 2, "cls": "truck", "conf": 0.5, "box": [1, 2, 3, 4]},
    ],
  }
  data.update(overrides)
  return data


def _send_udp(host: str, port: int, payload: bytes | dict):
  data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
  sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  try:
    sock.sendto(data, (host, port))
  finally:
    sock.close()


@pytest.fixture
def detections_recv():
  JetlinkDetectionsReceiver.reset_shared()
  recv = JetlinkDetectionsReceiver(host="127.0.0.1", port=0)
  assert recv.bound
  yield recv
  recv.close()
  JetlinkDetectionsReceiver.reset_shared()


def test_normalize_jetlink_detections_schema():
  out = normalize_jetlink_detections(_valid_payload())
  assert out is not None
  assert out["v"] == 1
  assert out["ts_ms"] == 123456.789
  assert out["hz"] == 5.0
  assert out["status"] == "ok"
  assert out["det_ms"] == 12.346
  assert out["objs"][0] == {"id": 1, "cls": "car", "conf": 0.912, "box": [0.11, 0.22, 0.33, 0.44]}
  assert out["objs"][1]["box"] == [1.0, 2.0, 3.0, 4.0]
  # malformed / non-dict
  assert normalize_jetlink_detections(None) is None
  assert normalize_jetlink_detections([]) is None
  assert normalize_jetlink_detections({"objs": "nope"}) is None
  # bad box dropped, good objs kept
  bad = _valid_payload(objs=[
    {"id": 1, "cls": "car", "conf": 0.9, "box": [1, 2, 3]},  # not 4
    {"id": 2, "cls": "car", "conf": 0.8, "box": [1, 2, 3, float("nan")]},
    {"id": 3, "cls": "car", "conf": 0.7, "box": [1, 2, 3, 4]},
  ])
  cleaned = normalize_jetlink_detections(bad)
  assert cleaned is not None and len(cleaned["objs"]) == 1 and cleaned["objs"][0]["id"] == 3


def test_udp_valid_packet_delivery(detections_recv):
  _send_udp("127.0.0.1", detections_recv.port, _valid_payload())
  time.sleep(0.01)
  got = detections_recv.poll()
  assert got is not None
  assert got["status"] == "ok"
  assert len(got["objs"]) == 2
  assert got["objs"][0]["cls"] == "car"


def test_udp_keeps_latest_and_drops_oversize_and_malformed(detections_recv):
  _send_udp("127.0.0.1", detections_recv.port, b"{not-json")
  _send_udp("127.0.0.1", detections_recv.port, b"x" * (JETLINK_DETECTIONS_MAX_BYTES + 64))
  _send_udp("127.0.0.1", detections_recv.port, _valid_payload(status="first"))
  _send_udp("127.0.0.1", detections_recv.port, _valid_payload(status="latest"))
  time.sleep(0.01)
  got = detections_recv.poll()
  assert got is not None
  assert got["status"] == "latest"


def test_udp_stale_expiry(detections_recv):
  _send_udp("127.0.0.1", detections_recv.port, _valid_payload(status="fresh"))
  time.sleep(0.01)
  assert detections_recv.poll()["status"] == "fresh"
  # Age the cache past the stale window without waiting wall-clock 600 ms
  detections_recv._latest_at = time.monotonic() - (JETLINK_DETECTIONS_STALE_S + 0.05)
  assert detections_recv.poll() is None


def test_udp_silent_noop_without_sidecar(detections_recv):
  assert detections_recv.poll() is None  # nothing sent → nothing forwarded


def test_jetlink_detections_rate_constant():
  assert opview_slim.OPVIEW_RATES_HZ["jetlinkDetections"] == 5.0
  assert abs(opview_slim.min_gap_s("jetlinkDetections") - 0.9 / 5.0) < 1e-9


def test_shared_receiver_no_eaddrinuse():
  JetlinkDetectionsReceiver.reset_shared()
  a = JetlinkDetectionsReceiver.shared(host="127.0.0.1", port=0)
  assert a.bound
  port = a.port
  b = JetlinkDetectionsReceiver.shared(host="127.0.0.1", port=port)
  assert b is a  # same singleton, no second bind
  # A fresh instance on the same port with SO_REUSEADDR should also succeed (or soft-fail, never raise)
  c = JetlinkDetectionsReceiver(host="127.0.0.1", port=port)
  assert c.bound or not c.bound  # either way: no exception
  c.close()
  JetlinkDetectionsReceiver.reset_shared()


def _proxy_with_detections(recv, *, opview: bool = True):
  """Build a CerealOutgoingMessageProxy with SubMaster/can sock mocked."""
  webrtc_messaging = _ensure_messaging()
  with (
    patch.object(webrtc_messaging.messaging, "SubMaster", MagicMock()),
    patch.object(webrtc_messaging.messaging, "sub_sock", MagicMock()),
  ):
    return webrtc_messaging.CerealOutgoingMessageProxy(
      ["carState"], opview=opview, jetlink_detections=recv if opview else None,
    )


def test_opview_false_does_not_bind_or_send():
  JetlinkDetectionsReceiver.reset_shared()
  proxy = _proxy_with_detections(None, opview=False)
  assert proxy._jetlink_detections is None
  assert JetlinkDetectionsReceiver._shared is None


def test_proxy_forwards_detections_with_rate_limit():
  JetlinkDetectionsReceiver.reset_shared()
  recv = JetlinkDetectionsReceiver(host="127.0.0.1", port=0)
  proxy = _proxy_with_detections(recv)
  channel = MagicMock()
  channel.is_open.return_value = True
  proxy.add_channel(channel)

  _send_udp("127.0.0.1", recv.port, _valid_payload(status="go"))
  time.sleep(0.01)

  now = time.monotonic()
  proxy._maybe_send_jetlink_detections(now)
  assert channel.send.call_count == 1
  sent = json.loads(channel.send.call_args.args[0])
  assert sent["type"] == "jetlinkDetections"
  assert sent["data"]["status"] == "go"
  assert "objs" in sent["data"]

  # Within the 5 Hz gap → no second send
  proxy._maybe_send_jetlink_detections(now + 0.01)
  assert channel.send.call_count == 1

  gap = opview_slim.min_gap_s("jetlinkDetections")
  _send_udp("127.0.0.1", recv.port, _valid_payload(status="again"))
  time.sleep(0.01)
  proxy._maybe_send_jetlink_detections(now + gap + 0.01)
  assert channel.send.call_count == 2
  assert json.loads(channel.send.call_args.args[0])["data"]["status"] == "again"

  recv.close()
  JetlinkDetectionsReceiver.reset_shared()


def test_proxy_silent_when_stale_or_empty():
  JetlinkDetectionsReceiver.reset_shared()
  recv = JetlinkDetectionsReceiver(host="127.0.0.1", port=0)
  proxy = _proxy_with_detections(recv)
  channel = MagicMock()
  channel.is_open.return_value = True
  proxy.add_channel(channel)

  proxy._maybe_send_jetlink_detections(time.monotonic())
  channel.send.assert_not_called()

  _send_udp("127.0.0.1", recv.port, _valid_payload())
  time.sleep(0.01)
  recv.poll()  # populate cache
  recv._latest_at = time.monotonic() - 1.0  # force stale
  proxy._last_sent.clear()
  proxy._maybe_send_jetlink_detections(time.monotonic())
  channel.send.assert_not_called()

  recv.close()
  JetlinkDetectionsReceiver.reset_shared()
