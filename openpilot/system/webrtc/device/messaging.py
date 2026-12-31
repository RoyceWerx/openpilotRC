import asyncio
import json
import logging
import os
import time
from typing import Any

import capnp

from opendbc.car.structs import car
from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot import jetlink_adapter
from openpilot.sunnypilot.selfdrive.controls.lib.lane_centering import LaneCentering, get_lane_centering
from openpilot.system.webrtc import opview_slim
from openpilot.system.webrtc.device.jetlink_detections import (
  JETLINK_DETECTIONS_HOST,
  JETLINK_DETECTIONS_MAX_BYTES,
  JETLINK_DETECTIONS_OBJS_MAX,
  JETLINK_DETECTIONS_PORT,
  JETLINK_DETECTIONS_STALE_S,
  JetlinkDetectionsReceiver,
  normalize_jetlink_detections,
)
from openpilot.system.webrtc.opview_nav import nav_destination
from openpilot.selfdrive.navigation.rivian_route_match import NAV_ROUTE_FILE, read_nav_route_handoff
from openpilot.selfdrive.navigation.rivian_vehicle import LIVE_FILE, read_live

# Rivian power split (RiView's TRUCK/SUV page): 0x1E0 on the car bus carries two torque-like values, rear in bytes 4-5 and
# front in bytes 6-7 (big-endian), about this much at zero torque and rising with drive torque. Undocumented: worked out
# from route c17ea97dc5472650/00000047 (quad motor); which is front is a best guess (front takes more regen).
POWER_SPLIT_ADDR = 0x1E0
POWER_SPLIT_ZERO = 30150
POWER_SPLIT_GAP_S = 0.1

# cereal publishes radarTracks; RiView's opview data channel expects the liveTracks wire name
_LIVE_TRACKS_CEREAL = "radarTracks"
_LIVE_TRACKS_WIRE = "liveTracks"

# Re-export detections helpers for callers / tests that import from messaging
__all__ = [
  "CerealIncomingMessageProxy",
  "CerealOutgoingMessageProxy",
  "DynamicPubMaster",
  "JETLINK_DETECTIONS_HOST",
  "JETLINK_DETECTIONS_MAX_BYTES",
  "JETLINK_DETECTIONS_OBJS_MAX",
  "JETLINK_DETECTIONS_PORT",
  "JETLINK_DETECTIONS_STALE_S",
  "JetlinkDetectionsReceiver",
  "normalize_jetlink_detections",
  "power_split",
]


def power_split(can_msgs: Any) -> dict[str, int] | None:
  """{front, rear} relative to zero torque from a can message's frames, or None when 0x1E0 isn't in them"""
  for c in can_msgs:
    if c.address == POWER_SPLIT_ADDR and c.src == 0 and len(c.dat) >= 8:
      d = c.dat
      return {"front": ((d[6] << 8) | d[7]) - POWER_SPLIT_ZERO, "rear": ((d[4] << 8) | d[5]) - POWER_SPLIT_ZERO}
  return None


def _opview_outgoing_services(services: list[str]) -> list[str]:
  """Map RiView's liveTracks request onto cereal's radarTracks subscription."""
  out: list[str] = []
  seen: set[str] = set()
  for name in services:
    mapped = _LIVE_TRACKS_CEREAL if name == _LIVE_TRACKS_WIRE else name
    if mapped not in seen:
      out.append(mapped)
      seen.add(mapped)
  return out


class CerealOutgoingMessageProxy:
  def __init__(self, services: list[str], enabled: bool = True, raw: bool = False, opview: bool = False,
               jetlink_detections: JetlinkDetectionsReceiver | None = None,
               jetlink_detections_host: str = JETLINK_DETECTIONS_HOST,
               jetlink_detections_port: int = JETLINK_DETECTIONS_PORT):
    self.logger = logging.getLogger("webrtcd")
    self.raw = raw
    self.opview = opview  # slim each service (opview_slim.py) and also send the settings the app can't see
    # opview: accept liveTracks from the app, subscribe to cereal radarTracks
    self.services = _opview_outgoing_services(list(services)) if opview else list(services)
    if raw:
      self.socks = [messaging.sub_sock(s) for s in self.services]
    else:
      self.sm = messaging.SubMaster(self.services)
    self.channels = []
    self._enabled = enabled
    self.params = Params()
    self._last_sent: dict[str, float] = {}
    self._car: dict[str, Any] | None = None
    self._live_mtime: float | None = None
    self._can = messaging.sub_sock("can", conflate=True) if opview else None  # only the newest, for the power split
    # Jetlink / Springbock badge: cache ModelManager names + identity (params JSON), refresh slowly
    self._jetlink_names: tuple[str | None, str | None] = (None, None)
    self._jetlink_identity: dict[str, str] = {}
    self._jetlink_names_at: float = 0.0
    # Optional Jetlink detections UDP relay (opview only; silent when unbound / stale)
    self._jetlink_detections: JetlinkDetectionsReceiver | None = None
    if opview:
      self._jetlink_detections = jetlink_detections if jetlink_detections is not None else JetlinkDetectionsReceiver.shared(
        host=jetlink_detections_host, port=jetlink_detections_port,
      )

  def add_channel(self, channel):
    self.channels.append(channel)

  def enable(self, enable: bool):
    self._enabled = enable

  def to_json(self, msg_content: Any):
    if isinstance(msg_content, capnp._DynamicStructReader):
      msg_dict = msg_content.to_dict()
    elif isinstance(msg_content, capnp._DynamicListReader):
      msg_dict = [self.to_json(msg) for msg in msg_content]
    elif isinstance(msg_content, bytes):
      msg_dict = msg_content.decode()
    else:
      msg_dict = msg_content

    return msg_dict

  def _send(self, service: str, data, mono_time: int, valid: bool = True):
    encoded_msg = json.dumps({"type": service, "logMonoTime": mono_time, "valid": valid, "data": data}).encode()
    for channel in self.channels:
      if channel.is_open():
        channel.send(encoded_msg)

  def _opview_params(self) -> dict[str, Any]:
    if self._car is None and (cp_bytes := self.params.get("CarParamsPersistent")):  # carParams is only published every ~50 s
      cp = messaging.log_from_bytes(cp_bytes, car.CarParams)
      # maxLateralAccel: full scale of the torque bar, as on the comma
      self._car = {"CarBrand": cp.brand, "CarFlags": cp.flags, "CarMaxLateralAccel": round(cp.maxLateralAccel, 3)}
      # R1T or R1S, from the VIN's model line (its 4th character), never the VIN itself
      if cp.brand == "rivian":
        self._car["CarModel"] = {"T": "R1T", "S": "R1S"}.get(cp.carVin[3:4], "")
    return {
      **(self._car or {"CarBrand": "", "CarFlags": 0}),
      **{k: self.params.get_bool(k) for k in ("IsMetric", "RoadNameToggle", "TrueVEgoUI", "ShowTurnSignals", "BlindSpot",
                                              "NavigationEnabled")},
      # RiView reads this flag; the setting is now LaneCentering (off / Blendful / Lane Guard)
      "LaneGuardEnabled": get_lane_centering(self.params) == LaneCentering.lane_guard,
      "SpeedLimitMode": int(self.params.get("SpeedLimitMode", return_default=True) or 0),
      "NavDestination": nav_destination(self.params),  # {latitude, longitude} or None
    }

  def update_raw(self):
    for sock in self.socks:
      for dat in messaging.drain_sock_raw(sock):
        for channel in self.channels:
          if channel.is_open() and len(dat) <= channel.max_message_size():
            channel.send(dat)

  def update(self):
    if self.raw:
      self.update_raw()
      return

    # this is blocking in async context...
    self.sm.update(0)
    now = time.monotonic()
    for service, updated in self.sm.updated.items():
      if not updated:
        continue
      wire_type = _LIVE_TRACKS_WIRE if (self.opview and service == _LIVE_TRACKS_CEREAL) else service
      if self.opview:
        rate_key = _LIVE_TRACKS_WIRE if service == _LIVE_TRACKS_CEREAL else service
        if now - self._last_sent.get(rate_key, 0.) < opview_slim.min_gap_s(rate_key):
          continue
        self._last_sent[rate_key] = now
        msg_dict = opview_slim.slim(wire_type, self.sm[service])
      else:
        msg_dict = self.to_json(self.sm[service])
      self._send(wire_type, msg_dict, self.sm.logMonoTime[service], self.sm.valid[service])

    if self.opview and now - self._last_sent.get("opviewParams", 0.) >= 1.:
      self._last_sent["opviewParams"] = now
      self._send("opviewParams", self._opview_params(), time.monotonic_ns())
      self._send_rivian_state()

    if self.opview:
      self._maybe_send_jetlink(now)
      self._maybe_send_jetlink_detections(now)

    if self._can is not None and (self._car or {}).get("CarBrand") == "rivian" and \
       now - self._last_sent.get("powerSplit", 0.) >= POWER_SPLIT_GAP_S:
      self._last_sent["powerSplit"] = now
      msg = messaging.recv_sock(self._can)
      split = power_split(msg.can) if msg is not None else None
      if split is not None:
        self._send("powerSplit", split, msg.logMonoTime)

  def _send_rivian_state(self):
    """rivian_bridge's vehicle data (rivian_vehicle.py) when it has changed, with its age by the comma's clock"""
    try:
      mtime = os.path.getmtime(LIVE_FILE)
    except OSError:
      return
    if mtime == self._live_mtime:
      return
    data = read_live()
    if data is None:
      return
    self._live_mtime = mtime
    at = data.get("at")
    # the bridge stamps its frames with the epoch time, so the age is taken on that clock
    data["ageS"] = round(max(time.time() - at, 0.0), 1) if isinstance(at, (int, float)) else None  # noqa: TID251
    # navd stamps rivian_google_maps vs mapbox_fallback onto the polyline handoff when it routes
    handoff = read_nav_route_handoff(NAV_ROUTE_FILE)
    if isinstance(handoff, dict) and handoff.get("routeSource"):
      data["routeSource"] = handoff["routeSource"]
    self._send("rivianState", data, time.monotonic_ns())

  def _refresh_jetlink_params(self, now: float) -> None:
    """Refresh ModelManager names + JetlinkSpec identity; cached ~2 s (no hot-path JSON)."""
    if now - self._jetlink_names_at < 2.0 and self._jetlink_names_at > 0.0:
      return
    big_name = fallback_name = None
    identity: dict[str, str] = {}
    try:
      big_bundle = self.params.get("ModelManager_ActiveBundleChestnut")
      fallback_bundle = self.params.get("ModelManager_ActiveBundle")
      big_name = opview_slim._bundle_display_name(big_bundle)
      fallback_name = opview_slim._bundle_display_name(fallback_bundle)
      spec = self.params.get("JetlinkSpec")
      identity = opview_slim.jetlink_model_identity(spec, big_bundle)
      # Prefer a specific tag when the chestnut display name is more than the stock label
      if isinstance(big_name, str) and big_name.strip():
        tag = big_name.strip()
        if tag.lower().endswith(" model"):
          tag = tag[: -len(" model")].strip() or tag
        if tag and tag != opview_slim.JETLINK_BIG_MODEL_DEFAULT:
          identity.setdefault("activeModelTag", tag)
          identity.setdefault("activeModel", tag)
    except Exception:
      pass
    self._jetlink_names = (big_name, fallback_name)
    self._jetlink_identity = identity
    self._jetlink_names_at = now

  def _jetlink_model_names(self, now: float) -> tuple[str | None, str | None]:
    """(big_name, fallback_name) from ModelManager params; cached ~2 s to avoid hot-loop JSON."""
    self._refresh_jetlink_params(now)
    return self._jetlink_names

  def _jetlink_model_identity(self, now: float) -> dict[str, str]:
    """onnx / plan / slot identity for RiView; same cache as model names."""
    self._refresh_jetlink_params(now)
    return self._jetlink_identity

  def _maybe_send_jetlink(self, now: float) -> None:
    """Synthetic `jetlink` health for RiView (Springbock USB 3 vs Chronos fallback)."""
    if now - self._last_sent.get("jetlink", 0.) < opview_slim.min_gap_s("jetlink"):
      return
    # Prefer live modelV2 when subscribed; else emit safe Chronos defaults
    model = None
    mono = time.monotonic_ns()
    try:
      if self.sm.seen.get("modelV2", False):
        model = self.sm["modelV2"]
        mono = self.sm.logMonoTime.get("modelV2", mono)
    except Exception:
      model = None
    big_name, fallback_name = self._jetlink_model_names(now)
    identity = self._jetlink_model_identity(now)
    try:
      link_on = bool(jetlink_adapter.link_on())
    except Exception:
      link_on = None
    data = opview_slim.jetlink_telemetry(
      model,
      big_model_name=big_name,
      fallback_model_name=fallback_name,
      link_on=link_on,
      model_identity=identity,
    )
    self._last_sent["jetlink"] = now
    self._send("jetlink", data, mono)

  def _maybe_send_jetlink_detections(self, now: float) -> None:
    """Forward a fresh Jetlink detections UDP packet on the opview channel (≤ 5 Hz). Silent when absent/stale."""
    recv = self._jetlink_detections
    if recv is None:
      return
    if now - self._last_sent.get("jetlinkDetections", 0.) < opview_slim.min_gap_s("jetlinkDetections"):
      return
    data = recv.poll()
    if data is None:
      return
    self._last_sent["jetlinkDetections"] = now
    self._send("jetlinkDetections", data, time.monotonic_ns())

  async def run(self):
    while True:
      if not self._enabled:
        await asyncio.sleep(0.01)
        continue
      try:
        self.update()
      except Exception:
        self.logger.exception("Cereal outgoing proxy failure")
      await asyncio.sleep(0.01)


class CerealIncomingMessageProxy:
  def __init__(self, pm: messaging.PubMaster):
    self.pm = pm

  def send(self, message: bytes | str):
    msg_json = json.loads(message)
    msg_type, msg_data = msg_json["type"], msg_json["data"]
    size = None
    if not isinstance(msg_data, dict):
      size = len(msg_data)

    msg = messaging.new_message(msg_type, size=size)
    setattr(msg, msg_type, msg_data)
    self.pm.send(msg_type, msg)


class DynamicPubMaster(messaging.PubMaster):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.lock = asyncio.Lock()

  async def add_services_if_needed(self, services):
    async with self.lock:
      for service in services:
        if service not in self.sock:
          self.sock[service] = messaging.pub_sock(service)
