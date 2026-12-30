"""Optional Jetlink sidecar detections over UDP (RiView Camera-First AR).

Stdlib-only so unit tests can exercise the listener without cereal / Params / msgq.
CerealOutgoingMessageProxy in messaging.py owns the opview data-channel forward.
"""
from __future__ import annotations

import contextlib
import json
import math
import socket
import threading
import time
from typing import Any

JETLINK_DETECTIONS_HOST = "0.0.0.0"
JETLINK_DETECTIONS_PORT = 8770
JETLINK_DETECTIONS_MAX_BYTES = 2048
JETLINK_DETECTIONS_STALE_S = 0.6
JETLINK_DETECTIONS_OBJS_MAX = 32


def _finite_number(value: Any, default: float | int | None = 0.0) -> float | int | None:
  try:
    if isinstance(value, bool):
      return default
    if isinstance(value, int) and not isinstance(value, bool):
      return value
    v = float(value)
  except (TypeError, ValueError):
    return default
  if not math.isfinite(v):
    return default
  return v


def normalize_jetlink_detections(payload: Any) -> dict[str, Any] | None:
  """Validate / normalize a Jetlink detections JSON object. Returns None when malformed."""
  if not isinstance(payload, dict):
    return None
  objs_in = payload.get("objs", [])
  if objs_in is None:
    objs_in = []
  if not isinstance(objs_in, list):
    return None
  objs: list[dict[str, Any]] = []
  for item in objs_in[:JETLINK_DETECTIONS_OBJS_MAX]:
    if not isinstance(item, dict):
      continue
    box = item.get("box")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
      continue
    box_nums: list[float] = []
    ok = True
    for b in box:
      n = _finite_number(b, None)
      if n is None:
        ok = False
        break
      box_nums.append(round(float(n), 3))
    if not ok:
      continue
    conf = _finite_number(item.get("conf"), 0.0)
    obj_id = _finite_number(item.get("id"), 0)
    cls_val = item.get("cls", "")
    if not isinstance(cls_val, (str, int, float)):
      cls_val = str(cls_val)
    elif isinstance(cls_val, float):
      cls_val = int(cls_val) if math.isfinite(cls_val) else 0
    objs.append({
      "id": int(obj_id) if obj_id is not None else 0,
      "cls": cls_val,
      "conf": round(float(conf) if conf is not None else 0.0, 3),
      "box": box_nums,
    })

  def _round_opt(key: str, places: int = 3) -> Any:
    if key not in payload:
      return None
    raw = payload[key]
    if isinstance(raw, str):
      return raw
    num = _finite_number(raw, None)
    if num is None:
      return raw if isinstance(raw, (bool, str)) else None
    if isinstance(num, int) and not isinstance(num, bool):
      return num
    return round(float(num), places)

  out: dict[str, Any] = {"objs": objs}
  for key, places in (("v", 3), ("ts_ms", 3), ("hz", 3), ("det_ms", 3)):
    val = _round_opt(key, places)
    if val is not None:
      out[key] = val
  status = payload.get("status")
  if status is not None:
    out["status"] = status if isinstance(status, (str, int, bool)) else str(status)
  return out


class JetlinkDetectionsReceiver:
  """Shared non-blocking UDP listener for optional Jetlink detection packets.

  Multiple CerealOutgoingMessageProxy instances reuse one bound socket so reconnects
  do not hit EADDRINUSE. Bind failures are silent (no sidecar / port taken → no-op).
  """

  _shared: JetlinkDetectionsReceiver | None = None
  _shared_lock = threading.Lock()

  def __init__(self, host: str = JETLINK_DETECTIONS_HOST, port: int = JETLINK_DETECTIONS_PORT):
    self.host = host
    self.port = port
    self._sock: socket.socket | None = None
    self._latest: dict[str, Any] | None = None
    self._latest_at: float = 0.0
    self._lock = threading.Lock()
    self._bind()

  def _bind(self) -> None:
    try:
      sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
      sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
      sock.setblocking(False)
      sock.bind((self.host, self.port))
      # port=0 → OS ephemeral; remember the real port for senders / tests
      self.port = sock.getsockname()[1]
      self._sock = sock
    except OSError:
      if self._sock is not None:
        with contextlib.suppress(Exception):
          self._sock.close()
      self._sock = None

  @classmethod
  def shared(cls, host: str = JETLINK_DETECTIONS_HOST, port: int = JETLINK_DETECTIONS_PORT) -> JetlinkDetectionsReceiver:
    with cls._shared_lock:
      if cls._shared is None or cls._shared.host != host or cls._shared.port != port or not cls._shared.bound:
        cls._shared = cls(host=host, port=port)
      return cls._shared

  @classmethod
  def reset_shared(cls) -> None:
    """Drop the process-wide singleton (unit tests)."""
    with cls._shared_lock:
      if cls._shared is not None:
        cls._shared.close()
        cls._shared = None

  @property
  def bound(self) -> bool:
    return self._sock is not None

  def close(self) -> None:
    sock = self._sock
    self._sock = None
    if sock is not None:
      with contextlib.suppress(Exception):
        sock.close()

  def poll(self) -> dict[str, Any] | None:
    """Drain the UDP queue; keep only the latest valid packet. Returns it if fresh (≤ stale window)."""
    sock = self._sock
    if sock is None:
      return None
    latest = None
    now = time.monotonic()
    while True:
      try:
        data, _addr = sock.recvfrom(JETLINK_DETECTIONS_MAX_BYTES + 1)
      except BlockingIOError:
        break
      except OSError:
        break
      if len(data) > JETLINK_DETECTIONS_MAX_BYTES:
        continue
      try:
        payload = json.loads(data.decode("utf-8"))
      except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        continue
      normalized = normalize_jetlink_detections(payload)
      if normalized is not None:
        latest = normalized
        now = time.monotonic()
    with self._lock:
      if latest is not None:
        self._latest = latest
        self._latest_at = now
      cached = self._latest
      cached_at = self._latest_at
    if cached is None:
      return None
    if (time.monotonic() - cached_at) > JETLINK_DETECTIONS_STALE_S:
      return None
    return cached
