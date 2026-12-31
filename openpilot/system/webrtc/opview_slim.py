"""Telemetry for the opview app: each service cut down to the fields the app reads, floats rounded, each at its own rate.

Sent whole, webrtcd's data channel carried ~330 kB/s, mostly fields opview never reads. A service missing from
OPVIEW_FIELDS is still sent whole (rounded), so a new readout works before its fields are added here.
"""
import math
from typing import Any

import capnp

UNION = "__union__"  # keep whichever member of the union is set, as {member: fields}

_XYZ = {"x": True, "y": True, "z": True}
_LEAD = {"present": True, "radar": True, "dRel": True, "yRel": True, "vRel": True, "vLead": True}

_GPS = {
  "latitude": 7, "longitude": 7, "speed": True, "bearingDeg": True, "horizontalAccuracy": True, "bearingAccuracyDeg": True,
  "hasFix": True, "unixTimestampMillis": True,
}

# a navRoute is thinned to at most this many points: ~23 kB, well under the data channel's 64 kB message limit
NAV_ROUTE_MAX_POINTS = 1000

# RiView multi-lane AR: cereal publishes radarTracks (Car.RadarData.points); liveTracksDEPRECATED is gone.
# Wire JSON type for opview is still "liveTracks" (list of track dicts). Cap keeps messages tiny vs 64 kB.
LIVE_TRACKS_MAX = 24
# Active RadarPoint fields only (aRel / stationary / oncoming lived on LiveTracksDEPRECATED, not RadarPoint)
_LIVE_TRACK = {"trackId": True, "dRel": True, "yRel": True, "vRel": True}

# RiView Springbock / Chronos badge defaults when ModelManager names are absent
JETLINK_BIG_MODEL_DEFAULT = "Springbock"
JETLINK_FALLBACK_MODEL_DEFAULT = "Chronos"
JETLINK_TRANSPORT_USB3 = "usb3"
# Jetlink status is tiny; keep well under modelV2 rate so older tablets stay cool
JETLINK_RATE_HZ = 2.0
JETLINK_DETECTIONS_RATE_HZ = 5.0

# a leaf is True (floats rounded to 3 places) or the number of places to keep, a struct (or a list of structs) is a dict
# of its fields
OPVIEW_FIELDS: dict[str, dict] = {
  "modelV2": {
    "position": _XYZ, "laneLines": _XYZ, "laneLineProbs": True, "roadEdges": _XYZ, "roadEdgeStds": True,
    "acceleration": {"x": True},
    "meta": {"disengagePredictions": {"brakeDisengageProbs": True, "steerOverrideProbs": True}},  # the confidence ball
    # Jetlink / big-model health for RiView Springbock badge (older APKs ignore unknown keys)
    "big": True, "modelExecutionTime": True, "frameDropPerc": True,
  },
  "carState": {
    "vEgo": True, "vEgoCluster": True, "vCruiseCluster": True, "aEgo": True,
    "steeringAngleDeg": True, "steeringRateDeg": True, "steeringTorque": True,
    "leftBlinker": True, "rightBlinker": True, "leftBlindspot": True, "rightBlindspot": True,
    "gasPressed": True, "brakePressed": True, "gearShifter": True, "cruiseState": {"enabled": True},
  },
  "selfdriveState": {
    "enabled": True, "engageable": True, "state": True, "personality": True,
    "alertText1": True, "alertText2": True, "alertSize": True, "alertStatus": True,
  },
  "controlsState": {
    # curvatures are 1e-4 to 1e-2 1/m: 3 places rounded a highway curve to nothing and steps the torque bar in jumps
    # of 0.001 1/m (0.9 m/s² at 30 m/s)
    "curvature": 6, "desiredCurvature": 6,
    "lateralControlState": {UNION: {"saturated": True}},
  },
  "radarState": {"leadOne": _LEAD, "leadTwo": _LEAD},
  "longitudinalPlan": {"allowThrottle": True},
  "deviceState": {
    "deviceType": True, "started": True, "cpuTempC": True, "memoryUsagePercent": True,
    "freeSpacePercent": True, "networkStrength": True, "powerDrawW": True,
  },
  "narrowRoadCameraState": {"sensor": True},
  "extrinsicsCalibration": {"rpyCalib": True, "wideFromDeviceEuler": True, "calStatus": True, "calPerc": True, "height": True},
  "longitudinalPlanSP": {
    "speedLimit": {
      "resolver": {
        "speedLimit": True, "speedLimitLast": True, "speedLimitOffset": True, "speedLimitValid": True,
        "speedLimitLastValid": True, "speedLimitFinalLast": True, "source": True,
      },
      "assist": {"state": True},
      # Non-intrusive pending speed-limit confirmation (SLF): state/confirm/target/keep for RiView
      "follow": {
        "state": True, "target": True, "keep": True, "counter": True, "confirm": True,
      },
    },
    # Nav-guided telemetry for RiView (older APKs ignore unknown JSON keys cleanly)
    "navGuided": {
      "enabled": True, "active": True, "vTarget": True, "aTarget": True,
      "awaitingConfirm": True, "aboutToFire": True,
      "maneuverDirection": True, "maneuverDistance": True, "targetSpeed": True,
      "preActionS": True, "turnAngleDeg": True, "maneuverKind": True, "geometryValid": True,
      "routeSource": True,  # rivian_google_maps | mapbox_fallback
      "blockReason": True,  # none|blindspot|road_edge|speed_high|driver_override|stale_nav
      "lanePrepActive": True,  # highway-exit / multi-lane / arterial turn-pocket prep window
      "launchArmed": True,  # standstill in Drive + active route, waiting for go-ahead
      "launchActive": True,  # capped creep ramp after stalk Resume / brief gas tap
    },
    "longitudinalPlanSource": True,
  },
  "liveMapDataSP": {"speedLimitAheadValid": True, "speedLimitAhead": True, "speedLimitAheadDistance": True, "roadName": True},
  "carControl": {"latActive": True, "longActive": True, "actuators": {"accel": True, "steeringAngleDeg": True}},
  "carOutput": {"actuatorsOutput": {"torque": True, "torqueOutputCan": True}},
  "selfdriveStateSP": {"mads": {"state": True, "enabled": True, "available": True}},
  "onroadEvents": {"name": True, "overrideLongitudinal": True, "overrideLateral": True},
  "driverMonitoringState": {
    "activePolicy": True, "isRHD": True, "visionPolicyState": {"faceDetected": True, "awarenessPercent": True, "pose": True},
  },
  # lane guard on the torque bar
  "carControlSP": {"laneGuard": {
    "enabled": True, "active": True, "pausedReason": True, "curvature": 6, "source": True,
    "leftLineGuarded": True, "rightLineGuarded": True, "leftEdgeGuarded": True, "rightEdgeGuarded": True,
    "leftGap": True, "rightGap": True,
  }},
  # torque bar: the road's roll, taken out of the estimated steering effort as the comma's own bar does
  "vehicleParameters": {"roll": 5},
  # Navigate: where the truck is, and navd's route and next turn
  "gpsLocationExternal": _GPS,
  "gpsLocation": _GPS,
  "navInstruction": {
    "maneuverPrimaryText": True, "maneuverSecondaryText": True, "maneuverDistance": True,
    "maneuverType": True, "maneuverModifier": True, "showFull": True,
    "distanceRemaining": True, "timeRemaining": True, "timeRemainingTypical": True, "speedLimit": True,
    "lanes": {"directions": True, "active": True, "activeDirection": True},
    "allManeuvers": {"distance": True, "type": True, "modifier": True},
  },
  # list-of-track schema for RiView AR; cereal source is radarTracks.points (see slim_live_tracks)
  "liveTracks": _LIVE_TRACK,
}

# messages per second. modelV2 drives the redraw and is sent whole-rate, anything unlisted gets 20 Hz
OPVIEW_RATES_HZ: dict[str, float] = {
  "carState": 20., "selfdriveState": 20., "controlsState": 20., "radarState": 20., "carOutput": 20.,
  "carControl": 10., "driverMonitoringState": 10., "selfdriveStateSP": 10., "onroadEvents": 10.,
  "longitudinalPlan": 5., "longitudinalPlanSP": 5.,
  "liveMapDataSP": 2., "deviceState": 2., "extrinsicsCalibration": 2.,
  "narrowRoadCameraState": 1.,
  "carControlSP": 10., "vehicleParameters": 10., "gpsLocationExternal": 5., "gpsLocation": 5., "navInstruction": 2.,
  "navRoute": 5.,  # navd sends it when it changes and every 10 s, all of them go through
  "jetlink": JETLINK_RATE_HZ,  # synthetic Springbock / Chronos health for RiView
  "jetlinkDetections": JETLINK_DETECTIONS_RATE_HZ,  # optional Jetlink UDP sidecar detections for RiView AR
  "liveTracks": 10.0,  # RiView wire name; cereal service is radarTracks
  "radarTracks": 10.0,  # same rate when subscribed under the cereal name
}


def min_gap_s(service: str) -> float:
  # 0.9 of the period: the send loop wakes every ~10 ms, a full period would land under the rate
  return 0. if service == "modelV2" else 0.9 / OPVIEW_RATES_HZ.get(service, 20.)


def _plain(value: Any, places: int = 3) -> Any:
  # a capnp value as JSON-ready Python, floats rounded to the millimetre / thousandth (or to `places`)
  if isinstance(value, float):
    return round(value, places) if math.isfinite(value) else value
  if isinstance(value, capnp._DynamicStructReader):
    value = value.to_dict()
  if isinstance(value, dict):
    return {k: _plain(v, places) for k, v in value.items()}
  if isinstance(value, (list, capnp._DynamicListReader)):
    return [_plain(v, places) for v in value]
  if isinstance(value, bytes):
    return value.decode(errors="replace")
  return value if isinstance(value, (bool, int, str)) or value is None else str(value)  # str: enums


def pick(reader: Any, spec: dict) -> Any:
  if isinstance(reader, capnp._DynamicListReader):
    return [pick(item, spec) for item in reader]
  if UNION in spec:
    member = str(reader.which())
    return {member: pick(getattr(reader, member), spec[UNION])}
  return {key: _leaf(getattr(reader, key), sub) if not isinstance(sub, dict) else pick(getattr(reader, key), sub)
          for key, sub in spec.items()}


def _leaf(value: Any, sub: Any) -> Any:
  return _plain(value) if sub is True else _plain(value, sub)


def slim_nav_route(msg: Any) -> dict:
  # [[lat, lon], ...] to the metre, thinned evenly to NAV_ROUTE_MAX_POINTS keeping both ends; [] when there is no route
  coords = [(c.latitude, c.longitude) for c in msg.coordinates]
  if len(coords) > NAV_ROUTE_MAX_POINTS:
    step = (len(coords) - 1) / (NAV_ROUTE_MAX_POINTS - 1)
    coords = [coords[round(i * step)] for i in range(NAV_ROUTE_MAX_POINTS)]
  return {"coordinates": [[round(lat, 5), round(lon, 5)] for lat, lon in coords]}


def _safe_float(value: Any, default: float = 0.0) -> float:
  try:
    v = float(value)
  except (TypeError, ValueError):
    return default
  return v if math.isfinite(v) else default


def _live_tracks_source(msg: Any) -> Any:
  """Normalize radarTracks / liveTracks inputs to an iterable of track-like objects."""
  if msg is None:
    return ()
  if isinstance(msg, dict):
    points = msg.get("points", msg.get("liveTracks", ()))
    return points if points is not None else ()
  # Car.RadarData (cereal radarTracks)
  points = getattr(msg, "points", None)
  if points is not None and not isinstance(msg, (list, tuple, capnp._DynamicListReader)):
    return points
  if isinstance(msg, (list, tuple, capnp._DynamicListReader)):
    return msg
  return ()


def _slim_one_live_track(pt: Any) -> dict[str, Any] | None:
  """One RadarPoint / mock → JSON-ready track; skip unusable entries."""
  try:
    if isinstance(pt, dict):
      track_id = pt.get("trackId", 0)
      d_rel = pt.get("dRel", 0.0)
      y_rel = pt.get("yRel", 0.0)
      v_rel = pt.get("vRel", 0.0)
    else:
      track_id = getattr(pt, "trackId", 0)
      d_rel = getattr(pt, "dRel", 0.0)
      y_rel = getattr(pt, "yRel", 0.0)
      v_rel = getattr(pt, "vRel", 0.0)
  except Exception:
    return None
  try:
    tid = int(track_id)
  except (TypeError, ValueError):
    tid = 0
  return {
    "trackId": tid,
    "dRel": round(_safe_float(d_rel), 3),
    "yRel": round(_safe_float(y_rel), 3),
    "vRel": round(_safe_float(v_rel), 3),
  }


def slim_live_tracks(msg: Any) -> list[dict[str, Any]]:
  """Slim cereal radarTracks (or a bare track list) to at most LIVE_TRACKS_MAX closest tracks.

  Sorted by abs(dRel) ascending so near-field vehicles win when capping. Empty / malformed → [].
  Non-finite floats become 0.0. Accepts capnp readers, plain lists, and dict mocks.
  """
  tracks: list[dict[str, Any]] = []
  try:
    source = _live_tracks_source(msg)
  except Exception:
    return []
  try:
    for pt in source:
      track = _slim_one_live_track(pt)
      if track is not None:
        tracks.append(track)
  except TypeError:
    return []
  tracks.sort(key=lambda t: abs(t["dRel"]))
  return tracks[:LIVE_TRACKS_MAX]


def _bundle_display_name(bundle: Any) -> str | None:
  """Best-effort ModelManager bundle display/internal name from a dict or cereal reader."""
  if bundle is None:
    return None
  try:
    if isinstance(bundle, dict):
      name = bundle.get("displayName") or bundle.get("internalName") or bundle.get("display_name")
    else:
      name = getattr(bundle, "displayName", None) or getattr(bundle, "internalName", None)
    if isinstance(name, str) and name.strip():
      return name.strip()
  except Exception:
    return None
  return None


def _hex_digest(value: Any, *, min_len: int = 8) -> str | None:
  """Normalize a hex digest string; None when missing / not hex-like."""
  if not isinstance(value, str):
    return None
  s = value.strip().lower()
  if len(s) < min_len:
    return None
  # Allow short prefixes (planSha8) and full sha256
  if any(c not in "0123456789abcdef" for c in s):
    return None
  return s


def _bundle_onnx_sha256(bundle: Any) -> str | None:
  """ONNX / artifact sha256 from a ModelManager bundle dict (or None)."""
  if not isinstance(bundle, dict):
    return None
  for key in ("onnx_sha256", "onnxSha256", "sha256"):
    digest = _hex_digest(bundle.get(key), min_len=16)
    if digest is not None:
      return digest
  # Artifact download digests (supercombo / chunked)
  try:
    for model in bundle.get("models") or []:
      if not isinstance(model, dict):
        continue
      artifact = model.get("artifact") or {}
      if not isinstance(artifact, dict):
        continue
      uri = artifact.get("downloadUri") or artifact.get("download_uri") or {}
      if isinstance(uri, dict):
        digest = _hex_digest(uri.get("sha256"), min_len=16)
        if digest is not None:
          return digest
  except Exception:
    return None
  return None


def _bundle_slot(bundle: Any) -> str | None:
  """Best-effort slot / ref / index label from an ActiveBundle dict."""
  if not isinstance(bundle, dict):
    return None
  for key in ("slot", "ref", "internalName", "internal_name", "short_name", "shortName"):
    value = bundle.get(key)
    if isinstance(value, str) and value.strip():
      return value.strip()
  index = bundle.get("index")
  if isinstance(index, int) and index >= 0:
    return str(index)
  return None


def jetlink_model_identity(spec: Any = None, bundle: Any = None) -> dict[str, str]:
  """Extract onnx / plan / slot identity from JetlinkSpec + ActiveBundleChestnut.

  Params-only, no file I/O. Missing pieces are omitted (empty dict keys stay out).
  JetlinkSpec.sha256 is the ONNX identity the Jetson built; plan hash is only
  included when the spec/bundle already carries one (RiView falls back cleanly).
  """
  out: dict[str, str] = {}
  spec_d = spec if isinstance(spec, dict) else {}
  bundle_d = bundle if isinstance(bundle, dict) else {}

  onnx = (
    _hex_digest(spec_d.get("sha256"), min_len=16)
    or _hex_digest(spec_d.get("onnxSha256") or spec_d.get("onnx_sha256"), min_len=16)
    or _bundle_onnx_sha256(bundle_d)
  )
  if onnx is not None:
    out["onnxSha256"] = onnx
    out["onnx_sha256"] = onnx

  plan = (
    _hex_digest(spec_d.get("planSha") or spec_d.get("plan_sha") or spec_d.get("planSha256")
                or spec_d.get("plan_sha256") or spec_d.get("engineSha") or spec_d.get("engine_sha"), min_len=8)
    or _hex_digest(bundle_d.get("planSha") or bundle_d.get("plan_sha") or bundle_d.get("planSha256")
                   or bundle_d.get("plan_sha256"), min_len=8)
  )
  if plan is not None:
    plan8 = plan[:8]
    out["planSha8"] = plan8
    out["plan_sha8"] = plan8
    out["planSha"] = plan
    out["plan_sha"] = plan

  slot = None
  for raw in (spec_d.get("slot"), bundle_d.get("slot"), _bundle_slot(bundle_d)):
    if isinstance(raw, str) and raw.strip():
      slot = raw.strip()
      break
    if isinstance(raw, int) and raw >= 0:
      slot = str(raw)
      break
  if slot:
    out["slot"] = slot

  return out


def jetlink_telemetry(model_msg: Any = None, *,
                      big_model_name: str | None = None,
                      fallback_model_name: str | None = None,
                      link_on: bool | None = None,
                      model_identity: dict[str, str] | None = None) -> dict[str, Any]:
  """Build a RiView `jetlink` health object from modelV2 (+ optional ModelManager names).

  Fail-safe: missing model / absent fields → Chronos-style fallback defaults.
  Older RiView APKs ignore unknown JSON keys; this object is additive only.
  Optional model_identity may include onnxSha256 / planSha8 / slot (and aliases).
  """
  big = False
  frame_s = 0.0
  drops = 0.0
  if model_msg is not None:
    try:
      big = bool(getattr(model_msg, "big", False))
    except Exception:
      big = False
    try:
      frame_s = _safe_float(getattr(model_msg, "modelExecutionTime", 0.0))
    except Exception:
      frame_s = 0.0
    try:
      drops = _safe_float(getattr(model_msg, "frameDropPerc", 0.0))
    except Exception:
      drops = 0.0

  # link_on None → infer from big (Jetlink host publishing the big model)
  jetlink_live = bool(link_on) if link_on is not None else big
  big_active = bool(big and jetlink_live)
  fallback_active = not big_active

  if big_active:
    model_name = (big_model_name or "").strip() or JETLINK_BIG_MODEL_DEFAULT
    # Short badge label: "Springbock Model" → "Springbock"
    if model_name.lower().endswith(" model"):
      model_name = model_name[: -len(" model")].strip() or JETLINK_BIG_MODEL_DEFAULT
    transport = JETLINK_TRANSPORT_USB3
  else:
    model_name = (fallback_model_name or "").strip() or JETLINK_FALLBACK_MODEL_DEFAULT
    transport = ""

  out: dict[str, Any] = {
    "bigActive": big_active,
    "fallbackActive": fallback_active,
    "modelName": model_name,
    "frameTimeMs": round(max(frame_s, 0.0) * 1000.0, 1),
    "drops": round(max(drops, 0.0), 2),
    "transport": transport,
  }

  # Additive identity for RiView HUD / flagged moments (omit when unknown)
  if big_active and isinstance(model_identity, dict):
    for key in ("onnxSha256", "onnx_sha256", "planSha8", "plan_sha8", "planSha", "plan_sha", "slot",
                "activeModelTag", "activeModel"):
      value = model_identity.get(key)
      if isinstance(value, str) and value.strip():
        out[key] = value.strip()

  return out


def slim(service: str, msg: Any) -> Any:
  if service == "navRoute":
    return slim_nav_route(msg)
  if service == "jetlink":
    # Synthetic message already a plain dict from jetlink_telemetry()
    return msg if isinstance(msg, dict) else jetlink_telemetry(msg)
  if service in ("liveTracks", "radarTracks"):
    return slim_live_tracks(msg)
  if service == "jetlinkDetections":
    # Synthetic UDP sidecar payload already a plain dict
    return msg if isinstance(msg, dict) else {}
  spec = OPVIEW_FIELDS.get(service)
  return _plain(msg) if spec is None else pick(msg, spec)
