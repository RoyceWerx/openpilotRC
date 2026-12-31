import json

from openpilot.cereal import log
from openpilot.system.webrtc import opview_slim


def _reader(service, build):
  ev = log.Event.new_message()
  build(ev.init(service))
  return getattr(ev.as_reader(), service)


def test_every_listed_field_exists():
  # a typo or a schema change must fail here, not leave the app without a readout
  for service in opview_slim.OPVIEW_FIELDS:
    ev = log.Event.new_message()
    if service == "liveTracks":
      # cereal renamed liveTracks → radarTracks (Car.RadarData.points); slim still under liveTracks
      rt = ev.init("radarTracks")
      rt.init("points", 1)
      json.dumps(opview_slim.slim("liveTracks", getattr(ev.as_reader(), "radarTracks")))
      continue
    ev.init(service, 1) if service == "onroadEvents" else ev.init(service)
    json.dumps(opview_slim.slim(service, getattr(ev.as_reader(), service)))


def test_keeps_only_listed_fields_and_rounds():
  def build(cs):
    cs.vEgo = 17.123456789
    cs.gearShifter = "drive"
    cs.cruiseState.enabled = True
    cs.steeringPressed = True  # not read by opview
  out = opview_slim.slim("carState", _reader("carState", build))
  assert out["vEgo"] == 17.123 and out["gearShifter"] == "drive" and out["cruiseState"] == {"enabled": True}
  assert "steeringPressed" not in out


def test_torque_bar_inputs_keep_their_precision():
  def build(cs):
    cs.curvature = 0.000351234
    cs.desiredCurvature = -0.000412345
    cs.lateralControlState.init("angleState")
  out = opview_slim.slim("controlsState", _reader("controlsState", build))
  # 3 places would make both 0
  assert out["curvature"] == 0.000351 and out["desiredCurvature"] == -0.000412
  out = opview_slim.slim("vehicleParameters", _reader("vehicleParameters", lambda vp: setattr(vp, "roll", 0.0261799)))
  assert out == {"roll": 0.02618}


def test_union_lists_and_model():
  out = opview_slim.slim("controlsState", _reader("controlsState", lambda cs: cs.lateralControlState.init("torqueState")))
  assert out["lateralControlState"] == {"torqueState": {"saturated": False}}
  ev = log.Event.new_message()
  ev.init("onroadEvents", 1)[0].overrideLongitudinal = True
  assert opview_slim.slim("onroadEvents", ev.as_reader().onroadEvents)[0]["overrideLongitudinal"] is True

  def build(m):
    m.position.x = [1.23456]
    m.init("laneLines", 1)[0].y = [0.98765]
  out = opview_slim.slim("modelV2", _reader("modelV2", build))
  assert out["position"]["x"] == [1.235] and out["laneLines"][0]["y"] == [0.988]


def test_unlisted_service_sent_whole_and_rates():
  out = opview_slim.slim("lateralDelay", _reader("lateralDelay", lambda d: setattr(d, "lateralDelay", 0.123456789)))
  assert out["lateralDelay"] == 0.123
  assert opview_slim.min_gap_s("modelV2") == 0.
  assert opview_slim.min_gap_s("longitudinalPlan") > opview_slim.min_gap_s("carState") == 0.9 / 20.


def test_gps_keeps_position_to_the_centimetre():
  def build(g):
    g.latitude, g.longitude, g.bearingDeg, g.hasFix = 32.776664912, -96.796988334, 271.23456, True
    g.altitude = 150.0  # not read by opview
  out = opview_slim.slim("gpsLocationExternal", _reader("gpsLocationExternal", build))
  assert out["latitude"] == 32.7766649 and out["longitude"] == -96.7969883
  assert out["bearingDeg"] == 271.235 and out["hasFix"] is True and "altitude" not in out


def test_lane_guard_state():
  def build(cc):
    lg = cc.laneGuard
    lg.enabled = lg.active = lg.leftLineGuarded = True
    lg.curvature = 0.000412345
    lg.source = "laneLine"
    lg.pausedReason = "none"
    lg.leftGap = 0.123456
  out = opview_slim.slim("carControlSP", _reader("carControlSP", build))
  assert set(out) == {"laneGuard"}  # no leads or params
  lg = out["laneGuard"]
  assert lg["curvature"] == 0.000412 and lg["source"] == "laneLine" and lg["pausedReason"] == "none"
  assert lg["leftLineGuarded"] is True and lg["rightEdgeGuarded"] is False and lg["leftGap"] == 0.123
  json.dumps(out)


def test_speed_limit_follow_confirm_telemetry():
  # Non-intrusive pending SLF confirm hook for RiView (state/confirm/target/keep)
  def build(plan):
    follow = plan.speedLimit.follow
    follow.state = "pending"
    follow.target = 20.1168  # ~45 mph
    follow.keep = 15.6464   # ~35 mph
    follow.counter = 3
    follow.confirm = True
  out = opview_slim.slim("longitudinalPlanSP", _reader("longitudinalPlanSP", build))
  follow = out["speedLimit"]["follow"]
  assert follow["state"] == "pending"
  assert follow["confirm"] is True
  assert follow["counter"] == 3
  assert follow["target"] == 20.117 and follow["keep"] == 15.646
  assert "assist" in out["speedLimit"] and "resolver" in out["speedLimit"]
  json.dumps(out)


def test_nav_route_is_thinned_and_keeps_its_ends():
  n = 5000
  def build(r):
    coords = r.init("coordinates", n)
    for i, c in enumerate(coords):
      c.latitude, c.longitude = 32.0 + i * 1e-4, -97.0 - i * 1e-4
  out = opview_slim.slim("navRoute", _reader("navRoute", build))
  pts = out["coordinates"]
  assert len(pts) == opview_slim.NAV_ROUTE_MAX_POINTS
  assert pts[0] == [32.0, -97.0] and pts[-1] == [round(32.0 + (n - 1) * 1e-4, 5), round(-97.0 - (n - 1) * 1e-4, 5)]
  assert len(json.dumps(out)) < 60_000
  assert opview_slim.slim("navRoute", _reader("navRoute", lambda r: r.init("coordinates", 3)))["coordinates"] == [[0.0, 0.0]] * 3
  assert opview_slim.slim("navRoute", _reader("navRoute", lambda r: None)) == {"coordinates": []}


def test_nav_instruction():
  def build(ni):
    ni.maneuverPrimaryText = "Main St"
    ni.maneuverDistance = 152.4567
    ni.maneuverType = "turn"
    ni.maneuverModifier = "left"
    m = ni.init("allManeuvers", 1)[0]
    m.distance, m.type, m.modifier = 152.4567, "turn", "left"
  out = opview_slim.slim("navInstruction", _reader("navInstruction", build))
  assert out["maneuverPrimaryText"] == "Main St" and out["maneuverDistance"] == 152.457
  assert out["allManeuvers"] == [{"distance": 152.457, "type": "turn", "modifier": "left"}]


def test_model_v2_includes_jetlink_health_fields():
  def build(m):
    m.big = True
    m.modelExecutionTime = 0.0214
    m.frameDropPerc = 1.25
    m.position.x = [1.0]
  out = opview_slim.slim("modelV2", _reader("modelV2", build))
  assert out["big"] is True
  assert out["modelExecutionTime"] == 0.021
  assert out["frameDropPerc"] == 1.25
  # Legacy fields still present — older APKs keep working
  assert "position" in out


def test_jetlink_telemetry_big_active_springbock():
  class FakeModel:
    big = True
    modelExecutionTime = 0.02137
    frameDropPerc = 0.5

  out = opview_slim.jetlink_telemetry(
    FakeModel(),
    big_model_name="Springbock Model",
    fallback_model_name="Chronos",
    link_on=True,
  )
  assert out["bigActive"] is True
  assert out["fallbackActive"] is False
  assert out["modelName"] == "Springbock"
  assert out["transport"] == "usb3"
  assert out["frameTimeMs"] == 21.4
  assert out["drops"] == 0.5
  import json
  json.dumps(out)


def test_jetlink_telemetry_chronos_fallback():
  class FakeModel:
    big = False
    modelExecutionTime = 0.012
    frameDropPerc = 0.0

  out = opview_slim.jetlink_telemetry(
    FakeModel(),
    big_model_name="Springbock Model",
    fallback_model_name="Chronos",
    link_on=True,
  )
  assert out["bigActive"] is False
  assert out["fallbackActive"] is True
  assert out["modelName"] == "Chronos"
  assert out["transport"] == ""
  assert out["frameTimeMs"] == 12.0


def test_jetlink_telemetry_missing_model_safe_defaults():
  out = opview_slim.jetlink_telemetry(None, link_on=False)
  assert out["bigActive"] is False
  assert out["fallbackActive"] is True
  assert out["modelName"] == opview_slim.JETLINK_FALLBACK_MODEL_DEFAULT
  assert out["frameTimeMs"] == 0.0
  assert out["drops"] == 0.0
  assert out["transport"] == ""
  # Identity fields stay absent when unknown (older APKs ignore extras)
  assert "onnxSha256" not in out
  assert "planSha8" not in out
  assert "slot" not in out
  # Backward-compatible: dropping any new key still serializes
  slim_old = {k: v for k, v in out.items() if k not in ("transport", "drops")}
  import json
  json.dumps(slim_old)


def test_jetlink_model_identity_from_spec_and_bundle():
  onnx = "2089c5c2" + "ab" * 28  # 64 hex chars
  plan = "5fb58202" + "cd" * 28
  identity = opview_slim.jetlink_model_identity(
    {"sha256": onnx, "ready": True, "planSha": plan, "slot": "a"},
    {"displayName": "Springbock LoRA v7", "ref": "lora-v7", "onnx_sha256": "deadbeef" * 8},
  )
  assert identity["onnxSha256"] == onnx.lower()
  assert identity["onnx_sha256"] == onnx.lower()
  assert identity["planSha8"] == plan.lower()[:8]
  assert identity["plan_sha8"] == "5fb58202"
  assert identity["planSha"] == plan.lower()
  assert identity["slot"] == "a"

  # Bundle fills onnx + slot when JetlinkSpec is empty
  from_bundle = opview_slim.jetlink_model_identity(
    None,
    {
      "displayName": "Springbock LoRA v7",
      "ref": "lora-v7",
      "models": [{"artifact": {"downloadUri": {"sha256": onnx}}}],
    },
  )
  assert from_bundle["onnxSha256"] == onnx.lower()
  assert from_bundle["slot"] == "lora-v7"
  assert "planSha8" not in from_bundle


def test_jetlink_telemetry_includes_hash_and_slot_when_big_active():
  class FakeModel:
    big = True
    modelExecutionTime = 0.021
    frameDropPerc = 0.0

  onnx = "2089c5c2" + "11" * 28
  plan = "5fb58202abcdef"
  identity = {
    "onnxSha256": onnx,
    "onnx_sha256": onnx,
    "planSha8": plan[:8],
    "plan_sha8": plan[:8],
    "planSha": plan,
    "plan_sha": plan,
    "slot": "lora-v7",
    "activeModelTag": "Springbock LoRA v7",
  }
  out = opview_slim.jetlink_telemetry(
    FakeModel(),
    big_model_name="Springbock Model",
    link_on=True,
    model_identity=identity,
  )
  assert out["bigActive"] is True
  assert out["modelName"] == "Springbock"
  assert out["onnxSha256"] == onnx
  assert out["planSha8"] == "5fb58202"
  assert out["slot"] == "lora-v7"
  assert out["activeModelTag"] == "Springbock LoRA v7"
  # Existing fields preserved
  assert set(out) >= {"bigActive", "fallbackActive", "modelName", "frameTimeMs", "drops", "transport"}
  json.dumps(out)


def test_jetlink_telemetry_omits_identity_on_fallback():
  class FakeModel:
    big = False
    modelExecutionTime = 0.01
    frameDropPerc = 0.0

  out = opview_slim.jetlink_telemetry(
    FakeModel(),
    link_on=True,
    model_identity={"onnxSha256": "a" * 64, "slot": "lora-v7"},
  )
  assert out["fallbackActive"] is True
  assert "onnxSha256" not in out
  assert "slot" not in out


def test_jetlink_slim_service_passthrough():
  data = opview_slim.jetlink_telemetry(None)
  assert opview_slim.slim("jetlink", data) == data
  assert opview_slim.min_gap_s("jetlink") > 0.


def _radar_tracks(points):
  """Build a cereal radarTracks reader from [(trackId, dRel, yRel, vRel), ...]."""
  def build(rt):
    pts = rt.init("points", len(points))
    for i, (tid, d, y, v) in enumerate(points):
      pts[i].trackId = tid
      pts[i].dRel = d
      pts[i].yRel = y
      pts[i].vRel = v
  return _reader("radarTracks", build)


def test_live_tracks_rate_and_fields():
  assert opview_slim.OPVIEW_RATES_HZ["liveTracks"] == 10.0
  assert opview_slim.OPVIEW_RATES_HZ["radarTracks"] == 10.0
  assert opview_slim.OPVIEW_RATES_HZ["jetlinkDetections"] == 5.0
  assert set(opview_slim.OPVIEW_FIELDS["liveTracks"]) == {"trackId", "dRel", "yRel", "vRel"}
  assert opview_slim.LIVE_TRACKS_MAX == 24
  assert 0. < opview_slim.min_gap_s("liveTracks") <= 0.9 / 10.


def test_live_tracks_slim_from_radar_tracks_rounds_and_fields():
  out = opview_slim.slim("liveTracks", _radar_tracks([
    (7, 12.34567, -0.51234, -2.1004),
  ]))
  assert out == [{"trackId": 7, "dRel": 12.346, "yRel": -0.512, "vRel": -2.1}]
  # cereal name aliases to the same slim path
  assert opview_slim.slim("radarTracks", _radar_tracks([(1, 5.0, 0.0, 0.0)])) == [
    {"trackId": 1, "dRel": 5.0, "yRel": 0.0, "vRel": 0.0},
  ]
  json.dumps(out)


def test_live_tracks_empty_and_mocks():
  assert opview_slim.slim("liveTracks", _radar_tracks([])) == []
  assert opview_slim.slim("liveTracks", None) == []
  assert opview_slim.slim("liveTracks", {"points": []}) == []
  assert opview_slim.slim("liveTracks", []) == []
  # plain Python list / dict mocks (no capnp)
  mocks = [
    {"trackId": 2, "dRel": 8.9999, "yRel": 1.1111, "vRel": float("nan")},
    {"trackId": 3, "dRel": float("inf"), "yRel": -0.5, "vRel": 1.0},
  ]
  out = opview_slim.slim("liveTracks", mocks)
  assert out[0]["trackId"] == 3 and out[0]["dRel"] == 0.0  # non-finite → 0, sorted by abs(dRel)
  assert out[1]["vRel"] == 0.0 and out[1]["dRel"] == 9.0


def test_live_tracks_caps_to_closest_by_abs_drel():
  n = opview_slim.LIVE_TRACKS_MAX + 10
  pts = [(i, float(100 - i), 0.1 * i, -0.5) for i in range(n)]  # larger i → smaller dRel
  out = opview_slim.slim("liveTracks", _radar_tracks(pts))
  assert len(out) == opview_slim.LIVE_TRACKS_MAX
  # closest first by abs(dRel)
  assert [t["dRel"] for t in out] == sorted(t["dRel"] for t in out)
  kept_ids = {t["trackId"] for t in out}
  # the LIVE_TRACKS_MAX closest (largest trackIds here) survive; farthest are dropped
  assert kept_ids == set(range(n - opview_slim.LIVE_TRACKS_MAX, n))
  assert out[0]["trackId"] == n - 1  # smallest dRel
  assert len(json.dumps(out)) < 8_000


def test_live_tracks_capnp_list_reader_points():
  # Direct DynamicListReader of points (via radarTracks.points)
  msg = _radar_tracks([(9, 3.3333, -1.25, 0.001)])
  out = opview_slim.slim_live_tracks(msg.points)
  assert out == [{"trackId": 9, "dRel": 3.333, "yRel": -1.25, "vRel": 0.001}]
  assert isinstance(msg.points, __import__("capnp")._DynamicListReader)
