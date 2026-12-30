import math

from openpilot.system.webrtc.opview_nav import (
  nav_destination,
  nav_destination_waypoints,
  set_nav_destination,
  set_nav_destination_message,
)


class FakeParams:
  def __init__(self, values=None):
    self.values = dict(values or {})

  def get(self, key):
    return self.values.get(key)

  def put(self, key, value, block=False):
    self.values[key] = value

  def remove(self, key):
    self.values.pop(key, None)


def test_sets_and_clears_the_destination():
  p = FakeParams()
  assert set_nav_destination(p, {"latitude": 32.7766649, "longitude": -96.7969883}) is None
  assert p.values["NavDestination"] == {"latitude": 32.7766649, "longitude": -96.7969883}
  assert nav_destination(p) == {"latitude": 32.7766649, "longitude": -96.7969883}
  assert set_nav_destination(p, {"latitude": 33, "longitude": -97}) is None  # whole degrees are numbers too
  assert p.values["NavDestination"] == {"latitude": 33.0, "longitude": -97.0}
  assert set_nav_destination(p, None) is None
  assert "NavDestination" not in p.values and nav_destination(p) is None
  assert "NavDestinationWaypoints" not in p.values


def test_refuses_anything_else():
  for bad in ("32,-96", [32, -96], {"latitude": 32}, {"latitude": "32", "longitude": "-96"},
              {"latitude": True, "longitude": False}, {"latitude": math.nan, "longitude": 0},
              {"latitude": math.inf, "longitude": 0}, {"latitude": 91, "longitude": 0}, {"latitude": 0, "longitude": -181}):
    p = FakeParams({"NavDestination": {"latitude": 1.0, "longitude": 2.0}})
    assert set_nav_destination(p, bad) is not None, bad
    assert p.values["NavDestination"] == {"latitude": 1.0, "longitude": 2.0}, bad  # the old one stays


def test_reads_back_only_a_well_formed_destination():
  assert nav_destination(FakeParams({"NavDestination": {"latitude": 1, "longitude": 2, "place_name": "x"}})) == \
    {"latitude": 1.0, "longitude": 2.0}
  assert nav_destination(FakeParams({"NavDestination": "junk"})) is None
  assert nav_destination(FakeParams({"NavDestination": {"latitude": 1}})) is None


def test_set_nav_destination_message_writes_params_schema():
  p = FakeParams()
  msg = {
    "type": "setNavDestination",
    "lat": 32.7767,
    "lon": -96.7970,
    "name": "Home",
    "address": "123 Main St",
    "waypoints": [
      {"lat": 32.78, "lon": -96.80, "name": "Via park"},
      {"lat": 32.79, "lon": -96.81},
    ],
  }
  assert set_nav_destination_message(p, msg) is None
  dest = p.values["NavDestination"]
  assert dest["latitude"] == 32.7767
  assert dest["longitude"] == -96.7970
  assert dest["place_name"] == "Home, 123 Main St"
  # Classic openpilot schema: [[lon, lat], ...]
  assert p.values["NavDestinationWaypoints"] == [[-96.80, 32.78], [-96.81, 32.79]]
  assert nav_destination_waypoints(p) == [[-96.80, 32.78], [-96.81, 32.79]]


def test_set_nav_destination_message_name_only_place():
  p = FakeParams()
  assert set_nav_destination_message(p, {"lat": 1.0, "lon": 2.0, "name": "Cabin"}) is None
  assert p.values["NavDestination"]["place_name"] == "Cabin"
  assert "NavDestinationWaypoints" not in p.values


def test_set_nav_destination_message_clear():
  p = FakeParams({
    "NavDestination": {"latitude": 1.0, "longitude": 2.0},
    "NavDestinationWaypoints": [[3.0, 4.0]],
  })
  assert set_nav_destination_message(p, {"lat": None, "lon": None}) is None
  assert "NavDestination" not in p.values
  assert "NavDestinationWaypoints" not in p.values

  p = FakeParams({"NavDestination": {"latitude": 1.0, "longitude": 2.0}})
  assert set_nav_destination_message(p, {"clear": True}) is None
  assert "NavDestination" not in p.values

  p = FakeParams({"NavDestination": {"latitude": 1.0, "longitude": 2.0}})
  assert set_nav_destination_message(p, None) is None
  assert "NavDestination" not in p.values


def test_set_nav_destination_message_rejects_malformed():
  good = {"NavDestination": {"latitude": 1.0, "longitude": 2.0}}
  cases = [
    {"lat": 1.0, "lon": 2.0},  # missing name
    {"lat": 1.0, "lon": 2.0, "name": 123},
    {"lat": 91.0, "lon": 0.0, "name": "x"},
    {"lat": 0.0, "lon": -181.0, "name": "x"},
    {"lat": math.nan, "lon": 0.0, "name": "x"},
    {"lat": 0.0, "lon": 0.0, "name": "x", "address": 5},
    {"lat": 0.0, "lon": 0.0, "name": "x", "waypoints": "nope"},
    {"lat": 0.0, "lon": 0.0, "name": "x", "waypoints": [{"lat": 91, "lon": 0}]},
    {"lat": 0.0, "lon": 0.0, "name": "x", "waypoints": [{"lat": 1}]},
    {"lat": 0.0, "lon": 0.0, "name": "x", "waypoints": [{"lat": 1, "lon": 2}] * 25},
    {"name": "only name"},  # missing coords
  ]
  for bad in cases:
    p = FakeParams(good)
    err = set_nav_destination_message(p, bad)
    assert err is not None, bad
    assert p.values["NavDestination"] == good["NavDestination"], bad


def test_legacy_set_clears_waypoints():
  p = FakeParams({"NavDestinationWaypoints": [[1.0, 2.0]]})
  assert set_nav_destination(p, {"latitude": 3.0, "longitude": 4.0}) is None
  assert "NavDestinationWaypoints" not in p.values
