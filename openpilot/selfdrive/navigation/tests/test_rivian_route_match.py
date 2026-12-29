"""Unit tests for Rivian Google Maps polyline handoff and via-waypoint sampling.

navd RouteEngine integration lives in test_navigation.py (needs cereal / libparams).
"""

from __future__ import annotations

import json
import os

import pytest

from openpilot.selfdrive.navigation import rivian_route_match as rm
from openpilot.selfdrive.navigation.rivian_feed import DestinationWriter, TripTracker, decode_trip_info
from openpilot.selfdrive.navigation.rivian_vehicle import decode_polyline
from openpilot.selfdrive.navigation.tests.test_rivian import (
  NOW, FakeParams, feed, place, trip_info, trip_progress, TRIP_INFO, TRIP_PROGRESS,
)

# Google's documented example polyline
GOOGLE_POLY = "_p~iF~ps|U_ulLnnqC_mqNvxq`@"


def _straight_points(n: int, spacing_m: float = 1000.0) -> list[tuple[float, float]]:
  """Northbound [(lat, lon), ...] spaced by spacing_m meters along the prime meridian."""
  step = spacing_m / 111320.0
  return [(i * step, 0.0) for i in range(n)]


def _encode_latlon(points: list[tuple[float, float]]) -> str:
  """Minimal Google polyline encoder for test fixtures."""
  result = []
  prev_lat = prev_lon = 0

  def _write(value: int) -> None:
    value = ~(value << 1) if value < 0 else (value << 1)
    while value >= 0x20:
      result.append(chr((0x20 | (value & 0x1F)) + 63))
      value >>= 5
    result.append(chr(value + 63))

  for lat, lon in points:
    ilat, ilon = round(lat * 1e5), round(lon * 1e5)
    _write(ilat - prev_lat)
    _write(ilon - prev_lon)
    prev_lat, prev_lon = ilat, ilon
  return "".join(result)


# ---- extraction / hashing / destination match / cleanup ----

def test_decode_trip_info_extracts_polyline_and_legs():
  raw = trip_info(place(45.5, -122.6), polyline=GOOGLE_POLY, legs=[GOOGLE_POLY, "_p~iF~ps|U"])
  d = decode_trip_info(raw)
  assert d["polyline"] == GOOGLE_POLY
  assert len(d["legs"]) == 2
  assert d["legs"][0]["polyline"] == GOOGLE_POLY


def test_trip_tracker_active_polyline_prefers_leg():
  t = TripTracker()
  feed(t, TRIP_INFO, trip_info(
    place(1.0, 1.0, "A"), place(2.0, 2.0, "B"),
    polyline="TRIPOUTLINE", legs=["LEG0", "LEG1"],
  ))
  assert t.active_polyline() == "LEG0"
  feed(t, TRIP_PROGRESS, trip_progress(1))
  assert t.active_polyline() == "LEG1"


def test_trip_tracker_falls_back_to_trip_outline():
  t = TripTracker()
  feed(t, TRIP_INFO, trip_info(place(45.5, -122.6), polyline=GOOGLE_POLY))
  assert t.active_polyline() == GOOGLE_POLY


def test_trip_cancel_clears_polyline_and_handoff(tmp_path):
  t, p = TripTracker(), FakeParams()
  route_file = str(tmp_path / "rivian_nav_route.json")
  w = DestinationWriter(p, route_file=route_file, clock=lambda: NOW)
  feed(t, TRIP_INFO, trip_info(place(45.5, -122.6), polyline=GOOGLE_POLY))
  assert "set the destination" in w.apply(t.target(), polyline=t.active_polyline())
  assert os.path.exists(route_file)
  data = json.loads(open(route_file).read())
  assert data["hash"] == rm.polyline_hash(GOOGLE_POLY)
  assert data["destination"]["latitude"] == pytest.approx(45.5)

  feed(t, TRIP_INFO, b"", ts=NOW + 10, now=NOW + 10)
  t.tick(NOW + 16)
  assert t.active_polyline() is None
  assert "cleared" in w.apply(t.target(), polyline=t.active_polyline())
  assert not os.path.exists(route_file)


def test_manual_destination_does_not_keep_rivian_polyline(tmp_path):
  t, p = TripTracker(), FakeParams()
  route_file = str(tmp_path / "rivian_nav_route.json")
  w = DestinationWriter(p, route_file=route_file, clock=lambda: NOW)
  feed(t, TRIP_INFO, trip_info(place(45.5, -122.6), polyline=GOOGLE_POLY))
  w.apply(t.target(), polyline=t.active_polyline())
  assert os.path.exists(route_file)

  # User overrides on the comma / RiView
  p.put("NavDestination", {"latitude": 10.0, "longitude": 10.0})
  feed(t, TRIP_INFO, b"", ts=NOW + 10, now=NOW + 10)
  t.tick(NOW + 20)
  assert "left it" in w.apply(t.target(), polyline=t.active_polyline())
  assert p.store["NavDestination"] == {"latitude": 10.0, "longitude": 10.0}
  # Handoff cleared so navd will not constrain the manual destination
  assert not os.path.exists(route_file)


def test_polyline_reroute_updates_handoff_without_rewriting_destination(tmp_path):
  t, p = TripTracker(), FakeParams()
  route_file = str(tmp_path / "rivian_nav_route.json")
  w = DestinationWriter(p, route_file=route_file, clock=lambda: NOW)
  feed(t, TRIP_INFO, trip_info(place(45.5, -122.6), polyline=GOOGLE_POLY))
  w.apply(t.target(), polyline=t.active_polyline())
  dest = dict(p.store["NavDestination"])

  alt = "_p~iF~ps|U_ulLnnqC"
  feed(t, TRIP_INFO, trip_info(place(45.5, -122.6), polyline=alt), ts=NOW + 5)
  note = w.apply(t.target(), polyline=t.active_polyline())
  assert note == "updated Rivian route polyline"
  assert p.store["NavDestination"] == dest
  assert json.loads(open(route_file).read())["hash"] == rm.polyline_hash(alt)


def test_destination_matches_and_rejects_mismatch():
  dest = {"latitude": 45.5, "longitude": -122.6}
  assert rm.destination_matches(dest, (-122.6, 45.5))
  assert not rm.destination_matches(dest, (-122.0, 45.5))  # ~47 km off
  assert not rm.destination_matches(None, (-122.6, 45.5))


def test_validate_handoff_stale_and_malformed(tmp_path):
  path = str(tmp_path / "h.json")
  rm.write_nav_route_handoff(
    path, polyline=GOOGLE_POLY, destination={"latitude": 43.252, "longitude": -126.453},
    updated_at=NOW - 1000,
  )
  data = rm.read_nav_route_handoff(path)
  assert rm.validate_handoff(data, (-126.453, 43.252), now=NOW) is None  # stale
  data["updated_at"] = NOW
  assert rm.validate_handoff(data, (-126.453, 43.252), now=NOW) is not None
  assert rm.validate_handoff(data, (-120.0, 40.0), now=NOW) is None  # wrong dest
  assert rm.validate_handoff({"polyline": "x"}, (-126.453, 43.252), now=NOW) is None


# ---- sampling across short / curvy / long routes ----

def test_sample_short_route_stays_within_limit():
  pts = decode_polyline(GOOGLE_POLY)
  coords = rm.sample_constrained_coordinates(pts, (-120.2, 38.5), (-126.453, 43.252), max_coords=25)
  assert coords[0] == (-120.2, 38.5)
  assert coords[-1] == (-126.453, 43.252)
  assert 2 <= len(coords) <= 25
  assert rm.waypoints_param(len(coords)) == (f"0;{len(coords) - 1}" if len(coords) > 2 else None)


def test_sample_curvy_route_keeps_shape():
  # Zig-zag: alternate east/north so equal-distance samples still span both axes
  pts = []
  lat = lon = 0.0
  for i in range(40):
    if i % 2 == 0:
      lon += 0.01
    else:
      lat += 0.01
    pts.append((lat, lon))
  coords = rm.sample_constrained_coordinates(pts, (0.0, 0.0), (lon, lat), max_coords=12)
  assert len(coords) <= 12
  assert coords[0] == (0.0, 0.0)
  assert coords[-1] == (lon, lat)
  interiors = coords[1:-1]
  assert interiors
  assert any(c[0] != 0.0 for c in interiors) and any(c[1] != 0.0 for c in interiors)


def test_sample_long_highway_route_respects_25_cap():
  # >100 km northbound at 1 km spacing
  pts = _straight_points(120, spacing_m=1000.0)
  assert len(pts) == 120
  ego = (0.0, pts[10][0])  # (lon, lat) mid-trip
  dest = (0.0, pts[-1][0])
  coords = rm.sample_constrained_coordinates(pts, ego, dest, max_coords=25)
  assert len(coords) <= 25
  assert coords[0] == ego and coords[-1] == dest
  assert all(c[1] >= pts[10][0] - 1e-6 for c in coords[1:-1])
  wp = rm.waypoints_param(len(coords))
  assert wp == f"0;{len(coords) - 1}"
  assert rm.bearings_param(90.0, len(coords)).startswith("90,90")


def test_sample_mid_trip_trims_behind_ego():
  pts = _straight_points(50, spacing_m=500.0)
  ego = (0.0, pts[20][0])
  dest = (0.0, pts[-1][0])
  coords = rm.sample_constrained_coordinates(pts, ego, dest, max_coords=10)
  assert coords[0] == ego
  for lon, lat in coords[1:-1]:
    assert lat >= pts[20][0] - 0.001


def test_waypoints_param_silent_vias():
  assert rm.waypoints_param(2) is None
  assert rm.waypoints_param(3) == "0;2"
  assert rm.waypoints_param(25) == "0;24"


def test_encode_roundtrip_for_fixtures():
  pts = _straight_points(5, spacing_m=500.0)
  decoded = decode_polyline(_encode_latlon(pts))
  assert len(decoded) == 5
  assert decoded[0][0] == pytest.approx(pts[0][0], abs=1e-5)
