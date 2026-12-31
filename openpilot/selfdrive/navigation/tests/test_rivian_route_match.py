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
  NOW, FakeParams, charger, feed, place, trip_info, trip_progress, TRIP_INFO, TRIP_PROGRESS,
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


# ---- Google Maps off-route deviation + dense rematch ----

def test_cross_track_zero_when_matched_on_rivian():
  pts = _straight_points(20, spacing_m=100.0)
  matched = [(lon, lat) for lat, lon in pts]  # identical corridor
  assert rm.max_cross_track_m(matched, pts) < 1.0


def test_cross_track_detects_urban_drift():
  pts = _straight_points(30, spacing_m=50.0)
  # Parallel corridor ~80 m east of the Rivian polyline (urban threshold is 60 m)
  matched = [(0.0008, lat) for lat, _ in pts]  # ~80–90 m at equator
  xt = rm.max_cross_track_m(matched, pts)
  assert xt > rm.XT_URBAN_M
  needs, xt2, div = rm.route_deviation_needs_rematch(
    matched_lonlat=matched, rivian_points_latlon=pts,
    ego_lonlat=matched[5], v_ego_ms=12.0,
  )
  assert needs and xt2 > rm.XT_URBAN_M and div is not None


def test_already_driven_divergence_does_not_trigger_rematch():
  """Past Mapbox drift behind ego must not keep forcing dense rematches."""
  pts = _straight_points(40, spacing_m=50.0)
  # First half of matched is ~90 m east; second half sits on the Rivian line
  matched = []
  for i, (lat, _) in enumerate(pts):
    matched.append((0.00085, lat) if i < 20 else (0.0, lat))
  # Whole-route XT still looks bad (already-driven half)
  assert rm.max_cross_track_m(matched, pts) > rm.XT_URBAN_M
  # Ego mid-ahead on Rivian: ahead-only XT is fine → no rematch
  ego = (0.0, pts[25][0])
  ahead_xt = rm.max_cross_track_m(matched, pts, ego_lonlat=ego)
  assert ahead_xt < rm.XT_URBAN_M
  needs, xt, div = rm.route_deviation_needs_rematch(
    matched_lonlat=matched, rivian_points_latlon=pts,
    ego_lonlat=ego, v_ego_ms=12.0,
  )
  assert not needs and xt < rm.XT_URBAN_M and div is None


def test_cross_track_highway_threshold_is_looser():
  pts = _straight_points(40, spacing_m=100.0)
  # ~70 m offset: over urban threshold, under highway threshold
  matched = [(0.00065, lat) for lat, _ in pts]
  xt = rm.max_cross_track_m(matched, pts)
  assert rm.XT_URBAN_M < xt < rm.XT_HIGHWAY_M
  needs_urban, _, _ = rm.route_deviation_needs_rematch(
    matched_lonlat=matched, rivian_points_latlon=pts,
    ego_lonlat=matched[5], v_ego_ms=10.0,
  )
  needs_hwy, _, _ = rm.route_deviation_needs_rematch(
    matched_lonlat=matched, rivian_points_latlon=pts,
    ego_lonlat=matched[5], v_ego_ms=30.0,
  )
  assert needs_urban and not needs_hwy


def test_recovery_rematch_when_ego_returns_to_rivian():
  pts = _straight_points(30, spacing_m=50.0)
  # Matched route still off, but ego is back on the Rivian corridor
  matched = [(0.001, lat) for lat, _ in pts]  # far off
  ego_on = (0.0, pts[10][0])
  needs, _, div = rm.route_deviation_needs_rematch(
    matched_lonlat=matched, rivian_points_latlon=pts,
    ego_lonlat=ego_on, v_ego_ms=15.0, previously_deviated=True,
  )
  assert needs and div is not None
  # Without the recovery latch, a pure-ego-on-route case with matched still
  # drifting is covered by the xt > threshold path above; when matched is
  # somehow close enough we still require previously_deviated for recovery.
  close_matched = [(lon, lat) for lat, lon in pts]
  needs2, _, _ = rm.route_deviation_needs_rematch(
    matched_lonlat=close_matched, rivian_points_latlon=pts,
    ego_lonlat=ego_on, v_ego_ms=15.0, previously_deviated=True,
  )
  assert needs2  # recovery: ego on Rivian after a prior drift


def test_rematch_stalled_suppresses_until_ego_leaves():
  """Persistent Mapbox/Rivian disagreement must not rematch-loop while ego stays on Rivian."""
  pts = _straight_points(30, spacing_m=50.0)
  matched = [(0.001, lat) for lat, _ in pts]  # ~110 m east
  ego_on = (0.0, pts[10][0])
  needs, xt, _ = rm.route_deviation_needs_rematch(
    matched_lonlat=matched, rivian_points_latlon=pts,
    ego_lonlat=ego_on, v_ego_ms=12.0, rematch_stalled=True,
  )
  assert not needs and xt > rm.XT_URBAN_M
  # Ego leaves Rivian corridor → rematch allowed again
  ego_off = (0.002, pts[10][0])  # ~220 m east
  needs2, _, _ = rm.route_deviation_needs_rematch(
    matched_lonlat=matched, rivian_points_latlon=pts,
    ego_lonlat=ego_off, v_ego_ms=12.0, rematch_stalled=True,
  )
  assert needs2
  assert rm.ego_distance_to_rivian_m(ego_off, pts) > rm.EGO_OFF_RIVIAN_M


def test_rematch_failed_to_improve_helper():
  # Still over urban thresh and only ~5 m better → stall
  assert rm.rematch_failed_to_improve(xt_after_m=90.0, xt_before_m=95.0, v_ego_ms=12.0)
  # Under urban threshold → success
  assert not rm.rematch_failed_to_improve(xt_after_m=50.0, xt_before_m=95.0, v_ego_ms=12.0)
  # Improved by ≥ REMATCH_IMPROVE_M while still over thresh → allow another try
  assert not rm.rematch_failed_to_improve(xt_after_m=70.0, xt_before_m=100.0, v_ego_ms=12.0)
  # No before measurement, still over thresh → stall
  assert rm.rematch_failed_to_improve(xt_after_m=90.0, xt_before_m=None, v_ego_ms=12.0)


def test_dense_rematch_packs_vias_near_divergence():
  pts = _straight_points(80, spacing_m=100.0)
  ego = (0.0, pts[5][0])
  dest = (0.0, pts[-1][0])
  div = 40
  dense = rm.sample_dense_rematch_coordinates(pts, ego, dest, divergence_index=div, max_coords=25)
  normal = rm.sample_constrained_coordinates(pts, ego, dest, max_coords=25)
  assert 2 <= len(dense) <= 25
  assert dense[0] == ego and dense[-1] == dest
  # Dense sample should place at least one via closer to the divergence than the
  # evenly-spaced sample's median spacing would imply
  div_lat = pts[div][0]
  dense_dists = [abs(lat - div_lat) * 111320.0 for _, lat in dense[1:-1]]
  normal_dists = [abs(lat - div_lat) * 111320.0 for _, lat in normal[1:-1]]
  assert min(dense_dists) <= min(normal_dists) + 50.0
  assert rm.waypoints_param(len(dense)) == f"0;{len(dense) - 1}"


def test_dense_rematch_falls_back_without_divergence():
  pts = _straight_points(20, spacing_m=200.0)
  ego = (0.0, pts[0][0])
  dest = (0.0, pts[-1][0])
  a = rm.sample_dense_rematch_coordinates(pts, ego, dest, divergence_index=None, max_coords=10)
  b = rm.sample_constrained_coordinates(pts, ego, dest, max_coords=10)
  assert a == b


def test_deviation_failsafe_on_missing_inputs():
  needs, xt, div = rm.route_deviation_needs_rematch(
    matched_lonlat=None, rivian_points_latlon=None, ego_lonlat=None,
  )
  assert not needs and xt == 0.0 and div is None


# ---- Multi-stop / charger-stop handoff ----

def test_multi_stop_charger_handoff_advances_stop_index(tmp_path):
  t, p = TripTracker(), FakeParams()
  route_file = str(tmp_path / "rivian_nav_route.json")
  w = DestinationWriter(p, route_file=route_file, clock=lambda: NOW)
  feed(t, TRIP_INFO, trip_info(
    place(1.0, 1.0, "A"), charger(2.0, 2.0), place(3.0, 3.0, "B"),
    polyline="TRIPOUTLINE", legs=["LEG0", "LEG1", "LEG2"], trip_id="trip-ms",
  ))
  note = w.apply(t.target(), polyline=t.active_polyline())
  assert "set the destination" in note
  data = json.loads(open(route_file).read())
  assert data["stopIndex"] == 0
  assert data["tripId"] == "trip-ms"
  assert data["hash"] == rm.polyline_hash("LEG0")
  assert p.store["NavDestination"]["latitude"] == pytest.approx(1.0)

  # Advance past the first place onto the Rivian charger stop
  feed(t, TRIP_PROGRESS, trip_progress(1))
  note2 = w.apply(t.target(), polyline=t.active_polyline())
  assert "charging stop" in note2 or "advanced" in note2
  data2 = json.loads(open(route_file).read())
  assert data2["stopIndex"] == 1
  assert data2["tripId"] == "trip-ms"
  assert data2["hash"] == rm.polyline_hash("LEG1")
  assert data2["destination"]["latitude"] == pytest.approx(2.0)
  assert p.store["NavDestination"]["latitude"] == pytest.approx(2.0)

  # Next: final destination
  feed(t, TRIP_PROGRESS, trip_progress(2))
  note3 = w.apply(t.target(), polyline=t.active_polyline())
  assert note3 is not None
  data3 = json.loads(open(route_file).read())
  assert data3["stopIndex"] == 2
  assert data3["hash"] == rm.polyline_hash("LEG2")
  assert p.store["NavDestination"]["latitude"] == pytest.approx(3.0)


def test_stop_advance_rewrites_handoff_even_if_polyline_hash_unchanged(tmp_path):
  """Same outline polyline for two stops must still rewrite dest + stopIndex."""
  t, p = TripTracker(), FakeParams()
  route_file = str(tmp_path / "rivian_nav_route.json")
  w = DestinationWriter(p, route_file=route_file, clock=lambda: NOW)
  feed(t, TRIP_INFO, trip_info(
    place(1.0, 1.0, "A"), place(2.0, 2.0, "B"),
    polyline=GOOGLE_POLY, trip_id="same-poly",
  ))
  w.apply(t.target(), polyline=t.active_polyline())
  feed(t, TRIP_PROGRESS, trip_progress(1))
  note = w.apply(t.target(), polyline=t.active_polyline())
  assert note is not None
  data = json.loads(open(route_file).read())
  assert data["stopIndex"] == 1
  assert data["destination"]["latitude"] == pytest.approx(2.0)
  assert data["hash"] == rm.polyline_hash(GOOGLE_POLY)


def test_destination_writer_preserves_route_source_on_same_dest_refresh(tmp_path):
  """rivian_bridge refresh must not clobber navd's routeSource for the same trip/dest."""
  t, p = TripTracker(), FakeParams()
  route_file = str(tmp_path / "rivian_nav_route.json")
  w = DestinationWriter(p, route_file=route_file, clock=lambda: NOW)
  feed(t, TRIP_INFO, trip_info(place(45.5, -122.6), polyline=GOOGLE_POLY, trip_id="trip-a"))
  w.apply(t.target(), polyline=t.active_polyline())
  rm.update_route_source(route_file, rm.ROUTE_SOURCE_RIVIAN)
  assert json.loads(open(route_file).read())["routeSource"] == rm.ROUTE_SOURCE_RIVIAN

  alt = "_p~iF~ps|U_ulLnnqC"
  feed(t, TRIP_INFO, trip_info(place(45.5, -122.6), polyline=alt, trip_id="trip-a"), ts=NOW + 5)
  w.apply(t.target(), polyline=t.active_polyline())
  data = json.loads(open(route_file).read())
  assert data["routeSource"] == rm.ROUTE_SOURCE_RIVIAN
  assert data["hash"] == rm.polyline_hash(alt)


def test_destination_writer_drops_route_source_on_dest_change(tmp_path):
  t, p = TripTracker(), FakeParams()
  route_file = str(tmp_path / "rivian_nav_route.json")
  w = DestinationWriter(p, route_file=route_file, clock=lambda: NOW)
  feed(t, TRIP_INFO, trip_info(place(45.5, -122.6), polyline=GOOGLE_POLY, trip_id="trip-a"))
  w.apply(t.target(), polyline=t.active_polyline())
  rm.update_route_source(route_file, rm.ROUTE_SOURCE_RIVIAN)

  feed(t, TRIP_INFO, trip_info(place(47.6, -122.3), polyline=GOOGLE_POLY, trip_id="trip-b"), ts=NOW + 5)
  w.apply(t.target(), polyline=t.active_polyline())
  data = json.loads(open(route_file).read())
  assert "routeSource" not in data


def test_write_nav_route_handoff_preserves_route_source_when_unspecified(tmp_path):
  path = str(tmp_path / "h.json")
  dest = {"latitude": 43.252, "longitude": -126.453}
  rm.write_nav_route_handoff(
    path, polyline=GOOGLE_POLY, destination=dest, trip_id="t1",
    updated_at=NOW, route_source=rm.ROUTE_SOURCE_RIVIAN,
  )
  # Refresh without route_source= — carry forward
  rm.write_nav_route_handoff(
    path, polyline="_p~iF~ps|U_ulLnnqC", destination=dest, trip_id="t1", updated_at=NOW + 1,
  )
  assert json.loads(open(path).read())["routeSource"] == rm.ROUTE_SOURCE_RIVIAN

  # Destination change drops it
  rm.write_nav_route_handoff(
    path, polyline=GOOGLE_POLY, destination={"latitude": 40.0, "longitude": -120.0},
    trip_id="t1", updated_at=NOW + 2,
  )
  assert "routeSource" not in json.loads(open(path).read())
