"""Focused unit tests for Rivian rematch thrash suppression.

Stubs cereal/msgq so this suite runs without a built native messaging stack.
Covers ahead-only XT (already-driven divergence) and rematch-stall latching
when Mapbox dense rematch does not improve cross-track error.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np


def _install_navd_stubs():
  stubs = {
    "openpilot.cereal": MagicMock(),
    "openpilot.cereal.messaging": MagicMock(),
    "openpilot.common.api": MagicMock(API_HOST="https://example.test", Api=MagicMock()),
    "openpilot.common.params": MagicMock(Params=MagicMock),
    "openpilot.common.realtime": MagicMock(Ratekeeper=MagicMock),
    "openpilot.common.swaglog": MagicMock(cloudlog=MagicMock()),
    "openpilot.selfdrive.navigation.helpers": MagicMock(latest_gps_source=MagicMock(return_value=None)),
  }
  for name, mod in stubs.items():
    sys.modules.setdefault(name, mod)
  return stubs


_install_navd_stubs()

from openpilot.selfdrive.navigation import rivian_route_match as rivian_rm  # noqa: E402
from openpilot.selfdrive.navigation.navd import RouteEngine  # noqa: E402


NOW = 1_700_000_000.0


def _encode_latlon(points):
  result = []
  prev_lat = prev_lon = 0

  def _write(value):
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


def mapbox_response(steps):
  response = MagicMock(status_code=200)
  response.json.return_value = {"routes": [{"legs": [{"steps": steps}]}]}
  return response


class TestRematchStall(unittest.TestCase):
  def setUp(self):
    self.tmpdir = tempfile.TemporaryDirectory()
    self.route_file = str(Path(self.tmpdir.name) / "rivian_nav_route.json")
    self.values: dict = {}
    params = MagicMock()
    params.get.side_effect = self.values.get
    params.remove.side_effect = lambda key: self.values.pop(key, None)
    params.put.side_effect = lambda key, value, block=True: self.values.__setitem__(key, value)
    with patch("openpilot.selfdrive.navigation.navd.Api") as api:
      api.return_value.get_token.return_value = "tok"
      self.engine = RouteEngine(
        MagicMock(), MagicMock(), params=params, rivian_route_file=self.route_file,
      )

  def tearDown(self):
    self.tmpdir.cleanup()

  def test_dense_rematch_stalls_when_cross_track_does_not_improve(self):
    pts = [(i * 50.0 / 111320.0, 0.0) for i in range(40)]
    encoded = _encode_latlon(pts)
    dest = {"latitude": pts[-1][0], "longitude": 0.0}
    self.values["NavDestination"] = dest
    rivian_rm.write_nav_route_handoff(
      self.route_file, polyline=encoded, destination=dest, updated_at=NOW, stop_index=0,
    )
    self.engine.last_position = (0.0, pts[5][0])
    self.engine._v_ego_ms = 12.0
    drifted = mapbox_response([
      {"geometry": {"coordinates": [[0.00085, lat] for lat, _ in pts]}, "distance": 2000,
       "duration": 120, "bannerInstructions": []},
    ])
    with patch("requests.get", return_value=drifted), \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=NOW):
      self.engine.calculate_route((0.0, pts[-1][0]), stop_index=0)
    self.assertEqual(self.engine.route_source, rivian_rm.ROUTE_SOURCE_RIVIAN)
    self.engine.deviation_recompute_hold = 0
    self.engine.recompute_hold = 99
    self.engine.polyline_recompute_hold = 99

    with patch("requests.get", return_value=drifted) as get, \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=NOW):
      for _ in range(rivian_rm.DEVIATION_COUNTER_MIN + 1):
        self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 1)
      self.assertEqual(self.engine._rematch_stalled_hash, rivian_rm.polyline_hash(encoded))

      self.engine.deviation_recompute_hold = 0
      for _ in range(20):
        self.engine.recompute_route(gps_ok=True)
        self.engine.deviation_recompute_hold = 0
      self.assertEqual(get.call_count, 1)

      alt_pts = [(lat, 0.0002) for lat, _ in pts]
      alt = _encode_latlon(alt_pts)
      rivian_rm.write_nav_route_handoff(
        self.route_file, polyline=alt, destination=dest, updated_at=NOW, stop_index=0,
      )
      self.engine.polyline_recompute_hold = 0
      self.engine.recompute_route(gps_ok=True)
      self.assertGreaterEqual(get.call_count, 2)
      self.assertIsNone(self.engine._rematch_stalled_hash)

  def test_already_driven_matched_divergence_does_not_rematch(self):
    pts = [(i * 50.0 / 111320.0, 0.0) for i in range(40)]
    encoded = _encode_latlon(pts)
    dest = {"latitude": pts[-1][0], "longitude": 0.0}
    self.values["NavDestination"] = dest
    rivian_rm.write_nav_route_handoff(
      self.route_file, polyline=encoded, destination=dest, updated_at=NOW, stop_index=0,
    )
    self.engine.last_position = (0.0, pts[5][0])
    self.engine._v_ego_ms = 12.0
    ok = mapbox_response([
      {"geometry": {"coordinates": [[0.0, lat] for lat, _ in pts]}, "distance": 2000, "duration": 120,
       "bannerInstructions": []},
    ])
    with patch("requests.get", return_value=ok), \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=NOW):
      self.engine.calculate_route((0.0, pts[-1][0]), stop_index=0)

    past = [np.array([[0.00085, lat], [0.00085, lat + 0.0002]], dtype=np.float64)
            for lat, _ in pts[:20:2]]
    ahead = [np.array([[0.0, lat], [0.0, lat + 0.0002]], dtype=np.float64)
             for lat, _ in pts[20::2]]
    self.engine.route_geometry = past + ahead
    self.engine.step_idx = len(past)
    self.engine.route = [{"distance": 100, "duration": 10, "bannerInstructions": []}] * len(self.engine.route_geometry)
    self.engine.last_position = (0.0, pts[25][0])
    self.engine._v_ego_ms = 12.0
    self.engine.deviation_recompute_hold = 0
    self.engine.recompute_hold = 99
    self.engine.polyline_recompute_hold = 99

    with patch("requests.get", return_value=ok) as get, \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=NOW):
      for _ in range(10):
        self.engine.recompute_route(gps_ok=True)
        self.engine.deviation_recompute_hold = 0
      self.assertEqual(get.call_count, 0)
      self.assertIsNone(self.engine._rematch_stalled_hash)


if __name__ == "__main__":
  unittest.main()
