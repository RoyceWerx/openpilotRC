"""Focused unit tests for NavDestinationWaypoints arrival-radius auto-pop.

Imports navd with cereal/msgq mocked so this suite runs in lightweight CI
environments without a built native messaging stack. The full
test_navigation.py suite still covers integration with Mapbox/Rivian handoff.
"""
from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch


def _install_navd_stubs():
  """Stub cereal/msgq/api so navd.py imports without native deps."""
  stubs = {
    "openpilot.cereal": MagicMock(),
    "openpilot.cereal.messaging": MagicMock(),
    "openpilot.common.api": MagicMock(API_HOST="https://example.test", Api=MagicMock()),
    "openpilot.common.params": MagicMock(Params=MagicMock),
    "openpilot.common.realtime": MagicMock(Ratekeeper=MagicMock),
    "openpilot.common.swaglog": MagicMock(cloudlog=MagicMock()),
    "openpilot.selfdrive.navigation.helpers": MagicMock(latest_gps_source=MagicMock(return_value=None)),
    "openpilot.selfdrive.navigation.rivian_route_match": MagicMock(
      DEVIATION_COUNTER_MIN=3,
      NAV_ROUTE_FILE="/tmp/nav_route.json",
      ROUTE_SOURCE_FALLBACK="fallback",
      ROUTE_SOURCE_RIVIAN="rivian",
      bearings_param=MagicMock(),
      read_nav_route_handoff=MagicMock(return_value=None),
      rematch_failed_to_improve=MagicMock(return_value=False),
      route_deviation_needs_rematch=MagicMock(return_value=(False, 0.0, None)),
      sample_constrained_coordinates=MagicMock(),
      sample_dense_rematch_coordinates=MagicMock(),
      update_route_source=MagicMock(),
      validate_handoff=MagicMock(return_value=None),
      waypoints_param=MagicMock(),
    ),
  }
  for name, mod in stubs.items():
    sys.modules.setdefault(name, mod)
  return stubs


_install_navd_stubs()

from openpilot.selfdrive.navigation.navd import (  # noqa: E402
  WAYPOINT_ARRIVAL_M,
  RouteEngine,
  haversine_m,
  validate_via_waypoint,
)


class TestHaversineAndValidate(unittest.TestCase):
  def test_haversine_zero(self):
    self.assertEqual(haversine_m(0.0, 0.0, 0.0, 0.0), 0.0)

  def test_haversine_approx_50m(self):
    # ~50 m east at equator
    d = haversine_m(0.0, 0.0, 50.0 / 111319.5, 0.0)
    self.assertAlmostEqual(d, 50.0, delta=0.5)

  def test_validate_via_waypoint_bounds(self):
    self.assertEqual(validate_via_waypoint([-96.8, 32.7]), (-96.8, 32.7))
    self.assertIsNone(validate_via_waypoint([200.0, 32.7]))
    self.assertIsNone(validate_via_waypoint([-96.8, 99.0]))
    self.assertIsNone(validate_via_waypoint("nope"))
    self.assertIsNone(validate_via_waypoint([1.0]))


class TestPassedWaypointAutoPop(unittest.TestCase):
  def _engine(self, values: dict) -> RouteEngine:
    params = MagicMock()
    params.get.side_effect = values.get
    params.remove.side_effect = lambda key: values.pop(key, None)
    params.put.side_effect = lambda key, value, block=True: values.__setitem__(key, value)
    with patch("openpilot.selfdrive.navigation.navd.Api") as api:
      api.return_value.get_token.return_value = "tok"
      eng = RouteEngine(
        MagicMock(), MagicMock(), params=params, rivian_route_file="/tmp/missing.json",
      )
    return eng

  def test_pop_head_within_50m_keeps_remaining(self):
    values: dict = {}
    eng = self._engine(values)
    via1 = [0.0003, 0.0]   # ~33 m
    via2 = [0.0020, 0.0]   # ~222 m
    values["NavDestinationWaypoints"] = [via1, via2]
    eng.last_position = (0.0, 0.0)

    self.assertLess(haversine_m(0.0, 0.0, via1[0], via1[1]), WAYPOINT_ARRIVAL_M)
    self.assertGreater(haversine_m(0.0, 0.0, via2[0], via2[1]), WAYPOINT_ARRIVAL_M)

    with patch("openpilot.selfdrive.navigation.navd.cloudlog") as clog:
      n = eng.maybe_pop_passed_waypoints(gps_ok=True)
      self.assertEqual(n, 1)
      self.assertEqual(values["NavDestinationWaypoints"], [via2])
      clog.event.assert_called_with("navd.waypoint_auto_pop", popped=1, remaining=1)

    # Remaining persists (reroute-safe); no log when nothing popped
    with patch("openpilot.selfdrive.navigation.navd.cloudlog") as clog:
      n = eng.maybe_pop_passed_waypoints(gps_ok=True)
      self.assertEqual(n, 0)
      self.assertEqual(values["NavDestinationWaypoints"], [via2])
      clog.event.assert_not_called()

  def test_outside_radius_not_popped(self):
    values: dict = {}
    eng = self._engine(values)
    via = [0.001, 0.0]  # ~111 m
    values["NavDestinationWaypoints"] = [via]
    eng.last_position = (0.0, 0.0)
    self.assertGreater(haversine_m(0.0, 0.0, via[0], via[1]), WAYPOINT_ARRIVAL_M)
    self.assertEqual(eng.maybe_pop_passed_waypoints(gps_ok=True), 0)
    self.assertEqual(values["NavDestinationWaypoints"], [via])

  def test_empty_list_removes_params_key(self):
    values: dict = {}
    eng = self._engine(values)
    via = [0.0002, 0.0]
    values["NavDestinationWaypoints"] = [via]
    eng.last_position = (via[0], via[1])
    self.assertEqual(eng.maybe_pop_passed_waypoints(gps_ok=True), 1)
    self.assertNotIn("NavDestinationWaypoints", values)

  def test_invalid_head_dropped_so_later_stops_progress(self):
    values: dict = {}
    eng = self._engine(values)
    values["NavDestinationWaypoints"] = [[999.0, 0.0], [0.0002, 0.0]]
    eng.last_position = (0.0, 0.0)
    # Invalid head dropped; second via within ~22 m also popped → key removed
    n = eng.maybe_pop_passed_waypoints(gps_ok=True)
    self.assertGreaterEqual(n, 1)
    # After invalid drop, second is within arrival → also popped
    self.assertNotIn("NavDestinationWaypoints", values)

  def test_stale_or_missing_gps_never_pops_waypoint(self):
    """Saved last_position alone must not delete a via without a fresh GPS fix."""
    values: dict = {}
    eng = self._engine(values)
    via = [0.0002, 0.0]  # within 50 m of origin
    values["NavDestinationWaypoints"] = [via]
    eng.last_position = (0.0, 0.0)  # would pop if gps_ok were True

    # Default gps_ok=False
    self.assertEqual(eng.maybe_pop_passed_waypoints(), 0)
    self.assertEqual(values["NavDestinationWaypoints"], [via])

    # Explicit stale/missing GPS
    self.assertEqual(eng.maybe_pop_passed_waypoints(gps_ok=False), 0)
    self.assertEqual(values["NavDestinationWaypoints"], [via])

    # Fresh GPS with same position does pop
    self.assertEqual(eng.maybe_pop_passed_waypoints(gps_ok=True), 1)
    self.assertNotIn("NavDestinationWaypoints", values)


if __name__ == "__main__":
  unittest.main()
