import unittest
from unittest.mock import patch

from openpilot.selfdrive.navigation.tests import test_rematch_stall as base
from openpilot.selfdrive.navigation import navd


class TestSingleDenseRematch(unittest.TestCase):
  def setUp(self):
    self.f = base.TestRematchStall(methodName="runTest")
    self.f.setUp()
    self.addCleanup(self.f.tearDown)
    self.e = self.f.engine
    self.pts = [(i * 50.0 / 111320.0, 0.0) for i in range(40)]
    dest = {"latitude": self.pts[-1][0], "longitude": 0.0}
    self.f.values["NavDestination"] = dest
    base.rivian_rm.write_nav_route_handoff(
      self.f.route_file, polyline=base._encode_latlon(self.pts), destination=dest,
      updated_at=base.NOW, stop_index=0,
    )
    self.e.last_position = (0.0, self.pts[5][0])
    self.e._v_ego_ms = 12.0
    self.response = base.mapbox_response([
      {"geometry": {"coordinates": [[0.0, lat] for lat, _ in self.pts]},
       "distance": 2000, "duration": 120, "bannerInstructions": []},
    ])
    p = patch("openpilot.selfdrive.navigation.navd.time.time", return_value=base.NOW)
    p.start(); self.addCleanup(p.stop)
    p = patch("requests.get", return_value=self.response)
    self.get = p.start(); self.addCleanup(p.stop)
    self.xt = 120.4
    self.immediate = None
    self.patches = [patch.object(navd, "route_deviation_needs_rematch", side_effect=self.deviation)]
    for p in self.patches:
      p.start(); self.addCleanup(p.stop)
    self.e.calculate_route((0.0, self.pts[-1][0]), stop_index=0)
    self.e.recompute_hold = 99
    self.get.reset_mock()

  def deviation(self, **kw):
    evaluating = getattr(self, "_evaluating", False)
    xt = self.immediate if evaluating and self.immediate is not None else self.xt
    needs = xt > 60.0 and not kw.get("rematch_stalled", False)
    if evaluating and self.immediate is not None:
      self.xt = kw.get("xt", 120.4)
    return needs, xt, 5 if needs else None

  def run_ticks(self, immediate, n=25):
    self.immediate = immediate
    original = self.e._evaluate_rematch_stall
    def evaluate(*a, **kw):
      self._evaluating = True
      try:
        return original(*a, **kw)
      finally:
        self._evaluating = False
    self.e._evaluate_rematch_stall = evaluate
    for _ in range(n):
      self.e.recompute_hold = 99
      self.e.recompute_route(gps_ok=True)

  def test_partial_improvement_latches_after_one_rematch(self):
    self.run_ticks(immediate=91.8)
    self.assertEqual(self.get.call_count, 1)
    self.assertIsNotNone(self.e._rematch_stalled_hash)

  def test_divergence_reappearing_after_rematch_latches(self):
    self.run_ticks(immediate=20.0)
    self.assertEqual(self.get.call_count, 1)
    self.assertIsNotNone(self.e._rematch_stalled_hash)

  def test_ego_leaving_rivian_corridor_still_allows_rematch(self):
    self.run_ticks(immediate=20.0, n=5)
    self.assertEqual(self.get.call_count, 1)
    self.e.last_position = (0.002, self.pts[5][0])  # ~170 m off
    # Simulate the existing route matcher allowing a request when ego is off Rivian.
    def off_route(**kw):
      return True, 120.4, 5
    navd.route_deviation_needs_rematch.side_effect = off_route
    self.e.deviation_recompute_hold = 0
    for _ in range(4):
      self.e.recompute_hold = 99
      self.e.recompute_route(gps_ok=True)
    self.assertEqual(self.get.call_count, 2)

  def test_new_corridor_clears_attempt(self):
    self.run_ticks(immediate=91.8)
    h = self.e._rivian_handoff((0.0, self.pts[-1][0]))
    changed = dict(h)
    changed["hash"] = "different-corridor"
    changed["points"] = [(lat, .001) for lat, _ in self.pts]
    self.e._rivian_handoff = lambda destination: changed
    self.e.polyline_recompute_hold = 0
    self.xt = 0.0
    self.get.reset_mock()
    self.e.recompute_route(gps_ok=True)
    self.assertEqual(self.get.call_count, 1)
    self.assertFalse(self.e._dense_rematch_done)
    self.assertIsNone(self.e._rematch_stalled_hash)


if __name__ == "__main__":
  unittest.main()
