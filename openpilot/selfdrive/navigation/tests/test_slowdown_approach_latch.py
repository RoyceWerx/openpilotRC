import unittest

from openpilot.selfdrive.navigation.tests import test_maneuver_stability_dwell as base


class TestSlowdownApproachLatch(unittest.TestCase):
  def setUp(self):
    self.s = base._slowdown
    self.ctrl = self.s.NavGuidedSlowdown()
    self.ctrl.params = base.MagicMock()
    self.ctrl.params.get_bool.return_value = True
    self.ctrl.params.get.return_value = 0
    self.ctrl.enabled = True
    self.ctrl.frame = 1
    self.ctrl._resolve_geometry = lambda sm, maneuver, distance: self.geom
    self.G = base.importlib.import_module("openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.geometry")
    self.H = base.importlib.import_module("openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.helpers")
    self.set_angle(50.)
    self.i = 0
    self.distance = 159.

  def set_angle(self, angle):
    g = self.G.RouteGeometry(True, angle, angle, .034, 0., True)
    self.geom = g

  def step(self, v=13.4, cruise=13.411, enabled=True, override=False,
           kind="turn", modifier="right", age=0.):
    self.i += 1
    now = 100. + self.i * .05
    self.distance -= .1
    nav = base.DummyNav(kind, modifier, self.distance)
    sm = base.FakeSM(nav, recv_time=now-age, car_state=base.DummyCarState(vEgo=v))
    self.ctrl.update(sm, enabled, override, v, 0., cruise, now=now)

  def activate(self):
    self.distance = 165.
    self.step()
    self.assertFalse(self.ctrl.is_active)  # entry itself is unchanged
    self.distance = 159.
    self.step()
    self.assertTrue(self.ctrl.is_active)

  def test_geometry_flip_does_not_drop_started_approach(self):
    self.activate()
    previous = self.ctrl.output_a_target
    for i in range(20):
      self.set_angle(41. if i % 2 == 0 else 50.)
      self.step()
      self.assertTrue(self.ctrl.is_active)
      self.assertLessEqual(abs(self.ctrl.output_a_target-previous), .030001)
      previous = self.ctrl.output_a_target

  def test_override_disengage_and_stale_exit_on_same_frame(self):
    for mode in ("override", "disengage", "stale", "invalid"):
      with self.subTest(mode=mode):
        self.setUp()
        self.activate()
        kw = {
          "override": dict(override=True),
          "disengage": dict(enabled=False),
          "stale": dict(age=3.1),
          "invalid": dict(kind="", modifier=""),
        }[mode]
        self.step(**kw)
        self.assertFalse(self.ctrl.is_active)
        if mode == "override":
          self.assertEqual(self.ctrl.output_v_target, 255.)
          self.assertEqual(self.ctrl.block_reason, self.H.BLOCK_REASON_DRIVER_OVERRIDE)
        if mode == "stale":
          self.assertEqual(self.ctrl.block_reason, self.H.BLOCK_REASON_STALE_NAV)

  def test_reaching_turn_speed_releases(self):
    self.activate()
    self.step(v=5., cruise=13.411)
    self.assertFalse(self.ctrl.is_active)

  def test_new_maneuver_uses_its_own_entry_window(self):
    self.activate()
    self.set_angle(41.)
    self.step(modifier="left")
    self.assertFalse(self.ctrl.is_active)


if __name__ == "__main__":
  unittest.main()
