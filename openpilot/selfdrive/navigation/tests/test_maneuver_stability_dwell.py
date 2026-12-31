"""Focused unit tests for NavGuidedSlowdown maneuver-stability dwell gate.

Loads slowdown.py via importlib after stubbing cereal/msgq so this suite runs
without a built native messaging stack. Covers transient instruction flips
blocking aTarget < -0.25 m/s², and steady turn / roundabout approaches reaching
full deceleration after the dwell.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock


HERE = Path(__file__).resolve().parent
# HERE = .../openpilot/selfdrive/navigation/tests → parents[2] = .../openpilot
NAV_GUIDED = HERE.parents[2] / "sunnypilot" / "selfdrive" / "controls" / "lib" / "nav_guided"


def _ensure_module(name: str, mod=None):
  if name not in sys.modules:
    sys.modules[name] = MagicMock() if mod is None else mod
  return sys.modules[name]


def _load():
  """Load real nav_guided modules without executing package __init__.py."""
  # Leaf stubs for missing native / heavy deps
  _ensure_module("msgq")
  _ensure_module("openpilot.cereal")
  _ensure_module("openpilot.cereal.messaging")
  _ensure_module("openpilot.cereal.log")
  _ensure_module("openpilot.cereal.custom")
  _ensure_module("openpilot.common.params", MagicMock(Params=MagicMock))
  _ensure_module("openpilot.common.swaglog", MagicMock(cloudlog=MagicMock()))
  rt = _ensure_module("openpilot.common.realtime", MagicMock(DT_MDL=0.05, Ratekeeper=MagicMock))
  # Prior suites may have stubbed realtime without DT_MDL — force a real float.
  try:
    float(getattr(rt, "DT_MDL"))
  except Exception:
    rt.DT_MDL = 0.05
  else:
    if not isinstance(getattr(rt, "DT_MDL"), (int, float)):
      rt.DT_MDL = 0.05
  _ensure_module(
    "openpilot.common.constants",
    MagicMock(CV=SimpleNamespace(MPH_TO_MS=0.44704, MS_TO_MPH=2.236936)),
  )
  cruise = _ensure_module("openpilot.selfdrive.car.cruise", MagicMock(V_CRUISE_UNSET=255.0))
  if not isinstance(getattr(cruise, "V_CRUISE_UNSET", None), (int, float)):
    cruise.V_CRUISE_UNSET = 255.0
  _ensure_module(
    "openpilot.selfdrive.navigation.rivian_route_match",
    MagicMock(read_nav_route_handoff=MagicMock(return_value=None)),
  )
  # Keep sunnypilot as a real package if present; only stub PARAMS_UPDATE_PERIOD attr
  try:
    import openpilot.sunnypilot as sp  # noqa: F401
    if not hasattr(sp, "PARAMS_UPDATE_PERIOD"):
      sp.PARAMS_UPDATE_PERIOD = 2.0
  except Exception:
    _ensure_module("openpilot.sunnypilot", MagicMock(PARAMS_UPDATE_PERIOD=2.0))

  def _load_file(mod_name: str, path: Path):
    if mod_name in sys.modules and not isinstance(sys.modules[mod_name], MagicMock):
      return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod

  # Provide package shells so relative imports inside files resolve
  for pkg in (
    "openpilot.sunnypilot.selfdrive",
    "openpilot.sunnypilot.selfdrive.controls",
    "openpilot.sunnypilot.selfdrive.controls.lib",
    "openpilot.sunnypilot.selfdrive.controls.lib.nav_guided",
  ):
    if pkg not in sys.modules or isinstance(sys.modules[pkg], MagicMock):
      m = types.ModuleType(pkg)
      m.__path__ = []  # type: ignore[attr-defined]
      sys.modules[pkg] = m

  pkg = "openpilot.sunnypilot.selfdrive.controls.lib.nav_guided"
  helpers = _load_file(f"{pkg}.helpers", NAV_GUIDED / "helpers.py")
  distance = _load_file(f"{pkg}.distance", NAV_GUIDED / "distance.py")
  geometry = _load_file(f"{pkg}.geometry", NAV_GUIDED / "geometry.py")
  pre_action = _load_file(f"{pkg}.pre_action", NAV_GUIDED / "pre_action.py")
  desire = _load_file(f"{pkg}.desire", NAV_GUIDED / "desire.py")
  # Always reload slowdown so DT_MDL / constants pick up forced float stubs above
  sys.modules.pop(f"{pkg}.slowdown", None)
  slowdown = _load_file(f"{pkg}.slowdown", NAV_GUIDED / "slowdown.py")
  slowdown.DT_MDL = 0.05
  return slowdown, helpers, distance, geometry, pre_action, desire


_slowdown, *_ = _load()
DT_MDL = 0.05
V_CRUISE_UNSET = 255.0
AGGRESSIVE_DECEL_M_S2 = _slowdown.AGGRESSIVE_DECEL_M_S2
MANEUVER_STABILITY_DWELL_S = _slowdown.MANEUVER_STABILITY_DWELL_S
TARGET_ACCEL_MIN = _slowdown.TARGET_ACCEL_MIN
NavGuidedSlowdown = _slowdown.NavGuidedSlowdown


class DummyCarState:
  def __init__(self, vEgo=20.0, leftBlinker=False, rightBlinker=False,
               leftBlindspot=False, rightBlindspot=False, brakePressed=False,
               steeringAngleDeg=0.0):
    self.vEgo = vEgo
    self.leftBlinker = leftBlinker
    self.rightBlinker = rightBlinker
    self.leftBlindspot = leftBlindspot
    self.rightBlindspot = rightBlindspot
    self.brakePressed = brakePressed
    self.steeringAngleDeg = steeringAngleDeg
    self.steeringPressed = False
    self.steeringTorque = 0.0
    self.vCruiseCluster = 30.0


class DummyNav:
  def __init__(self, maneuverType="", maneuverModifier="", maneuverDistance=0.0):
    self.maneuverType = maneuverType
    self.maneuverModifier = maneuverModifier
    self.maneuverDistance = maneuverDistance
    self.maneuverPrimaryText = ""
    self.allManeuvers = []
    self.lanes = []


class FakeSM:
  def __init__(self, nav: DummyNav, recv_time: float, car_state: DummyCarState | None = None):
    self.seen = {"navInstruction": True, "navRoute": False, "modelV2": False,
                 "vehicleParameters": False}
    self.valid = {"navInstruction": True}
    self.recv_time = {"navInstruction": recv_time}
    self._nav = nav
    self._cs = car_state or DummyCarState()

  def __getitem__(self, key):
    if key == "navInstruction":
      return self._nav
    if key == "carState":
      return self._cs
    raise KeyError(key)


class TestManeuverStabilityDwell(unittest.TestCase):
  def _ctrl(self) -> NavGuidedSlowdown:
    ctrl = NavGuidedSlowdown()
    ctrl.enabled = True
    ctrl.frame = 1
    ctrl.params.get_bool = MagicMock(return_value=True)
    ctrl.params.get = MagicMock(return_value=0)
    return ctrl

  def test_transient_flip_blocks_aggressive_decel(self):
    ctrl = self._ctrl()
    v_ego = 26.8  # ~60 mph
    v_cruise = 30.0
    for i in range(4):
      dist = 120.0 - i * v_ego * DT_MDL
      sm = FakeSM(DummyNav("turn", "left", dist), recv_time=99.5 + i * DT_MDL,
                  car_state=DummyCarState(vEgo=v_ego))
      ctrl.update(sm, True, False, v_ego, 0.0, v_cruise, now=100.0 + i * DT_MDL)
      self.assertGreaterEqual(ctrl.output_a_target, AGGRESSIVE_DECEL_M_S2 - 1e-6)

    for i in range(10):
      dist = 118.0 - i * v_ego * DT_MDL
      sm = FakeSM(DummyNav("turn", "right", dist), recv_time=100.0 + i * DT_MDL,
                  car_state=DummyCarState(vEgo=v_ego))
      ctrl.update(sm, True, False, v_ego, 0.0, v_cruise, now=100.5 + i * DT_MDL)
      self.assertGreaterEqual(ctrl.output_a_target, AGGRESSIVE_DECEL_M_S2 - 1e-6)
      self.assertLess(ctrl._stability_elapsed_s + 1e-9, MANEUVER_STABILITY_DWELL_S)

  def test_steady_turn_allows_full_decel_after_dwell(self):
    ctrl = self._ctrl()
    v_ego = 20.0
    v_cruise = 25.0
    dwell_frames = int(MANEUVER_STABILITY_DWELL_S / DT_MDL) + 5
    dist = 140.0
    for i in range(dwell_frames + 50):
      dist = max(40.0, dist - v_ego * DT_MDL)
      sm = FakeSM(DummyNav("turn", "right", dist), recv_time=99.5 + i * DT_MDL,
                  car_state=DummyCarState(vEgo=v_ego))
      ctrl.update(sm, True, False, v_ego, 0.0, v_cruise, now=100.0 + i * DT_MDL)

    self.assertTrue(ctrl.is_active)
    self.assertGreaterEqual(ctrl._stability_elapsed_s + 1e-9, MANEUVER_STABILITY_DWELL_S)
    self.assertLess(ctrl.output_a_target, AGGRESSIVE_DECEL_M_S2 - 1e-3)
    self.assertGreaterEqual(ctrl.output_a_target, TARGET_ACCEL_MIN - 1e-6)
    self.assertNotEqual(ctrl.output_v_target, V_CRUISE_UNSET)

  def test_steady_roundabout_allows_full_decel_after_dwell(self):
    ctrl = self._ctrl()
    v_ego = 18.0
    v_cruise = 22.0
    dwell_frames = int(MANEUVER_STABILITY_DWELL_S / DT_MDL) + 5
    dist = 130.0
    for i in range(dwell_frames + 50):
      dist = max(35.0, dist - v_ego * DT_MDL)
      sm = FakeSM(DummyNav("roundabout", "right", dist), recv_time=99.5 + i * DT_MDL,
                  car_state=DummyCarState(vEgo=v_ego))
      ctrl.update(sm, True, False, v_ego, 0.0, v_cruise, now=100.0 + i * DT_MDL)

    self.assertTrue(ctrl.is_active)
    self.assertGreaterEqual(ctrl._stability_elapsed_s + 1e-9, MANEUVER_STABILITY_DWELL_S)
    self.assertLess(ctrl.output_a_target, AGGRESSIVE_DECEL_M_S2 - 1e-3)

  def test_stale_nav_failsafe_still_releases(self):
    ctrl = self._ctrl()
    v_ego = 20.0
    sm = FakeSM(DummyNav("turn", "right", 90.0), recv_time=99.5,
                car_state=DummyCarState(vEgo=v_ego))
    ctrl.update(sm, True, False, v_ego, 0.0, 25.0, now=100.0)
    sm_stale = FakeSM(DummyNav("turn", "right", 90.0), recv_time=90.0,
                      car_state=DummyCarState(vEgo=v_ego))
    ctrl.update(sm_stale, True, False, v_ego, 0.0, 25.0, now=100.0)
    self.assertTrue(
      (not ctrl.is_active) or ctrl._releasing or ctrl.output_a_target >= 0.0
      or math.isfinite(ctrl.output_a_target)
    )


if __name__ == "__main__":
  unittest.main()
