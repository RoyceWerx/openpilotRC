"""Unit tests for Level-2 armed standstill launch (Rivian R1S)."""
from __future__ import annotations

from types import SimpleNamespace

from openpilot.sunnypilot.selfdrive.controls.lib.armed_launch import (
  CREEP_ACCEL_MAX,
  CREEP_ACCEL_TARGET,
  ArmedLaunch,
  ArmedLaunchState,
)


def _cs(*, gear="drive", v_ego=0.0, standstill=True, brake=False, gas=False,
        buttons=None, cruise_enabled=True):
  return SimpleNamespace(
    gearShifter=gear,
    vEgo=v_ego,
    standstill=standstill,
    brakePressed=brake,
    gasPressed=gas,
    buttonEvents=buttons or [],
    cruiseState=SimpleNamespace(enabled=cruise_enabled, standstill=standstill),
  )


def _lead(*, d=10.0, v=0.0, status=True):
  return SimpleNamespace(dRel=d, vLead=v, vLeadK=v, vRel=0.0, status=status)


def test_never_arms_in_park():
  al = ArmedLaunch()
  al.update(_cs(gear="park"), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.IDLE
  assert not al.armed
  assert not al.hold_stop


def test_never_arms_without_route_or_when_not_standstill():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=False, nav_stale=False)
  assert al.state == ArmedLaunchState.IDLE

  al = ArmedLaunch()
  al.update(_cs(v_ego=5.0, standstill=False), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.IDLE


def test_arms_in_drive_standstill_with_route():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.ARMED
  assert al.armed and al.hold_stop
  assert al.creep_accel == 0.0


def test_destination_alone_does_not_auto_launch():
  """Arming is not launching — no creep until explicit go-ahead."""
  al = ArmedLaunch()
  for _ in range(20):
    al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
              nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.ARMED
  assert al.creep_accel == 0.0
  assert not al.launching


def test_stalk_resume_go_ahead_starts_creep():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.armed

  btn = SimpleNamespace(type=SimpleNamespace(name="resumeCruise"), pressed=True)
  al.update(_cs(buttons=[btn]), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.LAUNCHING
  assert al.launching and not al.hold_stop
  assert 0.0 <= al.creep_accel <= CREEP_ACCEL_MAX


def test_brief_gas_tap_go_ahead():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)

  # Press briefly
  al.update(_cs(gas=True), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.ARMED  # still waiting for release
  # Release within tap window
  al.update(_cs(gas=False), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.LAUNCHING


def test_held_gas_is_not_a_tap():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  # Hold gas past the tap window
  for _ in range(15):
    al.update(_cs(gas=True), dt=0.05, long_enabled=True, long_override=False,
              nav_route_active=True, nav_stale=False)
  al.update(_cs(gas=False), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.ARMED  # did not launch


def test_creep_accel_capped_and_ramps():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  btn = SimpleNamespace(type="resumeCruise", pressed=True)
  al.update(_cs(buttons=[btn]), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.launching
  prev = al.creep_accel
  for _ in range(30):
    al.update(_cs(v_ego=0.2, standstill=False), dt=0.05, long_enabled=True, long_override=False,
              nav_route_active=True, nav_stale=False)
    if al.launching:
      assert al.creep_accel <= CREEP_ACCEL_MAX + 1e-9
      assert al.creep_accel >= prev - 1e-9  # non-decreasing during ramp
      prev = al.creep_accel
  assert prev <= CREEP_ACCEL_TARGET + 1e-6 or prev <= CREEP_ACCEL_MAX + 1e-6


def test_brake_aborts_armed_and_launching():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.armed
  al.update(_cs(brake=True), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.IDLE

  # Launching → brake
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  btn = SimpleNamespace(type="resumeCruise", pressed=True)
  al.update(_cs(buttons=[btn]), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.launching
  al.update(_cs(brake=True, v_ego=0.2, standstill=False), dt=0.05, long_enabled=True,
            long_override=False, nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.IDLE


def test_leave_drive_and_stale_nav_abort():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  al.update(_cs(gear="reverse"), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.IDLE

  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=True)
  assert al.state == ArmedLaunchState.IDLE


def test_close_stopped_lead_blocks_launch():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=3.0, v=0.0))
  assert al.state == ArmedLaunchState.IDLE

  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=20.0, v=0.0))
  assert al.armed
  # Lead pulls close while armed → disarm
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=2.5, v=0.0))
  assert al.state == ArmedLaunchState.IDLE


def test_neutral_and_long_disabled_never_arm():
  al = ArmedLaunch()
  al.update(_cs(gear="neutral"), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.IDLE
  al.update(_cs(), dt=0.05, long_enabled=False, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.IDLE
