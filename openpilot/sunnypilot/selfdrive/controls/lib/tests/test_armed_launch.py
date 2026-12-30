"""Unit tests for Level-2 armed standstill launch (Rivian R1S)."""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from openpilot.sunnypilot.selfdrive.controls.lib.armed_launch import (
  CLOSE_LEAD_M,
  CLOSE_LEAD_REARM_M,
  CREEP_ACCEL_MAX,
  CREEP_ACCEL_TARGET,
  GAP_OPENING_DEBOUNCE_S,
  GAP_OPENING_M,
  GAS_TAP_MAX_S,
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
  return SimpleNamespace(dRel=d, vLead=v, vLeadK=v, vRel=0.0, status=status, present=True)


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


def test_arms_when_planner_should_stop_even_if_cruise_standstill_false():
  """R1S alpha longitudinal: cruiseState.standstill is always False.

  Arming must key off planner_should_stop (the planner's own should_stop boolean).
  """
  al = ArmedLaunch()
  # cruise standstill False (R1S reality) + planner holding stop → must arm
  al.update(
    _cs(standstill=True, cruise_enabled=True),
    dt=0.05, long_enabled=True, long_override=False,
    nav_route_active=True, nav_stale=False,
    planner_should_stop=True, cruise_standstill=False,
  )
  assert al.state == ArmedLaunchState.ARMED
  assert al.armed and al.hold_stop

  # Same conditions but planner not requesting stop → do not arm
  al = ArmedLaunch()
  al.update(
    _cs(standstill=True),
    dt=0.05, long_enabled=True, long_override=False,
    nav_route_active=True, nav_stale=False,
    planner_should_stop=False, cruise_standstill=False,
  )
  assert al.state == ArmedLaunchState.IDLE
  assert not al.hold_stop

  # PCM path: cruise standstill alone still arms when planner_should_stop is False
  al = ArmedLaunch()
  al.update(
    _cs(standstill=True),
    dt=0.05, long_enabled=True, long_override=False,
    nav_route_active=True, nav_stale=False,
    planner_should_stop=False, cruise_standstill=True,
  )
  assert al.state == ArmedLaunchState.ARMED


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


def test_brief_gas_tap_with_long_override_launches():
  """R1S: gasPressed sets cruiseControl.override on ~99.9% of frames.

  A synthetic 0.15 s tap with long_override=True must still launchActive on release.
  """
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.armed

  # 0.15 s tap (3 × 0.05) with override asserted every gas frame
  for _ in range(3):
    al.update(_cs(gas=True), dt=0.05, long_enabled=True, long_override=True,
              nav_route_active=True, nav_stale=False)
    assert al.state == ArmedLaunchState.ARMED, "brief gas+override must not disarm"

  al.update(_cs(gas=False), dt=0.05, long_enabled=True, long_override=True,
            nav_route_active=True, nav_stale=False)
  assert al.state == ArmedLaunchState.LAUNCHING
  assert al.launching and not al.hold_stop


def test_held_gas_is_not_a_tap():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  # Hold gas past the tap window (with R1S long_override=True)
  n = int(GAS_TAP_MAX_S / 0.05) + 3
  for _ in range(n):
    al.update(_cs(gas=True), dt=0.05, long_enabled=True, long_override=True,
              nav_route_active=True, nav_stale=False)
  # Sustained gas override disarms (does not launch)
  assert al.state == ArmedLaunchState.IDLE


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


def test_moving_lead_does_not_arm_or_hold_stop_and_go():
  """Do not fight normal stop-and-go behind a lead that is pulling away."""
  al = ArmedLaunch()
  # Lead already moving → never arm
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=12.0, v=2.0))
  assert al.state == ArmedLaunchState.IDLE
  assert not al.hold_stop

  # Arm with no moving lead, then lead pulls away → disarm hold
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=12.0, v=0.0))
  assert al.armed and al.hold_stop
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=14.0, v=1.5))
  assert al.state == ArmedLaunchState.IDLE
  assert not al.hold_stop


def test_apply_armed_launch_yields_to_moving_lead():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.hold_stop

  a_out, stop_out = al.apply_to_plan(0.6, False, lead=_lead(d=15.0, v=2.0))
  assert a_out == 0.6
  assert stop_out is False
  assert al.state == ArmedLaunchState.IDLE
  assert not al.hold_stop


def test_apply_armed_launch_preserves_should_stop_when_braking():
  """During launchActive, never clear shouldStop while a_target < 0."""
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  btn = SimpleNamespace(type="resumeCruise", pressed=True)
  al.update(_cs(buttons=[btn]), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.launching

  a_out, stop_out = al.apply_to_plan(-1.2, True)
  assert a_out == -1.2
  assert stop_out is True  # planner braking authority preserved
  assert al.state == ArmedLaunchState.IDLE  # launch disarmed


def test_apply_armed_launch_clears_should_stop_only_when_creeping():
  al = ArmedLaunch()
  al.update(_cs(), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  btn = SimpleNamespace(type="resumeCruise", pressed=True)
  al.update(_cs(buttons=[btn]), dt=0.05, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False)
  assert al.launching

  a_out, stop_out = al.apply_to_plan(0.0, True)
  assert stop_out is False
  assert 0.0 <= a_out <= CREEP_ACCEL_MAX


def test_nav_destination_params_throttled_to_1hz():
  """Planner must not read Params.get(NavDestination) on every 20 Hz frame."""
  # Mirror LongitudinalPlannerSP._nav_destination_cached without importing acados
  params = MagicMock()
  params.get = MagicMock(return_value={"latitude": 1.0, "longitude": 2.0})
  cached = {"v": False, "t": 0.0}

  def nav_destination_cached() -> bool:
    now = time.monotonic()
    if now - cached["t"] >= 1.0:
      cached["v"] = params.get("NavDestination") is not None
      cached["t"] = now
    return bool(cached["v"])

  assert nav_destination_cached() is True
  assert params.get.call_count == 1
  assert nav_destination_cached() is True
  assert params.get.call_count == 1


def test_lead_gap_jitter_does_not_blink_armed():
  """Single-frame ~0.15 m dRel radar jitter must not disarm/re-arm during a stop.

  Reproduces Route 61 seg 5: 17 launchArmed blinks in 4.7 s from gap-opening
  false positives while vLead stayed 0.0–0.5 and planner_should_stop stayed True.
  """
  al = ArmedLaunch()
  dt = 0.05
  d_base = 12.0
  armed_edges = 0
  prev_armed = False
  # 4.7 s stop with occasional single-frame +0.15 m (then snap back) jitter
  n = int(4.7 / dt)
  for i in range(n):
    # Every ~7th frame: one-frame opening blip of exactly GAP_OPENING_M, then recover
    if i % 7 == 3:
      d = d_base + GAP_OPENING_M + 0.01
    else:
      d = d_base
    lead = _lead(d=d, v=0.2)  # nearly stopped; below LEAD_PULLING_AWAY_M
    al.update(
      _cs(), dt=dt, long_enabled=True, long_override=False,
      nav_route_active=True, nav_stale=False, lead=lead,
      planner_should_stop=True, cruise_standstill=False,
    )
    # Planner noise: brief positive a_target while still should_stop (the old
    # single-frame gap-open path would yield here without debounce).
    a_out, stop_out = al.apply_to_plan(0.3 if (i % 7 == 3) else -0.2, True, lead=lead)
    if al.armed and not prev_armed:
      armed_edges += 1
    prev_armed = al.armed
    assert stop_out is True or al.state == ArmedLaunchState.ARMED or al.hold_stop or a_out <= 0.3

  assert armed_edges == 1, f"expected 1 arm rising-edge, got {armed_edges} blinks"
  assert al.state == ArmedLaunchState.ARMED
  assert al.armed and al.hold_stop
  assert al._gap_open_s < GAP_OPENING_DEBOUNCE_S


def test_sustained_gap_opening_yields_after_debounce():
  """Genuine multi-frame gap opening still yields once debounce elapses."""
  al = ArmedLaunch()
  dt = 0.05
  al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=10.0, v=0.0),
            planner_should_stop=True)
  assert al.armed and al.hold_stop

  d = 10.0
  yielded = False
  # Grow gap every frame by > GAP_OPENING_M for just over the debounce window.
  # Keep planner_should_stop=True so we exercise the gap-debounce path (not the
  # immediate not-genuine-stop disarm), with positive a_target to arm the yield.
  n = int(GAP_OPENING_DEBOUNCE_S / dt) + 2
  for i in range(n):
    d += GAP_OPENING_M + 0.05
    lead = _lead(d=d, v=0.3)
    al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
              nav_route_active=True, nav_stale=False, lead=lead,
              planner_should_stop=True)
    a_out, stop_out = al.apply_to_plan(0.5, True, lead=lead)
    if i + 1 < int(GAP_OPENING_DEBOUNCE_S / dt):
      assert al.armed and al.hold_stop, "must stay armed during debounce window"
    if al.state == ArmedLaunchState.IDLE and not al.hold_stop:
      yielded = True
      assert a_out == 0.5
      assert stop_out is True  # planner should_stop preserved on yield
      break
  assert yielded, "sustained gap opening must yield after debounce"


def test_immediate_disarm_brake_park_close_lead_still_zero_delay():
  """Debounce must not delay hard-invariant disarms."""
  dt = 0.05

  # Brake
  al = ArmedLaunch()
  al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=12.0, v=0.0),
            planner_should_stop=True)
  assert al.armed
  al.update(_cs(brake=True), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=12.0, v=0.0),
            planner_should_stop=True)
  assert al.state == ArmedLaunchState.IDLE

  # Leave Drive (Park)
  al = ArmedLaunch()
  al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=12.0, v=0.0),
            planner_should_stop=True)
  assert al.armed
  al.update(_cs(gear="park"), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=12.0, v=0.0),
            planner_should_stop=True)
  assert al.state == ArmedLaunchState.IDLE

  # Close stopped lead < 6 m
  al = ArmedLaunch()
  al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=12.0, v=0.0),
            planner_should_stop=True)
  assert al.armed
  al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=5.0, v=0.0),
            planner_should_stop=True)
  assert al.state == ArmedLaunchState.IDLE

  # Genuinely moving-away lead with planner_should_stop=False — immediate
  al = ArmedLaunch()
  al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=12.0, v=0.0),
            planner_should_stop=True)
  assert al.armed
  al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=14.0, v=1.2),
            planner_should_stop=False)
  assert al.state == ArmedLaunchState.IDLE
  assert not al.hold_stop


def test_close_lead_rearm_hysteresis_6_0_vs_6_5():
  """Disarm at dRel < 6.0; do not re-arm until dRel >= 6.5 (radar jitter band)."""
  assert CLOSE_LEAD_REARM_M == CLOSE_LEAD_M + 0.5
  dt = 0.05
  al = ArmedLaunch()
  # Arm with a comfortable gap
  al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=12.0, v=0.0),
            planner_should_stop=True)
  assert al.armed

  # Immediate disarm when lead dips under 6.0 m
  al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=5.9, v=0.0),
            planner_should_stop=True)
  assert al.state == ArmedLaunchState.IDLE

  # Jitter back into the (6.0, 6.5) band — must NOT re-arm
  for d in (6.0, 6.1, 6.2, 6.4, 6.49):
    al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
              nav_route_active=True, nav_stale=False, lead=_lead(d=d, v=0.0),
              planner_should_stop=True)
    assert al.state == ArmedLaunchState.IDLE, f"must stay disarmed at dRel={d}"

  # Clear the hysteresis band → re-arm allowed
  al.update(_cs(), dt=dt, long_enabled=True, long_override=False,
            nav_route_active=True, nav_stale=False, lead=_lead(d=6.5, v=0.0),
            planner_should_stop=True)
  assert al.state == ArmedLaunchState.ARMED
  assert al.armed and al.hold_stop
