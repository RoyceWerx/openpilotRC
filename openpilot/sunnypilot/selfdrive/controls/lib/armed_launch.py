"""
Armed standstill launch for Level-2 nav-guided driving (Rivian R1S Gen 1).

Hard safety rules (never loosen):
  - NEVER shift out of Park / never send PRND requests
  - NEVER auto-launch on destination submit
  - Strictly require gear in Drive, standstill (~0 mph / Brake Hold), and an
    active fresh nav route before arming
  - Wait for explicit driver go-ahead: stalk Resume/engage rising edge OR a
    brief accelerator tap
  - On go-ahead, release with a smooth creep accel ramp capped at <= 1.0 m/s²,
    tuned for the R1S's measured ~0.43 s low-speed longitudinal delay
  - Preserve full braking authority and instant driver override; disarm on
    brake, leave Drive, stale nav, or a close stopped lead
  - Do NOT touch carcontroller EPS/ACM limits

Designed as a pure helper so unit tests / rlog.zst offline replay can drive it
with plain carState-like objects (no cereal required).
"""
from __future__ import annotations

from enum import IntEnum
from typing import Any


# R1S measured low-speed longitudinal plant delay (seconds). Used only to shape
# the creep ramp — does not change global longitudinalActuatorDelay / ACM limits.
R1S_LOW_SPEED_DELAY_S = 0.43

# Creep envelope (Level 2 — never exceed ACM panda +2.0; stay well below)
CREEP_ACCEL_MAX = 1.0          # m/s^2 hard cap
CREEP_ACCEL_TARGET = 0.8       # m/s^2 comfort target
# Reach target over ~2× plant delay so the first motion feels smooth on R1S
CREEP_RAMP_S = max(0.8, 2.0 * R1S_LOW_SPEED_DELAY_S)

STANDSTILL_SPEED_M = 0.3       # match drive_helpers.should_stop / longcontrol
GAS_TAP_MAX_S = 0.45           # brief tap window; longer hold = override, not launch
LAUNCH_DONE_SPEED_M = 1.0      # leave launching once rolling
CLOSE_LEAD_M = 6.0             # disarm if a stopped lead is this close
CLOSE_LEAD_SPEED_M = 0.5       # lead considered stopped below this


class ArmedLaunchState(IntEnum):
  IDLE = 0
  ARMED = 1       # holding at standstill, waiting for go-ahead
  LAUNCHING = 2   # creep ramp after explicit go-ahead


def _gear_is_drive(gear: Any) -> bool:
  if gear is None:
    return False
  # Accept enum (.drive), int (2), or string ("drive")
  name = getattr(gear, "name", None)
  if isinstance(name, str):
    return name.lower() == "drive"
  if isinstance(gear, str):
    return gear.lower() == "drive"
  try:
    return int(gear) == 2  # car.capnp GearShifter.drive @2
  except (TypeError, ValueError):
    return False


def _gear_is_park(gear: Any) -> bool:
  if gear is None:
    return False
  name = getattr(gear, "name", None)
  if isinstance(name, str):
    return name.lower() == "park"
  if isinstance(gear, str):
    return gear.lower() == "park"
  try:
    return int(gear) == 1  # GearShifter.park @1
  except (TypeError, ValueError):
    return False


def _button_is_resume(btn: Any) -> bool:
  """True for Resume / engage-style cruise buttons (pressed rising edge checked by caller)."""
  t = getattr(btn, "type", None)
  name = getattr(t, "name", None) if t is not None else None
  if isinstance(name, str):
    return name in ("resumeCruise", "accelCruise", "setCruise")
  # Fallback: string type
  if isinstance(t, str):
    return t in ("resumeCruise", "accelCruise", "setCruise")
  return False


def _close_stopped_lead(lead: Any | None) -> bool:
  if lead is None:
    return False
  try:
    status = getattr(lead, "status", True)
    if status is False:
      return False
    d = float(getattr(lead, "dRel", 1e9))
    v_abs = getattr(lead, "vLead", None)
    if v_abs is None:
      v_abs = getattr(lead, "vLeadK", None)
    if v_abs is None:
      # Fall back to relative speed alone when absolute is unavailable
      v_abs = getattr(lead, "vRel", 1e9)
    v = float(v_abs)
    return d < CLOSE_LEAD_M and abs(v) < CLOSE_LEAD_SPEED_M
  except (TypeError, ValueError):
    return False


class ArmedLaunch:
  """Latches an armed standstill launch and produces hold/creep commands."""

  def __init__(self):
    self.state = ArmedLaunchState.IDLE
    self.armed = False
    self.launching = False
    self.hold_stop = False
    self.creep_accel = 0.0
    self._ramp_elapsed_s = 0.0
    self._gas_pressed_s = 0.0
    self._prev_gas = False
    self._prev_resume = False
    self._prev_cruise_enabled = False
    self._gas_tap_pending = False

  def reset(self) -> None:
    self.state = ArmedLaunchState.IDLE
    self.armed = False
    self.launching = False
    self.hold_stop = False
    self.creep_accel = 0.0
    self._ramp_elapsed_s = 0.0
    self._gas_pressed_s = 0.0
    self._gas_tap_pending = False
    # Keep edge detectors so a held pedal across reset doesn't false-fire

  def _disarm(self) -> None:
    self.reset()

  def _go_ahead(self, CS: Any, dt: float) -> bool:
    """Detect stalk Resume rising edge or a brief gas tap."""
    gas = bool(getattr(CS, "gasPressed", False))
    resume_now = False
    for btn in getattr(CS, "buttonEvents", None) or []:
      if _button_is_resume(btn) and bool(getattr(btn, "pressed", False)):
        resume_now = True
        break
    # Also accept cruiseState.enabled rising while already standstill-held (PCM engage)
    # — only when previously armed; never treat destination submit as engage.
    engage_edge = False
    cruise = getattr(CS, "cruiseState", None)
    if cruise is not None:
      enabled = bool(getattr(cruise, "enabled", False))
      prev_enabled = bool(getattr(self, "_prev_cruise_enabled", False))
      if enabled and not prev_enabled:
        engage_edge = True
      self._prev_cruise_enabled = enabled

    resume_edge = resume_now and not self._prev_resume
    self._prev_resume = resume_now

    gas_rising = gas and not self._prev_gas
    if gas_rising:
      self._gas_tap_pending = True
      self._gas_pressed_s = 0.0
    if gas and self._gas_tap_pending:
      self._gas_pressed_s += dt
      if self._gas_pressed_s > GAS_TAP_MAX_S:
        # Held too long — treat as longitudinal override, not a launch tap
        self._gas_tap_pending = False
    gas_tap = False
    if self._gas_tap_pending and not gas and self._prev_gas:
      # Released within the brief window
      gas_tap = self._gas_pressed_s <= GAS_TAP_MAX_S and self._gas_pressed_s > 0.0
      self._gas_tap_pending = False
      self._gas_pressed_s = 0.0
    if not gas:
      self._gas_tap_pending = False
      self._gas_pressed_s = 0.0
    self._prev_gas = gas

    return bool(resume_edge or engage_edge or gas_tap)

  def update(self, CS: Any, *, dt: float, long_enabled: bool, long_override: bool,
             nav_route_active: bool, nav_stale: bool, lead: Any | None = None) -> None:
    """Update arming / launch state. Call at planner rate (~20 Hz)."""
    gear = getattr(CS, "gearShifter", None)
    in_drive = _gear_is_drive(gear)
    in_park = _gear_is_park(gear)
    v_ego = float(getattr(CS, "vEgo", 0.0) or 0.0)
    standstill = bool(getattr(CS, "standstill", False)) or abs(v_ego) < STANDSTILL_SPEED_M
    brake = bool(getattr(CS, "brakePressed", False))
    close_lead = _close_stopped_lead(lead)

    # Hard abort conditions — apply in every state
    abort = (
      in_park  # NEVER launch / stay armed in Park
      or not in_drive
      or brake
      or long_override
      or not long_enabled
      or nav_stale
      or not nav_route_active
      or close_lead
    )

    if self.state == ArmedLaunchState.IDLE:
      self.armed = False
      self.launching = False
      self.hold_stop = False
      self.creep_accel = 0.0
      # Arm only when stopped in Drive with a live route — never on destination alone
      if (long_enabled and not long_override and in_drive and not in_park
          and standstill and nav_route_active and not nav_stale and not brake and not close_lead):
        self.state = ArmedLaunchState.ARMED
        self.armed = True
        self.hold_stop = True
      # Still sample edges so a held gas doesn't fire on the first armed frame
      self._go_ahead(CS, dt)
      return

    if abort:
      self._disarm()
      self._go_ahead(CS, dt)  # keep edge trackers fresh
      return

    if self.state == ArmedLaunchState.ARMED:
      self.armed = True
      self.launching = False
      self.hold_stop = True
      self.creep_accel = 0.0
      if not standstill:
        # Already rolling without our launch — drop arming
        self._disarm()
        self._go_ahead(CS, dt)
        return
      if self._go_ahead(CS, dt):
        self.state = ArmedLaunchState.LAUNCHING
        self.armed = False
        self.launching = True
        self.hold_stop = False
        self._ramp_elapsed_s = 0.0
        self.creep_accel = 0.0
      return

    if self.state == ArmedLaunchState.LAUNCHING:
      self.armed = False
      self.launching = True
      self.hold_stop = False
      self._ramp_elapsed_s += dt
      # Smooth ramp: linear ease to CREEP_ACCEL_TARGET over CREEP_RAMP_S, hard-capped
      frac = min(1.0, self._ramp_elapsed_s / CREEP_RAMP_S)
      # Ease-in cubic so the first 0.43 s of plant delay doesn't spike
      eased = frac * frac * (3.0 - 2.0 * frac)
      self.creep_accel = float(min(CREEP_ACCEL_MAX, CREEP_ACCEL_TARGET * eased))
      self._go_ahead(CS, dt)  # keep trackers current
      if v_ego >= LAUNCH_DONE_SPEED_M or self._ramp_elapsed_s > CREEP_RAMP_S + 2.0:
        self._disarm()
      return
