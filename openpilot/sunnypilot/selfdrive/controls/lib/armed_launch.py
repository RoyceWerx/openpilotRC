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
  - While armed at standstill, a brief gas tap that also sets long_override
    (R1S: gasPressed ≈ cruiseControl.override) must still launch — only a
    sustained gas hold (> GAS_TAP_MAX_S) counts as override abort
  - Never fight normal stop-and-go: yield when a lead is pulling away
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
# Brief pedal tap window. R1S sets cruiseControl.override on virtually every
# gasPressed frame — ignore that override while the tap is still brief.
GAS_TAP_MAX_S = 0.6
LAUNCH_DONE_SPEED_M = 1.0      # leave launching once rolling
CLOSE_LEAD_M = 6.0             # disarm if a stopped lead is this close
CLOSE_LEAD_REARM_M = 6.5       # require this far to re-arm (0.5 m hysteresis)
CLOSE_LEAD_SPEED_M = 0.5       # lead considered stopped below this
# Lead considered "pulling away" / traffic flowing again
LEAD_PULLING_AWAY_M = 0.5      # m/s absolute
GAP_OPENING_M = 0.15           # m of dRel growth between frames
# Radar dRel can jitter by ~0.15 m for a single frame while a near-stopped lead
# sits in Brake Hold. Require sustained gap opening before yielding the hold so
# launchArmed does not blink; immediate disarm still applies for brake / gear /
# close lead / stale nav / genuinely moving-away lead (vLead > 0.5).
GAP_OPENING_DEBOUNCE_S = 0.35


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


def _lead_fields(lead: Any | None) -> tuple[bool, float, float] | None:
  """Return (status, dRel, vLead_abs) or None if lead unusable."""
  if lead is None:
    return None
  try:
    status = getattr(lead, "status", True)
    if status is False:
      return None
    # Some feeds use .present instead of .status
    present = getattr(lead, "present", None)
    if present is False:
      return None
    d = float(getattr(lead, "dRel", 1e9))
    v_abs = getattr(lead, "vLead", None)
    if v_abs is None:
      v_abs = getattr(lead, "vLeadK", None)
    if v_abs is None:
      v_abs = getattr(lead, "vRel", 1e9)
    return True, d, float(v_abs)
  except (TypeError, ValueError):
    return None


def _close_stopped_lead(lead: Any | None, *, for_rearm: bool = False) -> bool:
  """True when a stopped lead is inside the close-lead threshold.

  - Disarm path (`for_rearm=False`): dRel < CLOSE_LEAD_M (6.0) — immediate.
  - Re-arm path (`for_rearm=True`): dRel < CLOSE_LEAD_REARM_M (6.5) so radar
    jitter around 6.0 m cannot blink launchArmed after a brief dip under 6.0.
  """
  fields = _lead_fields(lead)
  if fields is None:
    return False
  _, d, v = fields
  threshold = CLOSE_LEAD_REARM_M if for_rearm else CLOSE_LEAD_M
  return d < threshold and abs(v) < CLOSE_LEAD_SPEED_M


def lead_pulling_away(lead: Any | None) -> bool:
  """True when a lead is present and moving forward enough for stop-and-go flow."""
  fields = _lead_fields(lead)
  if fields is None:
    return False
  _, _d, v = fields
  return v > LEAD_PULLING_AWAY_M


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
    self._prev_d_rel: float | None = None
    self._gap_open_s = 0.0
    self._last_dt = 0.05

  def reset(self) -> None:
    self.state = ArmedLaunchState.IDLE
    self.armed = False
    self.launching = False
    self.hold_stop = False
    self.creep_accel = 0.0
    self._ramp_elapsed_s = 0.0
    self._gas_pressed_s = 0.0
    self._gas_tap_pending = False
    self._prev_d_rel = None
    self._gap_open_s = 0.0
    # Keep edge detectors so a held pedal across reset doesn't false-fire

  def _disarm(self) -> None:
    self.reset()

  def _observe_gap_opening(self, lead: Any | None, dt: float) -> None:
    """Accumulate consecutive gap-opening time; reset on missing/closing gap."""
    fields = _lead_fields(lead)
    if fields is None:
      self._prev_d_rel = None
      self._gap_open_s = 0.0
      return
    _, d, _v = fields
    prev = self._prev_d_rel
    self._prev_d_rel = d
    if prev is None:
      self._gap_open_s = 0.0
      return
    if d > prev + GAP_OPENING_M:
      self._gap_open_s += max(0.0, float(dt))
    else:
      self._gap_open_s = 0.0

  def _gap_opening_sustained(self) -> bool:
    """True only after GAP_OPENING_DEBOUNCE_S of consecutive gap-opening frames."""
    return self._gap_open_s + 1e-9 >= GAP_OPENING_DEBOUNCE_S

  def should_yield_to_traffic(self, lead: Any | None, a_target: float,
                              planner_should_stop: bool) -> bool:
    """True when standstill hold would fight normal stop-and-go.

    Yield immediately when a lead is pulling away (vLead > 0.5). Gap-opening
    yield requires sustained dRel growth for GAP_OPENING_DEBOUNCE_S while the
    planner already wants positive accel / no longer holding a stop.
    """
    if lead_pulling_away(lead):
      return True
    if self._gap_opening_sustained() and (a_target > 0.0 or not planner_should_stop):
      return True
    return False

  def apply_to_plan(self, a_target: float, should_stop: bool,
                    lead: Any | None = None) -> tuple[float, bool]:
    """Apply hold / capped creep to planner outputs (Level-2 safe).

    - Hold: force stop / non-positive accel unless yielding to stop-and-go traffic
    - Launching: only clear shouldStop when a_target >= 0; braking disarms launch
    """
    if self.hold_stop:
      if self.should_yield_to_traffic(lead, a_target, should_stop):
        self.reset()
        return float(a_target), bool(should_stop)
      return float(min(a_target, 0.0)), True
    if self.launching:
      if a_target < 0.0:
        # Preserve 100% braking/stopping authority
        self.reset()
        return float(a_target), bool(should_stop)
      creep = float(min(CREEP_ACCEL_MAX, self.creep_accel))
      return float(min(max(a_target, creep), CREEP_ACCEL_MAX)), False
    return float(a_target), bool(should_stop)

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
             nav_route_active: bool, nav_stale: bool, lead: Any | None = None,
             planner_should_stop: bool | None = None,
             cruise_standstill: bool | None = None) -> None:
    """Update arming / launch state. Call at planner rate (~20 Hz)."""
    self._last_dt = float(dt)
    gear = getattr(CS, "gearShifter", None)
    in_drive = _gear_is_drive(gear)
    in_park = _gear_is_park(gear)
    v_ego = float(getattr(CS, "vEgo", 0.0) or 0.0)
    standstill = bool(getattr(CS, "standstill", False)) or abs(v_ego) < STANDSTILL_SPEED_M
    brake = bool(getattr(CS, "brakePressed", False))
    # Disarm immediately below 6.0 m; block re-arm until lead is ≥ 6.5 m away.
    close_lead_disarm = _close_stopped_lead(lead, for_rearm=False)
    close_lead_block_arm = _close_stopped_lead(lead, for_rearm=True)
    moving_lead = lead_pulling_away(lead)
    gas = bool(getattr(CS, "gasPressed", False))
    # Advance gap-opening debounce every planner tick so apply_to_plan sees a
    # sustained timer without double-counting dt in the same frame.
    self._observe_gap_opening(lead, float(dt))

    # Genuine stop hold: planner should_stop OR cruise standstill / Brake Hold.
    # R1S alpha longitudinal: cruiseState.standstill is always False — arming must
    # key off planner_should_stop. Either hint alone is enough when provided.
    genuine_stop = True
    if planner_should_stop is not None or cruise_standstill is not None:
      genuine_stop = bool(planner_should_stop) or bool(cruise_standstill)

    # While ARMED at standstill, ignore long_override caused by gasPressed / brief tap
    # (R1S: gasPressed sets cruiseControl.override on ~99.9% of engaged gas frames).
    gas_override_exempt = (
      self.state == ArmedLaunchState.ARMED
      and standstill
      and (gas or self._gas_tap_pending)
    )
    override_abort = bool(long_override) and not gas_override_exempt
    abort = (
      in_park  # NEVER launch / stay armed in Park
      or not in_drive
      or brake
      or override_abort
      or not long_enabled
      or nav_stale
      or not nav_route_active
      or close_lead_disarm
    )

    if self.state == ArmedLaunchState.IDLE:
      self.armed = False
      self.launching = False
      self.hold_stop = False
      self.creep_accel = 0.0
      # Arm only when stopped in Drive with a live route — never on destination alone.
      # Skip arming when a lead is already pulling away (normal stop-and-go).
      # Re-arm requires dRel >= CLOSE_LEAD_REARM_M so 6.0 m radar jitter cannot blink.
      if (long_enabled and not long_override and in_drive and not in_park
          and standstill and nav_route_active and not nav_stale and not brake
          and not close_lead_block_arm and not moving_lead and genuine_stop):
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
      # Yield to stop-and-go traffic instead of fighting a pulling-away lead
      if moving_lead or (not genuine_stop and _lead_fields(lead) is not None):
        self._disarm()
        self._go_ahead(CS, dt)
        return

      self.armed = True
      self.launching = False
      self.hold_stop = True
      self.creep_accel = 0.0
      if not standstill:
        # Already rolling without our launch — drop arming
        self._disarm()
        self._go_ahead(CS, dt)
        return

      go = self._go_ahead(CS, dt)
      # Sustained gas (> tap window) while armed → disarm as override (not a launch)
      if gas and not self._gas_tap_pending and self._gas_pressed_s > GAS_TAP_MAX_S:
        self._disarm()
        return
      if go:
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
