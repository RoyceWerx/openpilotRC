"""Speed-Scheduled Lateral Phase-Lead for Rivian angle steering (v7).

Compensates the measured Rivian ``lateralDelay`` (~0.238 s median on Royce's
Gen-1 R1S) with a gentle, speed-scheduled derivative lead on the desired
steer angle.

Applied **strictly upstream** of all EPS / ACM rate and angle limiters
(``STEER_ANGLE_MAX = 500°``, ``MAX_ANGLE_RATE = 250°/s``, ``MAX_LATERAL_ACCEL``,
``MAX_LATERAL_JERK``). This module NEVER touches, widens, or loosens those
limits — it only returns a lead-adjusted desired angle for the existing
``apply_steer_angle_limits_vm`` / EPAS / panda path to consume.

Hard safety rules:
  * Hard clamp lead to ``±3.0°`` (or equivalent).
  * Zero effect when ``not latActive`` or ``steeringPressed``.
  * Speed schedule: active primarily ``3–20 m/s``, smoothly tapered to ``0.0``
    at highway speeds ``>= 25 m/s`` (straight-line highway stays calm).
  * Straight-road deadband on desired-angle rate so noise does not amplify.

Pure-Python — trivially replayable offline against rlog segments.
"""
from __future__ import annotations

import math

DT_DEFAULT = 0.01  # controlsd / LatControlAngle rate

# Gentle phase-lead time constant (s) — fraction of measured ~0.238 s delay
LEAD_GAIN_S = 0.10

# Absolute lead clamp (deg) — never exceed this upstream of EPS limiters
LEAD_ANGLE_MAX_DEG = 3.0

# Speed schedule (m/s): ramp in → full → ramp out → off
V_LEAD_OFF_LO = 3.0       # below: lead scale = 0
V_LEAD_FULL_LO = 5.0      # full scale from here
V_LEAD_FULL_HI = 20.0     # full scale until here
V_LEAD_OFF_HI = 25.0      # at/above: lead scale = 0 (highway calm)

# Straight-road noise deadband on desired angle rate (deg/s)
RATE_DEADBAND_DPS = 2.0


def _clamp(x: float, lo: float, hi: float) -> float:
  return lo if x < lo else (hi if x > hi else x)


def _smoothstep(x: float) -> float:
  x = _clamp(x, 0.0, 1.0)
  return x * x * (3.0 - 2.0 * x)


def speed_lead_scale(v_ego: float) -> float:
  """Speed schedule for lateral phase-lead gain.

  * ``v < 3``: 0
  * ``3 → 5``: smooth 0 → 1
  * ``5 → 20``: 1
  * ``20 → 25``: smooth 1 → 0
  * ``v >= 25``: 0
  """
  v = float(v_ego)
  if v <= V_LEAD_OFF_LO or v >= V_LEAD_OFF_HI:
    return 0.0
  if V_LEAD_FULL_LO <= v <= V_LEAD_FULL_HI:
    return 1.0
  if v < V_LEAD_FULL_LO:
    t = (v - V_LEAD_OFF_LO) / (V_LEAD_FULL_LO - V_LEAD_OFF_LO)
    return _smoothstep(t)
  # v in (20, 25)
  t = (V_LEAD_OFF_HI - v) / (V_LEAD_OFF_HI - V_LEAD_FULL_HI)
  return _smoothstep(t)


def soft_deadband(rate_dps: float, deadband: float = RATE_DEADBAND_DPS) -> float:
  """Pass rate through a symmetric soft deadband (zero inside, excess outside)."""
  if rate_dps > deadband:
    return rate_dps - deadband
  if rate_dps < -deadband:
    return rate_dps + deadband
  return 0.0


class RivianLatLead:
  """Stateful speed-scheduled lateral phase-lead on desired steer angle."""

  def __init__(self, dt: float = DT_DEFAULT, lead_gain_s: float = LEAD_GAIN_S):
    self.dt = float(dt)
    self.lead_gain_s = float(lead_gain_s)
    self._prev_angle_deg: float | None = None
    self.lead_deg = 0.0
    self.last_rate_dps = 0.0
    self.last_speed_scale = 0.0
    self.last_reason = "init"

  def set_dt(self, dt: float) -> None:
    self.dt = float(dt)

  def reset(self) -> None:
    self._prev_angle_deg = None
    self.lead_deg = 0.0
    self.last_rate_dps = 0.0
    self.last_speed_scale = 0.0
    self.last_reason = "reset"

  def update(
    self,
    desired_angle_deg: float,
    *,
    v_ego: float,
    lat_active: bool,
    steering_pressed: bool = False,
  ) -> float:
    """Return lead-adjusted desired steer angle (deg).

    Lead is computed from the derivative of ``desired_angle_deg``, scaled by
    speed, deadbanded for straight-road noise, and hard-clamped to
    ``±LEAD_ANGLE_MAX_DEG``. When inactive / driver-steering, returns the
    unmodified desired angle and clears internal state.
    """
    desired_angle_deg = float(desired_angle_deg)
    v_ego = float(v_ego)

    if (not lat_active) or steering_pressed:
      self.reset()
      self.last_reason = "not_lat_active" if not lat_active else "steering_pressed"
      return desired_angle_deg

    speed_scale = speed_lead_scale(v_ego)
    self.last_speed_scale = speed_scale

    if self._prev_angle_deg is None or self.dt <= 1e-9:
      self._prev_angle_deg = desired_angle_deg
      self.lead_deg = 0.0
      self.last_rate_dps = 0.0
      self.last_reason = "seed"
      return desired_angle_deg

    rate_dps = (desired_angle_deg - self._prev_angle_deg) / self.dt
    self._prev_angle_deg = desired_angle_deg
    self.last_rate_dps = rate_dps

    if speed_scale <= 0.0:
      self.lead_deg = 0.0
      self.last_reason = "speed_tapered"
      return desired_angle_deg

    rate_eff = soft_deadband(rate_dps)
    if rate_eff == 0.0:
      self.lead_deg = 0.0
      self.last_reason = "deadband"
      return desired_angle_deg

    lead = self.lead_gain_s * rate_eff * speed_scale
    lead = _clamp(lead, -LEAD_ANGLE_MAX_DEG, LEAD_ANGLE_MAX_DEG)
    # Exact finite check
    if not math.isfinite(lead):
      lead = 0.0
    self.lead_deg = float(lead)
    self.last_reason = "active"
    return desired_angle_deg + self.lead_deg
