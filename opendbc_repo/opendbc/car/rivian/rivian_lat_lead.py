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
  * Angle is EMA-filtered (τ=0.15 s ≈ 1 Hz) **before** differentiation so
    100 Hz quantization/model jitter is attenuated ~100×; soft-knee deadband
    + lead slew-cap prevent chatter into LatControlAngle.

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

# First-order EMA on desired angle before differentiation — τ=0.15 s ≈ 1 Hz.
# Equivalent to low-pass filtering d(desired)/dt; kills 100 Hz 1-frame jitter
# that raw differentiation would amplify by 100×.
RATE_FILTER_TAU = 0.15  # s

# Soft-knee deadband on filtered rate (deg/s). Inside → 0; outside subtracts
# the deadband (continuous, no step discontinuity at the knee).
RATE_DEADBAND_DPS = 6.0

# Slew-cap on the published lead angle itself (deg/s) → 0.15° per 10 ms tick.
LEAD_SLEW_RATE_DPS = 15.0

# Hold band (deg): after target EMA, ignore residual ripple once near target.
LEAD_HOLD_BAND_DEG = 0.05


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
  """Soft-knee deadband: 0 inside ``±deadband``, excess outside (continuous)."""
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
    self._prev_desired: float | None = None
    self._rate_filt_dps = 0.0
    self._target_filt = 0.0
    self.lead_deg = 0.0
    self.last_rate_dps = 0.0
    self.last_rate_filt_dps = 0.0
    self.last_speed_scale = 0.0
    self.last_reason = "init"

  def set_dt(self, dt: float) -> None:
    self.dt = float(dt)

  def reset(self) -> None:
    self._prev_desired = None
    self._rate_filt_dps = 0.0
    self._target_filt = 0.0
    self.lead_deg = 0.0
    self.last_rate_dps = 0.0
    self.last_rate_filt_dps = 0.0
    self.last_speed_scale = 0.0
    self.last_reason = "reset"

  def _filt_alpha(self) -> float:
    if RATE_FILTER_TAU <= 1e-9 or self.dt <= 0.0:
      return 1.0
    return 1.0 - math.exp(-self.dt / RATE_FILTER_TAU)

  def _slew_lead(self, target: float) -> float:
    # Hold band only while a non-zero, non-clamped target is being tracked —
    # reject filter ripple. Always slew fully toward 0 or the hard clamp.
    at_clamp = abs(target) >= LEAD_ANGLE_MAX_DEG - 1e-12
    if (target != 0.0 and (not at_clamp) and
        abs(target - self.lead_deg) <= LEAD_HOLD_BAND_DEG):
      return self.lead_deg

    max_step = LEAD_SLEW_RATE_DPS * self.dt
    err = target - self.lead_deg
    if err > max_step:
      self.lead_deg += max_step
    elif err < -max_step:
      self.lead_deg -= max_step
    else:
      self.lead_deg = target
    self.lead_deg = _clamp(self.lead_deg, -LEAD_ANGLE_MAX_DEG, LEAD_ANGLE_MAX_DEG)
    if abs(self.lead_deg) < 1e-12:
      self.lead_deg = 0.0
    return self.lead_deg

  def update(
    self,
    desired_angle_deg: float,
    *,
    v_ego: float,
    lat_active: bool,
    steering_pressed: bool = False,
  ) -> float:
    """Return lead-adjusted desired steer angle (deg).

    Pipeline (strictly upstream of EPS limiters):
      1. raw rate = Δdesired / dt
      2. EMA-filter rate (τ = RATE_FILTER_TAU ≈ 1 Hz) — kills 100 Hz jitter
      3. soft-knee deadband on filtered rate
      4. speed-scale × gain → target lead, clamp ±LEAD_ANGLE_MAX_DEG
      5. slew-cap lead toward target (≤ LEAD_SLEW_RATE_DPS) with hold band

    When inactive / driver-steering, returns the unmodified desired angle and
    clears internal state.
    """
    desired_angle_deg = float(desired_angle_deg)
    v_ego = float(v_ego)

    if (not lat_active) or steering_pressed:
      self.reset()
      self.last_reason = "not_lat_active" if not lat_active else "steering_pressed"
      return desired_angle_deg

    speed_scale = speed_lead_scale(v_ego)
    self.last_speed_scale = speed_scale

    if self._prev_desired is None or self.dt <= 1e-9:
      self._prev_desired = desired_angle_deg
      self._rate_filt_dps = 0.0
      self._target_filt = 0.0
      self.lead_deg = 0.0
      self.last_rate_dps = 0.0
      self.last_rate_filt_dps = 0.0
      self.last_reason = "seed"
      return desired_angle_deg

    raw_rate = (desired_angle_deg - float(self._prev_desired)) / self.dt
    self._prev_desired = desired_angle_deg
    self.last_rate_dps = raw_rate

    # First-order EMA on the derivative (τ=0.15 s) — attenuates 100 Hz jitter
    alpha = self._filt_alpha()
    self._rate_filt_dps += alpha * (raw_rate - self._rate_filt_dps)
    self.last_rate_filt_dps = self._rate_filt_dps

    if speed_scale <= 0.0:
      self._target_filt += alpha * (0.0 - self._target_filt)
      self._slew_lead(self._target_filt if abs(self._target_filt) > 1e-9 else 0.0)
      self.last_reason = "speed_tapered"
      return desired_angle_deg + self.lead_deg

    rate_eff = soft_deadband(self._rate_filt_dps)
    if rate_eff == 0.0:
      self._target_filt += alpha * (0.0 - self._target_filt)
      self._slew_lead(self._target_filt if abs(self._target_filt) > 1e-9 else 0.0)
      self.last_reason = "deadband"
      return desired_angle_deg + self.lead_deg

    target = self.lead_gain_s * rate_eff * speed_scale
    target = _clamp(target, -LEAD_ANGLE_MAX_DEG, LEAD_ANGLE_MAX_DEG)
    if not math.isfinite(target):
      target = 0.0
    # Second EMA on the lead target kills residual period-2 ripple from noisy rate.
    # When the instantaneous target is at the hard clamp, snap the filter so the
    # hold band cannot freeze short of ±LEAD_ANGLE_MAX_DEG.
    if abs(target) >= LEAD_ANGLE_MAX_DEG - 1e-12:
      self._target_filt = math.copysign(LEAD_ANGLE_MAX_DEG, target)
    else:
      self._target_filt += alpha * (target - self._target_filt)
      self._target_filt = _clamp(self._target_filt, -LEAD_ANGLE_MAX_DEG, LEAD_ANGLE_MAX_DEG)
    self._slew_lead(self._target_filt)
    self.last_reason = "active"
    return desired_angle_deg + self.lead_deg
