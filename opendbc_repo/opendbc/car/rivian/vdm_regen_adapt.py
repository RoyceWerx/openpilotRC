"""Online Residual-Adapted Rivian VDM Regen Estimator (v7).

Adapts a small, rate-limited delta around PR #16's nominal VDM feedforward
table from the observed ``aEgo`` residual during clean mild regen.

**Critical empirical fact (259,391 Dec 29 R1S carState frames):**
``carState.fuelGauge`` is always ``0.0``, ``charging`` is always ``False``,
``rivian_primary_actuator.dbc`` has no BMS SOC / pack-temp signal, and
``0x1B0`` / ``0x1C0`` are absent from bus 0/1. This estimator **never**
reads or trusts ``fuelGauge`` as SOC — adaptation is residual-only.

Hard safety rules:
  * Strictly ``0.0000`` adaptive delta at hard braking
    (``cmd_accel <= -2.0``; smooth taper to 0 between ``-1.5`` and ``-2.0``)
    so emergency braking / AEB is untouched.
  * Zero effect when disengaged or overridden.
  * Instant freeze on stale ``carState`` (EMA + delta hold).

Pure-Python / numpy — trivially replayable offline against rlog segments.
"""
from __future__ import annotations

import math

# carcontroller / controlsd rate
DT_DEFAULT = 0.01

# Slow residual EMA (seconds) — 20–30 s band; 20 s keeps adapt responsive
# without chasing grade/wind noise once the residual deadband is applied.
TAU_EMA = 20.0

# Adaptive delta hard bounds around PR #16 nominal table (m/s²)
DELTA_MIN = -0.12
DELTA_MAX = 0.12

# Rate limit on adaptive delta (m/s³) — ~1 full-scale travel per ~2.4 s
DELTA_RATE_LIMIT = 0.05

# Soft residual deadband before EMA (m/s²). Minor road-grade / wind noise
# inside ±0.08 never integrates toward the ±0.12 clamp during nominal driving.
RESIDUAL_DEADBAND = 0.08

# Clean mild-regen update gates
V_EGO_MIN = 3.0          # m/s
CMD_REGEN_LO = -1.5      # exclusive — harder than this: no EMA update
CMD_REGEN_HI = -0.2      # exclusive — softer than this: no EMA update

# Hard-brake adaptive kill (m/s²)
HARD_BRAKE_FULL = -2.0   # adaptive forced to exactly 0.0000
HARD_BRAKE_START = -1.5  # begin smooth taper toward 0

# Flat-road gate when pitch is available (rad ≈ 1.7°)
PITCH_FLAT_MAX = 0.03

# Positive residual (weak regen) that maps regen_taper_ratio → 1.0
TAPER_SCALE = 0.12


def _clamp(x: float, lo: float, hi: float) -> float:
  return lo if x < lo else (hi if x > hi else x)


def _smoothstep(x: float) -> float:
  x = _clamp(x, 0.0, 1.0)
  return x * x * (3.0 - 2.0 * x)


def residual_deadband(residual: float, deadband: float = RESIDUAL_DEADBAND) -> float:
  """Soft-knee deadband on aEgo−cmd before EMA (0 inside ±deadband, excess outside)."""
  if residual > deadband:
    return residual - deadband
  if residual < -deadband:
    return residual + deadband
  return 0.0


def hard_brake_adapt_scale(cmd_accel: float) -> float:
  """1.0 above HARD_BRAKE_START, 0.0000 at/below HARD_BRAKE_FULL, smooth between.

  Emergency braking / AEB (cmd <= -2.0) always sees adaptive delta of exactly 0.
  """
  if cmd_accel <= HARD_BRAKE_FULL:
    return 0.0
  if cmd_accel >= HARD_BRAKE_START:
    return 1.0
  # cmd in (-2.0, -1.5): 0 → 1 as cmd rises (becomes less negative)
  t = (cmd_accel - HARD_BRAKE_FULL) / (HARD_BRAKE_START - HARD_BRAKE_FULL)
  return _smoothstep(t)


class VdmRegenAdapt:
  """Stateful online residual adapter for Rivian VDM regen feedforward.

  Output ``adaptive_delta`` is added **around** PR #16's nominal table:

    accel_out = cmd + rivian_vdm_feedforward_offset(cmd) + adaptive_delta

  ``regen_taper_ratio`` ∈ [0, 1]:
    * 0.0 → nominal / strong regen (residual ≤ 0)
    * 1.0 → strongly tapered / weak regen (high residual)
  Suitable for future opview_slim / RiViewRC HUD tick telemetry without
  touching existing cereal schemas.
  """

  def __init__(self, dt: float = DT_DEFAULT, tau: float = TAU_EMA):
    self.dt = float(dt)
    self.tau = float(tau)
    self.residual_ema = 0.0
    self._delta_state = 0.0  # rate-limited pre-taper adaptive state
    self.adaptive_delta = 0.0  # last published (post safety gates)
    self.regen_taper_ratio = 0.0
    self.last_reason = "init"
    self._updating = False

  def set_dt(self, dt: float) -> None:
    self.dt = float(dt)

  def reset(self) -> None:
    self.residual_ema = 0.0
    self._delta_state = 0.0
    self.adaptive_delta = 0.0
    self.regen_taper_ratio = 0.0
    self.last_reason = "reset"
    self._updating = False

  def _alpha(self) -> float:
    # Exact discrete EMA: y += α (x − y), α = 1 − exp(−dt/τ)
    if self.tau <= 1e-9 or self.dt <= 0.0:
      return 1.0
    return 1.0 - math.exp(-self.dt / self.tau)

  def _clean_update_ok(
    self,
    *,
    cmd_accel: float,
    v_ego: float,
    long_active: bool,
    gear_drive: bool,
    gas_pressed: bool,
    brake_pressed: bool,
    long_override: bool,
    pitch: float | None,
  ) -> tuple[bool, str]:
    if not long_active:
      return False, "not_long_active"
    if not gear_drive:
      return False, "not_drive"
    if long_override:
      return False, "long_override"
    if gas_pressed:
      return False, "gas_pressed"
    if brake_pressed:
      return False, "brake_pressed"
    if v_ego < V_EGO_MIN:
      return False, "low_speed"
    if not (CMD_REGEN_LO < cmd_accel < CMD_REGEN_HI):
      return False, "cmd_out_of_mild_regen"
    if pitch is not None and abs(float(pitch)) > PITCH_FLAT_MAX:
      return False, "not_flat"
    return True, "updating"

  def update(
    self,
    *,
    cmd_accel: float,
    a_ego: float,
    v_ego: float,
    long_active: bool,
    gear_drive: bool = True,
    gas_pressed: bool = False,
    brake_pressed: bool = False,
    long_override: bool = False,
    carstate_fresh: bool = True,
    pitch: float | None = None,
  ) -> tuple[float, float]:
    """Update adapter and return ``(adaptive_delta, regen_taper_ratio)``.

    Args:
      cmd_accel: longitudinal accel command **before** VDM FF (m/s²).
      a_ego: measured longitudinal accel (m/s²).
      v_ego: ego speed (m/s).
      long_active: openpilot longitudinal active.
      gear_drive: transmission in Drive.
      gas_pressed / brake_pressed: driver pedals.
      long_override: cruise override (gas-tap / stalk).
      carstate_fresh: False → freeze EMA and delta state instantly.
      pitch: optional road pitch (rad). When provided, EMA only updates on
             near-flat road (``|pitch| <= PITCH_FLAT_MAX``).
    """
    cmd_accel = float(cmd_accel)
    a_ego = float(a_ego)
    v_ego = float(v_ego)

    # Instant freeze on stale carState — hold EMA / delta, still apply safety taper
    if not carstate_fresh:
      self.last_reason = "stale_carstate_freeze"
      self._updating = False
      return self._publish(cmd_accel, long_active=long_active, long_override=long_override)

    ok, reason = self._clean_update_ok(
      cmd_accel=cmd_accel,
      v_ego=v_ego,
      long_active=long_active,
      gear_drive=gear_drive,
      gas_pressed=gas_pressed,
      brake_pressed=brake_pressed,
      long_override=long_override,
      pitch=pitch,
    )
    self.last_reason = reason
    self._updating = ok

    if ok:
      # Expected plant response ≈ cmd once PR #16 nominal FF closes the bias.
      # Remaining residual captures high-SOC / cold-pack / unmodelled regen taper.
      # Sign: residual = aEgo − cmd. Weak regen (aEgo less negative than cmd) →
      # residual > 0 → adaptive_delta < 0 (add decel). Strong regen → opposite.
      residual = residual_deadband(a_ego - cmd_accel)
      alpha = self._alpha()
      self.residual_ema += alpha * (residual - self.residual_ema)

      # Cancel residual: positive residual (weak regen) → negative adaptive delta
      target = _clamp(-self.residual_ema, DELTA_MIN, DELTA_MAX)
      max_step = DELTA_RATE_LIMIT * self.dt
      err = target - self._delta_state
      if err > max_step:
        self._delta_state += max_step
      elif err < -max_step:
        self._delta_state -= max_step
      else:
        self._delta_state = target
      self._delta_state = _clamp(self._delta_state, DELTA_MIN, DELTA_MAX)

    # regen_taper_ratio from residual EMA (weak regen → high ratio)
    self.regen_taper_ratio = _clamp(self.residual_ema / TAPER_SCALE, 0.0, 1.0)

    return self._publish(cmd_accel, long_active=long_active, long_override=long_override)

  def _publish(
    self,
    cmd_accel: float,
    *,
    long_active: bool,
    long_override: bool,
  ) -> tuple[float, float]:
    # Zero effect when disengaged or overridden (internal state frozen above)
    if (not long_active) or long_override:
      self.adaptive_delta = 0.0
      return 0.0, float(self.regen_taper_ratio)

    scale = hard_brake_adapt_scale(cmd_accel)
    # Exact 0.0000 at hard brake — no float fuzz
    if scale <= 0.0:
      self.adaptive_delta = 0.0
      return 0.0, float(self.regen_taper_ratio)

    delta = self._delta_state * scale
    delta = _clamp(delta, DELTA_MIN, DELTA_MAX)
    # Snap exact zero when scale forces it numerically tiny after hard-brake edge
    if abs(delta) < 1e-12:
      delta = 0.0
    self.adaptive_delta = float(delta)
    return self.adaptive_delta, float(self.regen_taper_ratio)
