"""Unit tests for Online Residual-Adapted Rivian VDM Regen Estimator (v7)."""
from __future__ import annotations

import math
import unittest

from opendbc.car.rivian.values import apply_rivian_vdm_accel, rivian_vdm_feedforward_offset
from opendbc.car.rivian.vdm_regen_adapt import (
  CMD_REGEN_HI,
  CMD_REGEN_LO,
  DELTA_MAX,
  DELTA_MIN,
  DELTA_RATE_LIMIT,
  DT_DEFAULT,
  RESIDUAL_DEADBAND,
  TAPER_SCALE,
  TAU_EMA,
  V_EGO_MIN,
  VdmRegenAdapt,
  hard_brake_adapt_scale,
  residual_deadband,
)


def _mild_kwargs(**overrides):
  kw = dict(
    cmd_accel=-0.6,
    a_ego=-0.6,
    v_ego=12.0,
    long_active=True,
    gear_drive=True,
    gas_pressed=False,
    brake_pressed=False,
    long_override=False,
    carstate_fresh=True,
    pitch=0.0,
  )
  kw.update(overrides)
  return kw


class TestHardBrakeScale(unittest.TestCase):
  def test_exact_zero_at_hard_brake(self):
    assert hard_brake_adapt_scale(-2.0) == 0.0
    assert hard_brake_adapt_scale(-2.5) == 0.0
    assert hard_brake_adapt_scale(-3.5) == 0.0

  def test_full_above_start(self):
    assert hard_brake_adapt_scale(-1.5) == 1.0
    assert hard_brake_adapt_scale(-0.5) == 1.0
    assert hard_brake_adapt_scale(0.2) == 1.0

  def test_smooth_taper_between(self):
    s_lo = hard_brake_adapt_scale(-1.9)
    s_mid = hard_brake_adapt_scale(-1.75)
    s_hi = hard_brake_adapt_scale(-1.6)
    assert 0.0 < s_lo < s_mid < s_hi < 1.0


class TestResidualDeadband(unittest.TestCase):
  def test_soft_deadband_helper(self):
    assert residual_deadband(0.0) == 0.0
    assert residual_deadband(RESIDUAL_DEADBAND) == 0.0
    assert residual_deadband(-RESIDUAL_DEADBAND) == 0.0
    assert residual_deadband(0.05) == 0.0
    assert abs(residual_deadband(0.10) - 0.02) < 1e-12
    assert abs(residual_deadband(-0.12) - (-0.04)) < 1e-12

  def test_noise_inside_deadband_never_drifts_to_clamp(self):
    """Road-grade/wind noise ±0.05 must not walk adaptive_delta to ±0.12."""
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    cmd = -0.6
    for i in range(int(TAU_EMA / DT_DEFAULT) * 10):
      noise = 0.05 if (i % 2 == 0) else -0.05
      delta, _ = a.update(**_mild_kwargs(cmd_accel=cmd, a_ego=cmd + noise))
      assert abs(delta) < 0.02, f"noise drifted delta={delta} at frame {i}"
      assert abs(a.residual_ema) < 1e-6
    assert abs(delta) < 1e-4


class TestSignConvention(unittest.TestCase):
  def test_weaker_decel_adaptive_delta_negative(self):
    """High SOC / cold pack: cmd=-0.8, aEgo=-0.5 → residual=+0.3 → adaptive_delta < 0."""
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    cmd = -0.8
    a_ego = -0.5
    assert abs((a_ego - cmd) - 0.3) < 1e-12  # weaker deceleration than commanded
    for _ in range(int(TAU_EMA / DT_DEFAULT) * 3):
      delta, ratio = a.update(**_mild_kwargs(cmd_accel=cmd, a_ego=a_ego))
    assert delta < 0.0, f"weak regen must shift adaptive_delta negative, got {delta}"
    assert delta >= DELTA_MIN - 1e-9
    assert ratio > 0.0
    # Adding negative delta restores more regen around PR #16 table
    nominal = cmd + rivian_vdm_feedforward_offset(cmd)
    assert (nominal + delta) < nominal

  def test_stronger_decel_adaptive_delta_positive(self):
    """Over-strong regen: aEgo more negative than cmd → adaptive_delta > 0."""
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    cmd = -0.5
    a_ego = -0.85  # residual = -0.35 after deadband → -0.27
    assert (a_ego - cmd) < -RESIDUAL_DEADBAND
    for _ in range(int(TAU_EMA / DT_DEFAULT) * 3):
      delta, ratio = a.update(**_mild_kwargs(cmd_accel=cmd, a_ego=a_ego))
    assert delta > 0.0, f"strong regen must shift adaptive_delta positive, got {delta}"
    assert delta <= DELTA_MAX + 1e-9
    assert ratio == 0.0

  def test_hard_brake_stays_exactly_zero_after_adapt(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(int(TAU_EMA / DT_DEFAULT) * 3):
      a.update(**_mild_kwargs(cmd_accel=-0.8, a_ego=-0.5))
    assert a._delta_state < 0.0
    for cmd in (-2.0, -2.5, -3.5):
      delta, _ = a.update(**_mild_kwargs(cmd_accel=cmd, a_ego=cmd, v_ego=20.0))
      assert delta == 0.0000


class TestVdmRegenAdaptNominal(unittest.TestCase):
  def test_zero_residual_stays_near_zero(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(500):
      delta, ratio = a.update(**_mild_kwargs(a_ego=-0.6, cmd_accel=-0.6))
    assert abs(delta) < 1e-4
    assert ratio == 0.0

  def test_weak_regen_residual_adapts_negative(self):
    """High-SOC / cold-pack style: aEgo less negative than cmd → weak regen → negative delta."""
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    cmd = -0.7
    # Plant delivers only -0.4 (weak regen / tapered); residual +0.3 > deadband
    for _ in range(int(TAU_EMA / DT_DEFAULT) * 3):
      delta, ratio = a.update(**_mild_kwargs(cmd_accel=cmd, a_ego=-0.4))
    assert delta < 0.0, f"expected negative adaptive for weak regen, got {delta}"
    assert delta >= DELTA_MIN - 1e-9
    assert ratio > 0.5
    # Around PR #16 table: nominal FF + adaptive
    nominal = cmd + rivian_vdm_feedforward_offset(cmd)
    adapted = nominal + delta
    assert adapted < nominal  # more regen requested

  def test_strong_regen_residual_adapts_positive(self):
    """Over-strong regen: aEgo more negative than cmd → positive adaptive (weaken request)."""
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    cmd = -0.5
    for _ in range(int(TAU_EMA / DT_DEFAULT) * 3):
      delta, ratio = a.update(**_mild_kwargs(cmd_accel=cmd, a_ego=-0.85))
    assert delta > 0.0
    assert delta <= DELTA_MAX + 1e-9
    assert ratio == 0.0  # residual negative → taper ratio 0

  def test_delta_hard_clamped(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    # Huge residual — must stay within ±0.12
    for _ in range(int(TAU_EMA / DT_DEFAULT) * 5):
      delta, _ = a.update(**_mild_kwargs(cmd_accel=-0.8, a_ego=0.5))
    assert DELTA_MIN - 1e-9 <= delta <= DELTA_MAX + 1e-9
    assert abs(delta - DELTA_MIN) < 1e-3 or delta == DELTA_MIN

  def test_rate_limited(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    # Step residual; first frames must not jump full scale
    max_step = DELTA_RATE_LIMIT * DT_DEFAULT + 1e-9
    prev = 0.0
    for i in range(50):
      delta, _ = a.update(**_mild_kwargs(cmd_accel=-0.7, a_ego=0.0))
      assert abs(delta - prev) <= max_step + 1e-9, f"frame {i}: step {delta - prev}"
      prev = delta


class TestHardBrakingZero(unittest.TestCase):
  def test_hard_brake_adaptive_exactly_zero(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    # Build a non-zero adaptive state first
    for _ in range(int(TAU_EMA / DT_DEFAULT) * 3):
      a.update(**_mild_kwargs(cmd_accel=-0.7, a_ego=-0.3))
    assert a._delta_state != 0.0

    for cmd in (-2.0, -2.5, -3.0, -3.5):
      delta, _ = a.update(**_mild_kwargs(cmd_accel=cmd, a_ego=cmd, v_ego=20.0))
      assert delta == 0.0, f"cmd={cmd} delta={delta}"
      assert abs(delta - 0.0000) < 1e-15

  def test_taper_region_partial(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(int(TAU_EMA / DT_DEFAULT) * 3):
      a.update(**_mild_kwargs(cmd_accel=-0.7, a_ego=-0.3))
    internal = a._delta_state
    assert internal != 0.0

    delta, _ = a.update(**_mild_kwargs(cmd_accel=-1.75, a_ego=-1.75, v_ego=15.0))
    scale = hard_brake_adapt_scale(-1.75)
    assert 0.0 < scale < 1.0
    assert abs(delta - internal * scale) < 1e-9

  def test_apply_vdm_with_adapt_hard_brake_untouched(self):
    """AEB / hard brake path: adaptive 0 + FF 0 → exact cmd."""
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(2000):
      a.update(**_mild_kwargs(cmd_accel=-0.6, a_ego=-0.2))
    for cmd in (-2.0, -2.5, -3.5):
      delta, _ = a.update(**_mild_kwargs(cmd_accel=cmd, a_ego=cmd))
      assert delta == 0.0
      out, zc = apply_rivian_vdm_accel(
        cmd, long_active=True, standstill_hold=False,
        gas_pressed=False, brake_pressed=False, prev_accel_out=0.0,
        adaptive_delta=delta,
      )
      assert out == cmd
      assert zc is False


class TestFreezeGates(unittest.TestCase):
  def test_override_zero_effect(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(2000):
      a.update(**_mild_kwargs(cmd_accel=-0.6, a_ego=-0.2))
    assert a._delta_state != 0.0
    frozen = a._delta_state
    delta, _ = a.update(**_mild_kwargs(cmd_accel=-0.6, a_ego=-0.2, long_override=True))
    assert delta == 0.0
    assert a._delta_state == frozen  # internal freeze

  def test_disengaged_zero_effect(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(2000):
      a.update(**_mild_kwargs(cmd_accel=-0.6, a_ego=-0.2))
    frozen = a._delta_state
    delta, _ = a.update(**_mild_kwargs(cmd_accel=-0.6, a_ego=-0.2, long_active=False))
    assert delta == 0.0
    assert a._delta_state == frozen

  def test_brake_pressed_freezes_ema(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(500):
      a.update(**_mild_kwargs(cmd_accel=-0.6, a_ego=-0.3))
    ema_before = a.residual_ema
    for _ in range(200):
      a.update(**_mild_kwargs(cmd_accel=-0.6, a_ego=1.0, brake_pressed=True))
    assert a.residual_ema == ema_before

  def test_gas_pressed_freezes(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(500):
      a.update(**_mild_kwargs(cmd_accel=-0.6, a_ego=-0.3))
    ema_before = a.residual_ema
    a.update(**_mild_kwargs(cmd_accel=-0.6, a_ego=1.0, gas_pressed=True))
    assert a.residual_ema == ema_before

  def test_stale_carstate_instant_freeze(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(500):
      a.update(**_mild_kwargs(cmd_accel=-0.6, a_ego=-0.25))
    ema_before = a.residual_ema
    delta_before = a._delta_state
    for _ in range(100):
      delta, _ = a.update(**_mild_kwargs(cmd_accel=-0.6, a_ego=2.0, carstate_fresh=False))
    assert a.residual_ema == ema_before
    assert a._delta_state == delta_before
    # Still publishes (scaled) held delta while long_active
    assert abs(delta - delta_before) < 1e-9 or delta == delta_before

  def test_not_drive_freezes(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(200):
      a.update(**_mild_kwargs())
    ema = a.residual_ema
    a.update(**_mild_kwargs(a_ego=1.0, gear_drive=False))
    assert a.residual_ema == ema

  def test_low_speed_no_update(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    a.update(**_mild_kwargs(v_ego=V_EGO_MIN - 0.1, a_ego=-0.1))
    assert a.residual_ema == 0.0
    assert a.last_reason == "low_speed"

  def test_cmd_outside_mild_regen_no_update(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    a.update(**_mild_kwargs(cmd_accel=CMD_REGEN_LO, a_ego=-1.0))  # exclusive boundary
    assert a.residual_ema == 0.0
    a.update(**_mild_kwargs(cmd_accel=CMD_REGEN_HI, a_ego=0.0))
    assert a.residual_ema == 0.0
    a.update(**_mild_kwargs(cmd_accel=0.2, a_ego=0.0))
    assert a.residual_ema == 0.0

  def test_pitch_gate_when_available(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    a.update(**_mild_kwargs(a_ego=-0.2, pitch=0.1))  # steep
    assert a.residual_ema == 0.0
    assert a.last_reason == "not_flat"
    # Without pitch: updates
    a2 = VdmRegenAdapt(dt=DT_DEFAULT)
    a2.update(**_mild_kwargs(a_ego=-0.2, pitch=None))
    assert a2.residual_ema != 0.0 or a2._updating


class TestRegenTaperRatio(unittest.TestCase):
  def test_ratio_bounds_and_normalization(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(int(TAU_EMA / DT_DEFAULT) * 4):
      _, ratio = a.update(**_mild_kwargs(cmd_accel=-0.7, a_ego=-0.7 + TAPER_SCALE * 2))
    assert 0.0 <= ratio <= 1.0
    assert ratio == 1.0

  def test_ratio_zero_when_strong_regen(self):
    a = VdmRegenAdapt(dt=DT_DEFAULT)
    for _ in range(2000):
      _, ratio = a.update(**_mild_kwargs(cmd_accel=-0.5, a_ego=-0.9))
    assert ratio == 0.0

  def test_never_reads_fuel_gauge_api(self):
    """Adapter kwargs must not include fuelGauge/SOC — residual-only by design."""
    import inspect
    sig = inspect.signature(VdmRegenAdapt.update)
    names = set(sig.parameters)
    assert "fuelGauge" not in names
    assert "fuel_gauge" not in names
    assert "soc" not in names
    assert "charging" not in names


class TestComposeWithPr16(unittest.TestCase):
  def test_default_adaptive_preserves_pr16(self):
    """adaptive_delta=0 (default) bit-matches PR #16 apply_rivian_vdm_accel."""
    cmd = -0.5
    out0, zc0 = apply_rivian_vdm_accel(
      cmd, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=-0.5,
    )
    out1, zc1 = apply_rivian_vdm_accel(
      cmd, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=-0.5,
      adaptive_delta=0.0,
    )
    assert out0 == out1 == cmd + rivian_vdm_feedforward_offset(cmd)
    assert zc0 is zc1 is False

  def test_adaptive_shifts_around_nominal_table(self):
    cmd = -0.6
    ff = rivian_vdm_feedforward_offset(cmd)
    adapt = -0.05
    out, _ = apply_rivian_vdm_accel(
      cmd, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=cmd,
      adaptive_delta=adapt,
    )
    assert abs(out - (cmd + ff + adapt)) < 1e-9


class TestEmaTimeConstant(unittest.TestCase):
  def test_tau_approximately_20s(self):
    """After ~τ of constant residual, EMA should be ~63% of deadbanded step."""
    a = VdmRegenAdapt(dt=DT_DEFAULT, tau=TAU_EMA)
    residual = 0.20  # raw; deadbanded input = 0.20 - 0.08 = 0.12
    deadbanded = residual_deadband(residual)
    assert abs(deadbanded - 0.12) < 1e-12
    cmd = -0.5
    a_ego = cmd + residual
    n = int(TAU_EMA / DT_DEFAULT)
    for _ in range(n):
      a.update(**_mild_kwargs(cmd_accel=cmd, a_ego=a_ego))
    # 1 - e^-1 ≈ 0.632 of the deadbanded residual
    assert abs(a.residual_ema / deadbanded - (1.0 - math.exp(-1.0))) < 0.02


if __name__ == "__main__":
  unittest.main()
