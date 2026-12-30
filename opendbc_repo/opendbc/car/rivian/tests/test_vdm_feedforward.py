"""Unit tests for Rivian VDM regen/accel feedforward + zero-crossing slew (PR #16)."""
import unittest

import numpy as np

from opendbc.car.rivian.values import (
  CarControllerParams,
  apply_rivian_vdm_accel,
  rivian_vdm_feedforward_offset,
)


class TestRivianVdmFeedforward(unittest.TestCase):
  def test_cruise_offset_is_conservative(self):
    # Steady cruise accel ∈ [+0.1, +0.2): measured bias -0.138 → ~+0.12 FF
    for cmd in (0.10, 0.15, 0.20):
      ff = rivian_vdm_feedforward_offset(cmd)
      assert 0.10 <= ff <= 0.14, f"cruise cmd={cmd} ff={ff}"

  def test_light_regen_offset(self):
    # Light regen accel ∈ [-1.0, -0.3): measured bias -0.215 → ~+0.18 FF
    for cmd in (-1.0, -0.7, -0.5, -0.3):
      ff = rivian_vdm_feedforward_offset(cmd)
      assert 0.14 <= ff <= 0.22, f"light regen cmd={cmd} ff={ff}"

  def test_strong_regen_offset_bounded(self):
    # Stronger regen (< -1.0): measured bias -0.360, but keep FF conservative (~0.20)
    ff = rivian_vdm_feedforward_offset(-1.5)
    assert 0.0 < ff <= 0.22

  def test_hard_braking_tapers_to_zero(self):
    assert rivian_vdm_feedforward_offset(-2.0) == 0.0
    assert rivian_vdm_feedforward_offset(-2.5) == 0.0
    assert rivian_vdm_feedforward_offset(CarControllerParams.ACCEL_MIN) == 0.0
    # Just above hard-brake threshold still has positive FF that ramps in
    assert rivian_vdm_feedforward_offset(-1.9) > 0.0

  def test_strict_monotonicity(self):
    # d(cmd_out)/d(cmd_in) >= 0.85 everywhere — zero deadband, zero inversion
    cmds = np.linspace(CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX, 801)
    outs = np.array([c + rivian_vdm_feedforward_offset(c) for c in cmds])
    d_cmd = np.diff(cmds)
    d_out = np.diff(outs)
    slopes = d_out / d_cmd
    assert np.all(slopes >= 0.85 - 1e-9), f"min slope={slopes.min()}"
    assert np.all(np.diff(outs) >= 0.0), "output must be non-decreasing"

  def test_ff_disabled_when_not_long_active(self):
    out = apply_rivian_vdm_accel(
      0.15, long_active=False, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=0.0,
    )
    assert out == 0.15  # base cmd only, no FF

  def test_ff_disabled_on_standstill_hold(self):
    out = apply_rivian_vdm_accel(
      -0.2, long_active=True, standstill_hold=True,
      gas_pressed=False, brake_pressed=False, prev_accel_out=-0.2,
    )
    assert out == -0.2

  def test_ff_disabled_on_pedal_override(self):
    for gas, brake in ((True, False), (False, True), (True, True)):
      out = apply_rivian_vdm_accel(
        0.15, long_active=True, standstill_hold=False,
        gas_pressed=gas, brake_pressed=brake, prev_accel_out=0.0,
      )
      assert out == 0.15

  def test_accel_min_max_hard_clamp_preserved(self):
    # Even with FF, never exceed hard clamps
    out_hi = apply_rivian_vdm_accel(
      CarControllerParams.ACCEL_MAX, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=0.0,
    )
    assert out_hi == CarControllerParams.ACCEL_MAX

    out_lo = apply_rivian_vdm_accel(
      CarControllerParams.ACCEL_MIN, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=0.0,
    )
    assert out_lo == CarControllerParams.ACCEL_MIN

    # Hard brake request with FF path still lands at ACCEL_MIN
    out_hard = apply_rivian_vdm_accel(
      -3.5, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=-1.0,
    )
    assert out_hard == CarControllerParams.ACCEL_MIN

  def test_hard_brake_not_weakened_vs_cmd(self):
    # FF is 0 at <= -2.0, so cmd_out == cmd_in (still clipped)
    for cmd in (-2.0, -2.5, -3.0, -3.5):
      out = apply_rivian_vdm_accel(
        cmd, long_active=True, standstill_hold=False,
        gas_pressed=False, brake_pressed=False, prev_accel_out=0.0,
      )
      assert out == cmd

  def test_active_cruise_applies_positive_ff(self):
    out = apply_rivian_vdm_accel(
      0.15, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=0.15,
    )
    expected = 0.15 + rivian_vdm_feedforward_offset(0.15)
    assert abs(out - expected) < 1e-9

  def test_zero_cross_upward_rate_limit(self):
    # Crossing from regen into accel is rate-limited upward-only
    dt = CarControllerParams.VDM_CTRL_DT
    prev = -0.4
    desired_cmd = 0.2
    out = apply_rivian_vdm_accel(
      desired_cmd, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=prev, dt=dt,
    )
    max_first_pos = CarControllerParams.VDM_ZERO_CROSS_UP_JERK * dt
    assert 0.0 <= out <= max_first_pos + 1e-9
    assert out < desired_cmd + rivian_vdm_feedforward_offset(desired_cmd)

  def test_decel_never_rate_limited(self):
    # Sudden harder braking from cruise or light regen must pass through immediately
    prev = 0.2
    cmd = -2.5
    out = apply_rivian_vdm_accel(
      cmd, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=prev,
    )
    assert out == cmd

    prev = -0.3
    cmd = -1.8
    out = apply_rivian_vdm_accel(
      cmd, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=prev,
    )
    expected = cmd + rivian_vdm_feedforward_offset(cmd)
    assert abs(out - expected) < 1e-9


if __name__ == "__main__":
  unittest.main()
