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
    out, zc = apply_rivian_vdm_accel(
      0.15, long_active=False, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=0.0,
    )
    assert out == 0.15  # base cmd only, no FF
    assert zc is False

  def test_ff_disabled_on_standstill_hold(self):
    out, zc = apply_rivian_vdm_accel(
      -0.2, long_active=True, standstill_hold=True,
      gas_pressed=False, brake_pressed=False, prev_accel_out=-0.2,
    )
    assert out == -0.2
    assert zc is False

  def test_ff_disabled_on_pedal_override(self):
    for gas, brake in ((True, False), (False, True), (True, True)):
      out, zc = apply_rivian_vdm_accel(
        0.15, long_active=True, standstill_hold=False,
        gas_pressed=gas, brake_pressed=brake, prev_accel_out=0.0,
      )
      assert out == 0.15
      assert zc is False

  def test_accel_min_max_hard_clamp_preserved(self):
    out_hi, _ = apply_rivian_vdm_accel(
      CarControllerParams.ACCEL_MAX, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=0.0,
    )
    assert out_hi == CarControllerParams.ACCEL_MAX

    out_lo, _ = apply_rivian_vdm_accel(
      CarControllerParams.ACCEL_MIN, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=0.0,
    )
    assert out_lo == CarControllerParams.ACCEL_MIN

    out_hard, _ = apply_rivian_vdm_accel(
      -3.5, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=-1.0,
    )
    assert out_hard == CarControllerParams.ACCEL_MIN

  def test_hard_brake_not_weakened_vs_cmd(self):
    for cmd in (-2.0, -2.5, -3.0, -3.5):
      out, _ = apply_rivian_vdm_accel(
        cmd, long_active=True, standstill_hold=False,
        gas_pressed=False, brake_pressed=False, prev_accel_out=0.0,
      )
      assert out == cmd

  def test_active_cruise_applies_positive_ff(self):
    out, zc = apply_rivian_vdm_accel(
      0.15, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=0.15,
    )
    expected = 0.15 + rivian_vdm_feedforward_offset(0.15)
    assert abs(out - expected) < 1e-9
    assert zc is False

  def test_zero_cross_multi_frame_relative_ramp(self):
    """-0.1922 → +0.05 must ramp from prev at <= RATE*dt/tick — no 45 m/s³ jump, no 1-frame snap."""
    dt = CarControllerParams.VDM_CTRL_DT
    rate = CarControllerParams.VDM_ZERO_CROSS_UP_JERK
    step = rate * dt
    prev = -0.1922
    desired_cmd = 0.05
    target = desired_cmd + rivian_vdm_feedforward_offset(desired_cmd)
    zc = False
    outs = []
    for _ in range(40):
      out, zc = apply_rivian_vdm_accel(
        desired_cmd, long_active=True, standstill_hold=False,
        gas_pressed=False, brake_pressed=False, prev_accel_out=prev, zc_slewing=zc, dt=dt,
      )
      # Relative step from prev — never a fixed +0.015 from zero
      assert out <= prev + step + 1e-9, f"jump {out - prev} > {step}"
      assert (out - prev) / dt <= rate + 1e-6
      outs.append(out)
      prev = out
      if abs(out - target) < 1e-6 or not zc:
        break

    # First frame must start from -0.1922, not jump to +0.015
    assert abs(outs[0] - (-0.1922 + step)) < 1e-9
    assert outs[0] < 0.0  # still negative after first tick from -0.1922
    assert len(outs) > 2  # multi-frame, not 1-frame snap
    assert abs(outs[-1] - target) < 1e-6

  def test_zero_cross_slews_past_015_all_the_way_to_target(self):
    """-0.19 → +0.29 must keep latch past +0.15 and reach target with no jump."""
    dt = CarControllerParams.VDM_CTRL_DT
    rate = CarControllerParams.VDM_ZERO_CROSS_UP_JERK
    step = rate * dt
    prev = -0.19
    desired_cmd = 0.17  # + FF ≈ 0.12 → target ≈ 0.29
    target = desired_cmd + rivian_vdm_feedforward_offset(desired_cmd)
    assert target >= 0.28  # above the old 0.15 early-clear trap
    zc = False
    crossed_015 = False
    while True:
      out, zc = apply_rivian_vdm_accel(
        desired_cmd, long_active=True, standstill_hold=False,
        gas_pressed=False, brake_pressed=False, prev_accel_out=prev, zc_slewing=zc, dt=dt,
      )
      assert out <= prev + step + 1e-9
      assert (out - prev) / dt <= rate + 1e-6
      if prev < 0.15 <= out:
        crossed_015 = True
        # Latch must still be active at/just past +0.15 if target is higher
        if out < target - 1e-6:
          assert zc is True, "must not early-clear at +0.15 while target is higher"
      prev = out
      if abs(out - target) < 1e-6:
        break
      assert zc is True  # stay armed until target reached
    assert crossed_015
    assert abs(prev - target) < 1e-6
    assert zc is False

  def test_zero_cross_braking_clears_latch_immediately(self):
    """Any downward braking mid-slew clears latch and passes through with zero delay."""
    dt = CarControllerParams.VDM_CTRL_DT
    prev = -0.4
    out, zc = apply_rivian_vdm_accel(
      0.2, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=prev, zc_slewing=False, dt=dt,
    )
    assert zc is True
    assert out == prev + CarControllerParams.VDM_ZERO_CROSS_UP_JERK * dt

    # Mid-slew hard brake
    brake_cmd = -2.5
    out2, zc2 = apply_rivian_vdm_accel(
      brake_cmd, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=out, zc_slewing=zc, dt=dt,
    )
    assert zc2 is False
    assert out2 == brake_cmd  # FF is 0 at hard brake; zero delay

  def test_decel_never_rate_limited(self):
    prev = 0.2
    cmd = -2.5
    out, zc = apply_rivian_vdm_accel(
      cmd, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=prev,
    )
    assert out == cmd
    assert zc is False

    prev = -0.3
    cmd = -1.8
    out, zc = apply_rivian_vdm_accel(
      cmd, long_active=True, standstill_hold=False,
      gas_pressed=False, brake_pressed=False, prev_accel_out=prev,
    )
    expected = cmd + rivian_vdm_feedforward_offset(cmd)
    assert abs(out - expected) < 1e-9
    assert zc is False


if __name__ == "__main__":
  unittest.main()
