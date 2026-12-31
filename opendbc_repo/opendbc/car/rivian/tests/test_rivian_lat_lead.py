"""Unit tests for Speed-Scheduled Rivian Lateral Phase-Lead (v7)."""
from __future__ import annotations

import math
import unittest

from opendbc.car.rivian.rivian_lat_lead import (
  DT_DEFAULT,
  LEAD_ANGLE_MAX_DEG,
  LEAD_GAIN_S,
  LEAD_SLEW_RATE_DPS,
  RATE_DEADBAND_DPS,
  RATE_FILTER_TAU,
  RivianLatLead,
  V_LEAD_OFF_HI,
  V_LEAD_OFF_LO,
  soft_deadband,
  speed_lead_scale,
)
from opendbc.car.rivian.values import CarControllerParams


def _count_sign_reversals(series: list[float], eps: float = 1e-9) -> int:
  """Count times consecutive first-differences change sign (ignore near-zero)."""
  diffs = [series[i + 1] - series[i] for i in range(len(series) - 1)]
  reversals = 0
  prev_sign = 0
  for d in diffs:
    if abs(d) <= eps:
      continue
    s = 1 if d > 0 else -1
    if prev_sign != 0 and s != prev_sign:
      reversals += 1
    prev_sign = s
  return reversals


class TestSpeedLeadScale(unittest.TestCase):
  def test_zero_below_and_at_low_cutoff(self):
    assert speed_lead_scale(0.0) == 0.0
    assert speed_lead_scale(V_LEAD_OFF_LO) == 0.0
    assert speed_lead_scale(2.9) == 0.0

  def test_full_in_mid_band(self):
    for v in (5.0, 10.0, 15.0, 20.0):
      assert speed_lead_scale(v) == 1.0, f"v={v}"

  def test_highway_taper_to_zero(self):
    assert speed_lead_scale(V_LEAD_OFF_HI) == 0.0
    assert speed_lead_scale(30.0) == 0.0
    assert speed_lead_scale(27.0) == 0.0
    s22 = speed_lead_scale(22.0)
    s24 = speed_lead_scale(24.0)
    assert 0.0 < s24 < s22 < 1.0

  def test_smooth_ramp_in(self):
    s1 = speed_lead_scale(3.5)
    s2 = speed_lead_scale(4.0)
    s3 = speed_lead_scale(4.5)
    assert 0.0 < s1 < s2 < s3 < 1.0


class TestUpdatedConstants(unittest.TestCase):
  def test_dec30_tightened_defaults(self):
    assert LEAD_GAIN_S == 0.06
    assert RATE_DEADBAND_DPS == 15.0
    assert RATE_FILTER_TAU == 0.25
    assert LEAD_SLEW_RATE_DPS == 8.0


class TestSoftDeadband(unittest.TestCase):
  def test_inside_deadband_is_zero(self):
    assert soft_deadband(0.0) == 0.0
    assert soft_deadband(RATE_DEADBAND_DPS) == 0.0
    assert soft_deadband(-RATE_DEADBAND_DPS) == 0.0
    assert soft_deadband(3.0) == 0.0
    assert soft_deadband(14.9) == 0.0

  def test_excess_passed_continuously(self):
    assert soft_deadband(RATE_DEADBAND_DPS + 3.0) == 3.0
    assert soft_deadband(-(RATE_DEADBAND_DPS + 5.0)) == -5.0
    # Soft knee: just above deadband is tiny, not a step discontinuity
    assert abs(soft_deadband(RATE_DEADBAND_DPS + 0.01) - 0.01) < 1e-12


class TestRivianLatLeadNominal(unittest.TestCase):
  def test_seed_frame_no_lead(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    out = lead.update(10.0, v_ego=10.0, lat_active=True, steering_pressed=False)
    assert out == 10.0
    assert lead.lead_deg == 0.0

  def test_sustained_mid_speed_turn_slews_toward_clamp(self):
    """Sustained high rate eventually reaches ±3° clamp via filtered+slewed path."""
    lead = RivianLatLead(dt=DT_DEFAULT)
    angle = 0.0
    lead.update(angle, v_ego=12.0, lat_active=True)
    # Need gain*(rate - deadband) >= 3° → rate >= 15 + 3/0.06 = 65 dps
    rate = 80.0
    max_step = LEAD_SLEW_RATE_DPS * DT_DEFAULT + 1e-9
    prev_lead = 0.0
    for _ in range(400):
      angle += rate * DT_DEFAULT
      out = lead.update(angle, v_ego=12.0, lat_active=True)
      assert abs(lead.lead_deg - prev_lead) <= max_step
      assert abs(out - (angle + lead.lead_deg)) < 1e-9
      prev_lead = lead.lead_deg
    assert abs(lead.lead_deg - LEAD_ANGLE_MAX_DEG) < 1e-9

  def test_gentle_rate_produces_proportional_lead_after_settle(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    angle = 0.0
    lead.update(angle, v_ego=10.0, lat_active=True)
    rate = 25.0  # filtered settles near 25; excess = 25 - 15 = 10 → target lead = 0.6
    for _ in range(int(RATE_FILTER_TAU / DT_DEFAULT) * 8):
      angle += rate * DT_DEFAULT
      out = lead.update(angle, v_ego=10.0, lat_active=True)
    expected_lead = LEAD_GAIN_S * (rate - RATE_DEADBAND_DPS)
    # Allow hold-band + filter settle tolerance
    assert abs(lead.lead_deg - expected_lead) < 0.08
    assert abs(out - (angle + lead.lead_deg)) < 1e-9


class TestHighwayTaper(unittest.TestCase):
  def test_highway_speed_lead_is_exactly_zero(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    lead.update(0.0, v_ego=30.0, lat_active=True)
    out = lead.update(8.0, v_ego=30.0, lat_active=True)  # large step
    assert out == 8.0
    assert lead.lead_deg == 0.0
    assert lead.last_reason == "speed_tapered"

  def test_at_25_ms_zero(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    lead.update(0.0, v_ego=V_LEAD_OFF_HI, lat_active=True)
    out = lead.update(5.0, v_ego=V_LEAD_OFF_HI, lat_active=True)
    assert out == 5.0
    assert lead.lead_deg == 0.0


class TestStraightRoadDeadband(unittest.TestCase):
  def test_small_noise_produces_zero_lead(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    angle = 0.0
    lead.update(angle, v_ego=12.0, lat_active=True)
    # 3 deg/s << 15.0 deadband — even after filter settles, lead target is 0
    for _ in range(100):
      angle += 3.0 * DT_DEFAULT
      out = lead.update(angle, v_ego=12.0, lat_active=True)
    assert lead.lead_deg == 0.0
    assert out == angle
    assert lead.last_reason == "deadband"

  def test_exactly_at_deadband_zero(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    angle = 0.0
    lead.update(angle, v_ego=12.0, lat_active=True)
    for _ in range(100):
      angle += RATE_DEADBAND_DPS * DT_DEFAULT
      out = lead.update(angle, v_ego=12.0, lat_active=True)
    assert lead.lead_deg == 0.0
    assert out == angle


class TestHardClampAndSlew(unittest.TestCase):
  def test_lead_never_exceeds_3_deg(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    angle = 0.0
    lead.update(angle, v_ego=10.0, lat_active=True)
    for _ in range(300):
      angle += 80.0 * DT_DEFAULT
      out = lead.update(angle, v_ego=10.0, lat_active=True)
      assert abs(lead.lead_deg) <= LEAD_ANGLE_MAX_DEG + 1e-12
    assert abs(lead.lead_deg - LEAD_ANGLE_MAX_DEG) < 1e-9
    assert abs(out - (angle + LEAD_ANGLE_MAX_DEG)) < 1e-9

  def test_negative_clamp(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    angle = 0.0
    lead.update(angle, v_ego=10.0, lat_active=True)
    for _ in range(300):
      angle -= 80.0 * DT_DEFAULT
      out = lead.update(angle, v_ego=10.0, lat_active=True)
    assert abs(lead.lead_deg - (-LEAD_ANGLE_MAX_DEG)) < 1e-9
    assert abs(out - (angle - LEAD_ANGLE_MAX_DEG)) < 1e-9

  def test_lead_slew_capped_per_tick(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    angle = 0.0
    lead.update(angle, v_ego=10.0, lat_active=True)
    max_step = LEAD_SLEW_RATE_DPS * DT_DEFAULT + 1e-9
    prev = 0.0
    for _ in range(40):
      angle += 50.0 * DT_DEFAULT
      lead.update(angle, v_ego=10.0, lat_active=True)
      assert abs(lead.lead_deg - prev) <= max_step
      prev = lead.lead_deg


class TestNoisyQuantized100Hz(unittest.TestCase):
  def test_noisy_ramp_zero_lead_reversals(self):
    """±0.1° quantization jitter on a smooth 100 Hz ramp must not chatter the lead.

    Replay of unfiltered 100 Hz dθ/dt blew direction reversals from 12 → 8546.
    Filtered + deadbanded + slew-capped lead must produce 0 lead-sign reversals
    and a smooth monotonic lead on a constant-rate ramp.
    """
    lead = RivianLatLead(dt=DT_DEFAULT)
    true_rate = 30.0  # deg/s — above 15 dps deadband after filtering
    n = 500
    leads: list[float] = []
    outs: list[float] = []
    for i in range(n):
      # Smooth ramp + ±0.1° quantization/model jitter (LSB chatter at 100 Hz)
      t = i * DT_DEFAULT
      true_angle = true_rate * t
      jitter = 0.1 if (i % 2 == 0) else -0.1
      noisy = true_angle + jitter
      out = lead.update(noisy, v_ego=12.0, lat_active=True)
      leads.append(lead.lead_deg)
      outs.append(out)

    # Skip seed + filter settle (~3τ) before measuring reversals
    settle = int(3.0 * RATE_FILTER_TAU / DT_DEFAULT) + 5
    settled_leads = leads[settle:]
    assert _count_sign_reversals(settled_leads, eps=1e-6) == 0, (
      f"lead chatter: {_count_sign_reversals(settled_leads, eps=1e-6)} reversals after settle"
    )
    # Lead should be non-negative and eventually near expected steady target
    assert all(x >= -1e-9 for x in settled_leads)
    # Steady target ≈ gain * (30 - 15) = 0.9, within slew/filter/hold tolerance
    assert settled_leads[-1] > 0.5
    assert settled_leads[-1] <= LEAD_ANGLE_MAX_DEG + 1e-9
    # Monotonic non-decreasing lead after settle (hold band freezes residual ripple)
    assert all(settled_leads[i + 1] + 1e-9 >= settled_leads[i]
               for i in range(len(settled_leads) - 1))
    assert len(outs) == n

  def test_pure_jitter_on_straight_road_stays_zero(self):
    """Stationary desired angle with ±0.1° chatter → lead stays 0 (deadband)."""
    lead = RivianLatLead(dt=DT_DEFAULT)
    for i in range(300):
      noisy = 0.1 if (i % 2 == 0) else -0.1
      out = lead.update(noisy, v_ego=12.0, lat_active=True)
      assert abs(lead.lead_deg) < 1e-9
      assert abs(out - noisy) < 1e-9


class TestSafetyZeroEffect(unittest.TestCase):
  def test_not_lat_active_passthrough(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    angle = 0.0
    lead.update(angle, v_ego=10.0, lat_active=True)
    for _ in range(120):
      angle += 40.0 * DT_DEFAULT
      lead.update(angle, v_ego=10.0, lat_active=True)
    assert lead.lead_deg != 0.0
    out = lead.update(20.0, v_ego=10.0, lat_active=False)
    assert out == 20.0
    assert lead.lead_deg == 0.0
    assert lead.last_reason == "not_lat_active"

  def test_steering_pressed_passthrough_and_reset(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    angle = 0.0
    lead.update(angle, v_ego=10.0, lat_active=True)
    for _ in range(120):
      angle += 40.0 * DT_DEFAULT
      lead.update(angle, v_ego=10.0, lat_active=True)
    out = lead.update(20.0, v_ego=10.0, lat_active=True, steering_pressed=True)
    assert out == 20.0
    assert lead.lead_deg == 0.0
    assert lead.last_reason == "steering_pressed"
    # After release, must re-seed (no instant lead from stale prev)
    out2 = lead.update(20.0, v_ego=10.0, lat_active=True, steering_pressed=False)
    assert out2 == 20.0
    assert lead.lead_deg == 0.0


class TestEpsLimitsUntouched(unittest.TestCase):
  def test_angle_limits_constants_unchanged(self):
    """Hard rule: never widen/loosen EPS safety limits."""
    lim = CarControllerParams.ANGLE_LIMITS
    assert lim.STEER_ANGLE_MAX == 500
    assert lim.MAX_ANGLE_RATE == 2.5  # deg/10ms = 250 deg/s
    assert CarControllerParams.STEER_MAX == 250
    assert LEAD_ANGLE_MAX_DEG <= 3.0
    assert LEAD_ANGLE_MAX_DEG < lim.STEER_ANGLE_MAX

  def test_module_does_not_export_limit_mutators(self):
    import opendbc.car.rivian.rivian_lat_lead as mod
    banned = ("STEER_ANGLE_MAX", "MAX_ANGLE_RATE", "MAX_LATERAL_ACCEL", "MAX_LATERAL_JERK")
    for name in dir(mod):
      for b in banned:
        assert b not in name


class TestLowSpeedRamp(unittest.TestCase):
  def test_below_3_ms_zero_lead(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    lead.update(0.0, v_ego=2.0, lat_active=True)
    out = lead.update(10.0, v_ego=2.0, lat_active=True)
    assert out == 10.0
    assert lead.lead_deg == 0.0


if __name__ == "__main__":
  unittest.main()
