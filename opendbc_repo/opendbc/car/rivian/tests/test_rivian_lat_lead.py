"""Unit tests for Speed-Scheduled Rivian Lateral Phase-Lead (v7)."""
from __future__ import annotations

import math
import unittest

from opendbc.car.rivian.rivian_lat_lead import (
  DT_DEFAULT,
  LEAD_ANGLE_MAX_DEG,
  LEAD_GAIN_S,
  RATE_DEADBAND_DPS,
  RivianLatLead,
  V_LEAD_OFF_HI,
  V_LEAD_OFF_LO,
  soft_deadband,
  speed_lead_scale,
)
from opendbc.car.rivian.values import CarControllerParams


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


class TestSoftDeadband(unittest.TestCase):
  def test_inside_deadband_is_zero(self):
    assert soft_deadband(0.0) == 0.0
    assert soft_deadband(RATE_DEADBAND_DPS) == 0.0
    assert soft_deadband(-RATE_DEADBAND_DPS) == 0.0
    assert soft_deadband(1.5) == 0.0

  def test_excess_passed(self):
    assert soft_deadband(RATE_DEADBAND_DPS + 3.0) == 3.0
    assert soft_deadband(-(RATE_DEADBAND_DPS + 5.0)) == -5.0


class TestRivianLatLeadNominal(unittest.TestCase):
  def test_seed_frame_no_lead(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    out = lead.update(10.0, v_ego=10.0, lat_active=True, steering_pressed=False)
    assert out == 10.0
    assert lead.lead_deg == 0.0

  def test_active_mid_speed_turn_applies_lead(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    # Seed
    lead.update(0.0, v_ego=12.0, lat_active=True)
    # Step desired angle: 0 → 5 deg in one frame = 500 deg/s raw rate
    # After deadband: 500 - 2 = 498; lead = 0.10 * 498 = 49.8 → clamped to 3.0
    out = lead.update(5.0, v_ego=12.0, lat_active=True)
    assert out == 5.0 + LEAD_ANGLE_MAX_DEG
    assert lead.lead_deg == LEAD_ANGLE_MAX_DEG

  def test_gentle_rate_produces_proportional_lead(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    angle = 0.0
    lead.update(angle, v_ego=10.0, lat_active=True)
    # 10 deg/s desired rate → excess 8 → lead = 0.10 * 8 = 0.8
    rate = 10.0
    angle += rate * DT_DEFAULT
    out = lead.update(angle, v_ego=10.0, lat_active=True)
    expected_lead = LEAD_GAIN_S * (rate - RATE_DEADBAND_DPS)
    assert abs(lead.lead_deg - expected_lead) < 1e-9
    assert abs(out - (angle + expected_lead)) < 1e-9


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
    # 1.5 deg/s < 2.0 deadband
    angle += 1.5 * DT_DEFAULT
    out = lead.update(angle, v_ego=12.0, lat_active=True)
    assert out == angle
    assert lead.lead_deg == 0.0
    assert lead.last_reason == "deadband"

  def test_exactly_at_deadband_zero(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    lead.update(0.0, v_ego=12.0, lat_active=True)
    out = lead.update(RATE_DEADBAND_DPS * DT_DEFAULT, v_ego=12.0, lat_active=True)
    assert lead.lead_deg == 0.0
    assert out == RATE_DEADBAND_DPS * DT_DEFAULT


class TestHardClamp(unittest.TestCase):
  def test_lead_never_exceeds_3_deg(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    lead.update(0.0, v_ego=10.0, lat_active=True)
    # Extreme rate
    out = lead.update(90.0, v_ego=10.0, lat_active=True)
    assert abs(lead.lead_deg) <= LEAD_ANGLE_MAX_DEG + 1e-12
    assert out == 90.0 + math.copysign(LEAD_ANGLE_MAX_DEG, lead.lead_deg)

  def test_negative_clamp(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    lead.update(0.0, v_ego=10.0, lat_active=True)
    out = lead.update(-90.0, v_ego=10.0, lat_active=True)
    assert lead.lead_deg == -LEAD_ANGLE_MAX_DEG
    assert out == -90.0 - LEAD_ANGLE_MAX_DEG


class TestSafetyZeroEffect(unittest.TestCase):
  def test_not_lat_active_passthrough(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    lead.update(0.0, v_ego=10.0, lat_active=True)
    lead.update(5.0, v_ego=10.0, lat_active=True)
    assert lead.lead_deg != 0.0
    out = lead.update(20.0, v_ego=10.0, lat_active=False)
    assert out == 20.0
    assert lead.lead_deg == 0.0
    assert lead.last_reason == "not_lat_active"

  def test_steering_pressed_passthrough_and_reset(self):
    lead = RivianLatLead(dt=DT_DEFAULT)
    lead.update(0.0, v_ego=10.0, lat_active=True)
    lead.update(5.0, v_ego=10.0, lat_active=True)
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
    # Lead clamp is far inside STEER_ANGLE_MAX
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
