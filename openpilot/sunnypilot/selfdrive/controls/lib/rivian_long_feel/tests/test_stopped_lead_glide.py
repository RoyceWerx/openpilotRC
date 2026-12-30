"""Unit tests for early regen-first stopped/crawling-lead glide."""
from __future__ import annotations

import pytest

from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.stopped_lead_glide import (
  DT_DEFAULT,
  GLIDE_ACCEL_LIGHT,
  GLIDE_ACCEL_STRONG,
  GLIDE_D_REL_MAX,
  GLIDE_V_LEAD_MAX,
  LeadSnapshot,
  StoppedLeadGlide,
)


@pytest.fixture
def glide():
  return StoppedLeadGlide(dt=DT_DEFAULT)


def lead(*, present=True, d_rel=60.0, v_rel=-15.0, v_lead=0.0):
  return LeadSnapshot(present=present, d_rel=d_rel, v_rel=v_rel, v_lead=v_lead)


def run_until_active(g: StoppedLeadGlide, planned: float, *, v_ego: float, ld: LeadSnapshot,
                     frames: int = 40) -> float:
  out = planned
  for _ in range(frames):
    out = g.update(planned, v_ego=v_ego, lead=ld)
  return out


def test_normal_stopped_lead_eases_regen(glide):
  planned = 0.2  # cruise would still be lightly accelerating
  out = run_until_active(glide, planned, v_ego=15.0, ld=lead(d_rel=70.0, v_rel=-15.0, v_lead=0.0))
  assert glide.active
  assert GLIDE_ACCEL_STRONG - 1e-6 <= out <= GLIDE_ACCEL_LIGHT + 1e-6
  assert out < planned  # strictly pulls accel down (regen)


def test_crawling_lead_also_triggers(glide):
  planned = 0.0
  out = run_until_active(
    glide, planned, v_ego=12.0,
    ld=lead(d_rel=50.0, v_rel=-10.5, v_lead=GLIDE_V_LEAD_MAX - 0.1),
  )
  assert glide.active
  assert out < planned or out <= GLIDE_ACCEL_LIGHT


def test_moving_lead_above_threshold_rejected(glide):
  planned = 0.3
  out = run_until_active(
    glide, planned, v_ego=15.0,
    ld=lead(d_rel=40.0, v_rel=-5.0, v_lead=GLIDE_V_LEAD_MAX + 0.5),
  )
  assert not glide.active
  assert out == planned


def test_beyond_110m_rejected(glide):
  planned = 0.3
  out = run_until_active(
    glide, planned, v_ego=20.0,
    ld=lead(d_rel=GLIDE_D_REL_MAX + 5.0, v_rel=-20.0, v_lead=0.0),
  )
  assert not glide.active
  assert out == planned


def test_not_approaching_rejected(glide):
  planned = 0.1
  # Lead crawling but ego not closing (matched / receding)
  out = run_until_active(
    glide, planned, v_ego=1.0,
    ld=lead(d_rel=40.0, v_rel=0.5, v_lead=1.5),
  )
  assert not glide.active
  assert out == planned


def test_closer_and_faster_closing_is_stronger(glide):
  far = StoppedLeadGlide(dt=DT_DEFAULT)
  near = StoppedLeadGlide(dt=DT_DEFAULT)
  a_far = run_until_active(
    far, 0.2, v_ego=10.0, ld=lead(d_rel=100.0, v_rel=-8.0, v_lead=0.0), frames=60,
  )
  a_near = run_until_active(
    near, 0.2, v_ego=20.0, ld=lead(d_rel=35.0, v_rel=-20.0, v_lead=0.0), frames=60,
  )
  assert far.active and near.active
  assert a_near < a_far  # stronger (more negative) when closer / closing faster
  assert a_near >= GLIDE_ACCEL_STRONG - 1e-6


def test_hard_braking_preserved_via_min(glide):
  # Engage glide first
  run_until_active(glide, 0.2, v_ego=15.0, ld=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0))
  assert glide.active
  # MPC / AEB suddenly asks for hard brake — must pass through unchanged
  hard = -3.5
  out = glide.update(hard, v_ego=15.0, lead=lead(d_rel=25.0, v_rel=-15.0, v_lead=0.0))
  assert out == hard


def test_ttc_tightening_never_softens_plan(glide):
  run_until_active(glide, 0.0, v_ego=18.0, ld=lead(d_rel=55.0, v_rel=-18.0, v_lead=0.0))
  # Planner already decelerating harder than glide band
  planned = -2.0
  out = glide.update(planned, v_ego=18.0, lead=lead(d_rel=30.0, v_rel=-18.0, v_lead=0.0))
  assert out == planned


def test_gas_override_instant_yield(glide):
  run_until_active(glide, 0.2, v_ego=15.0, ld=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0))
  assert glide.active
  planned = 0.5
  out = glide.update(
    planned, v_ego=15.0, lead=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0), gas_pressed=True,
  )
  assert out == planned
  assert not glide.active
  assert glide.blend == 0.0


def test_long_override_instant_yield(glide):
  run_until_active(glide, 0.2, v_ego=15.0, ld=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0))
  out = glide.update(
    0.4, v_ego=15.0, lead=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0), long_override=True,
  )
  assert out == 0.4
  assert not glide.active


def test_lead_loss_instant_yield(glide):
  run_until_active(glide, 0.2, v_ego=15.0, ld=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0))
  assert glide.active
  out = glide.update(0.3, v_ego=15.0, lead=lead(present=False))
  assert out == 0.3
  assert not glide.active
  assert glide.blend == 0.0


def test_stale_radar_instant_yield(glide):
  run_until_active(glide, 0.2, v_ego=15.0, ld=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0))
  out = glide.update(
    0.25, v_ego=15.0, lead=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0), radar_valid=False,
  )
  assert out == 0.25
  assert not glide.active


def test_entry_is_smooth_not_step(glide):
  planned = 0.2
  ld = lead(d_rel=55.0, v_rel=-14.0, v_lead=0.0)
  samples = []
  for _ in range(30):
    samples.append(glide.update(planned, v_ego=14.0, lead=ld))
  # First frame should not already be at full strong regen
  assert samples[0] > GLIDE_ACCEL_STRONG + 0.05
  # Monotone non-increasing while engaging from cruise accel
  assert all(samples[i] >= samples[i + 1] - 1e-9 for i in range(len(samples) - 1))
  assert samples[-1] < samples[0]


def test_never_accelerates_toward_lead(glide):
  """Even if planned is deeply negative, glide must not raise it (min only)."""
  for planned in (-0.1, -0.5, -1.0, -2.5, -3.5):
    g = StoppedLeadGlide(dt=DT_DEFAULT)
    out = run_until_active(
      g, planned, v_ego=16.0, ld=lead(d_rel=40.0, v_rel=-16.0, v_lead=0.0), frames=50,
    )
    assert out <= planned + 1e-9


def test_dict_and_attr_lead_interfaces(glide):
  # Dict interface for offline rlog replay helpers
  planned = 0.1
  out = planned
  for _ in range(40):
    out = glide.update(
      planned, v_ego=12.0,
      lead={"present": True, "dRel": 60.0, "vRel": -12.0, "vLead": 0.0},
    )
  assert glide.active
  assert out < planned
