"""Unit tests for early regen-first stopped/crawling-lead glide (PR #17 fixes)."""
from __future__ import annotations

import pytest

from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.comfort_ceiling import (
  COMFORT_JERK_MAX,
  DT_DEFAULT,
)
from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.stopped_lead_glide import (
  GLIDE_ACCEL_LIGHT,
  GLIDE_ACCEL_STRONG,
  GLIDE_D_REL_MAX,
  GLIDE_V_EGO_MIN,
  GLIDE_V_LEAD_MAX,
  GLIDE_V_LEAD_MIN,
  GLIDE_Y_REL_MAX,
  LEAD_CONFIRM_S,
  LeadSnapshot,
  StoppedLeadGlide,
)

MAX_STEP = COMFORT_JERK_MAX * DT_DEFAULT + 1e-6  # per-frame comfort step bound


@pytest.fixture
def glide():
  return StoppedLeadGlide(dt=DT_DEFAULT)


def lead(*, present=True, d_rel=60.0, y_rel=0.2, v_rel=-15.0, v_lead=0.0):
  return LeadSnapshot(present=present, d_rel=d_rel, y_rel=y_rel, v_rel=v_rel, v_lead=v_lead)


def run_frames(g: StoppedLeadGlide, planned: float, *, v_ego: float, ld: LeadSnapshot,
               frames: int = 40, **kwargs) -> list[float]:
  outs = []
  for _ in range(frames):
    outs.append(g.update(planned, v_ego=v_ego, lead=ld, **kwargs))
  return outs


def test_normal_stopped_lead_eases_regen(glide):
  planned = 0.2
  outs = run_frames(glide, planned, v_ego=15.0, ld=lead(d_rel=70.0, v_rel=-15.0, v_lead=0.0), frames=60)
  assert glide.active
  assert outs[-1] < planned
  assert outs[-1] >= GLIDE_ACCEL_STRONG - 1e-6


def test_crawling_lead_also_triggers(glide):
  planned = 0.0
  outs = run_frames(
    glide, planned, v_ego=12.0,
    ld=lead(d_rel=50.0, v_rel=-10.5, v_lead=GLIDE_V_LEAD_MAX - 0.1), frames=60,
  )
  assert glide.active
  assert outs[-1] <= planned + 1e-9


def test_abrupt_entry_step_bounded(glide):
  """First engaged frame must not drop from +1.0 cruise to regen — jerk-limited ceiling."""
  planned = 1.0
  ld = lead(d_rel=55.0, v_rel=-14.0, v_lead=0.0)
  outs = []
  prev = planned
  first_engaged_i = None
  for i in range(60):
    out = glide.update(planned, v_ego=15.0, lead=ld)
    if first_engaged_i is None and out < planned - 1e-6:
      first_engaged_i = i
      # First comfort frame: drop from cruise bounded by jerk cap (not a 1 m/s² step)
      assert planned - out <= MAX_STEP + 1e-9, f"first engage step {planned - out:.3f}"
      assert planned - out < 0.3
    if first_engaged_i is not None:
      assert prev - out <= MAX_STEP + 1e-9, f"frame {i}: step {prev - out:.3f}"
    outs.append(out)
    prev = out
  assert first_engaged_i is not None
  assert outs[-1] < planned
  assert glide.active


def test_abrupt_exit_and_lead_loss_step_bounded(glide):
  planned = 1.0
  ld = lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0)
  outs = run_frames(glide, planned, v_ego=15.0, ld=ld, frames=60)
  assert glide.active
  engaged = outs[-1]
  assert engaged < 0.5

  # Lead loss → smooth upward release, no snap back to +1.0
  prev = engaged
  for i in range(40):
    out = glide.update(planned, v_ego=15.0, lead=lead(present=False))
    assert out - prev <= MAX_STEP + 1e-9, f"up-step {out - prev:.3f}"
    # Also never jump upward by >0.3 in one frame toward cruise
    assert out - prev < 0.3
    prev = out
  assert not glide.active
  assert abs(prev - planned) < 1e-4


def test_flickering_lead_no_command_snap(glide):
  planned = 0.8
  ld = lead(d_rel=55.0, v_rel=-14.0, v_lead=0.0)
  run_frames(glide, planned, v_ego=15.0, ld=ld, frames=50)
  assert glide.active
  base = glide.update(planned, v_ego=15.0, lead=ld)

  # 1-frame lead dropout then return — no >0.3 snap either way
  out_miss = glide.update(planned, v_ego=15.0, lead=lead(present=False))
  assert abs(out_miss - base) <= MAX_STEP + 1e-9

  # Reappear: confirmation must rebuild; ceiling continues smoothly
  prev = out_miss
  for _ in range(int(LEAD_CONFIRM_S / DT_DEFAULT) + 20):
    out = glide.update(planned, v_ego=15.0, lead=ld)
    assert abs(out - prev) <= MAX_STEP + 1e-9
    prev = out


def test_lateral_yrel_gate_rejects_adjacent_stopped(glide):
  planned = 0.63
  # Route 61 seg 5 style: stopped lead at yRel=+2.5 m while launching
  outs = run_frames(
    glide, planned, v_ego=8.0,
    ld=lead(d_rel=40.0, y_rel=GLIDE_Y_REL_MAX + 1.0, v_rel=-8.0, v_lead=0.0), frames=40,
  )
  assert not glide.active
  assert all(o == planned for o in outs)


def test_low_speed_launch_gate(glide):
  planned = 0.63
  outs = run_frames(
    glide, planned, v_ego=0.08,  # standstill / crawl launch
    ld=lead(d_rel=30.0, y_rel=0.3, v_rel=-0.08, v_lead=0.0), frames=40,
  )
  assert not glide.active
  assert all(o == planned for o in outs)

  # Just below threshold still rejected
  outs2 = run_frames(
    StoppedLeadGlide(dt=DT_DEFAULT), planned, v_ego=GLIDE_V_EGO_MIN - 0.1,
    ld=lead(d_rel=30.0, y_rel=0.3, v_rel=-5.0, v_lead=0.0), frames=40,
  )
  assert all(o == planned for o in outs2)


def test_oncoming_vlead_rejected(glide):
  planned = 0.4
  # Large negative vLead (oncoming) must not count as stopped/crawling
  outs = run_frames(
    glide, planned, v_ego=15.0,
    ld=lead(d_rel=50.0, y_rel=0.2, v_rel=-23.0, v_lead=-8.75), frames=40,
  )
  assert not glide.active
  assert all(o == planned for o in outs)

  # Just below GLIDE_V_LEAD_MIN rejected
  outs2 = run_frames(
    StoppedLeadGlide(dt=DT_DEFAULT), planned, v_ego=15.0,
    ld=lead(d_rel=50.0, v_rel=-16.0, v_lead=GLIDE_V_LEAD_MIN - 0.1), frames=40,
  )
  assert all(o == planned for o in outs2)


def test_moving_lead_above_threshold_rejected(glide):
  planned = 0.3
  outs = run_frames(
    glide, planned, v_ego=15.0,
    ld=lead(d_rel=40.0, v_rel=-5.0, v_lead=GLIDE_V_LEAD_MAX + 0.5), frames=40,
  )
  assert not glide.active
  assert all(o == planned for o in outs)


def test_beyond_110m_rejected(glide):
  planned = 0.3
  outs = run_frames(
    glide, planned, v_ego=20.0,
    ld=lead(d_rel=GLIDE_D_REL_MAX + 5.0, v_rel=-20.0, v_lead=0.0), frames=40,
  )
  assert all(o == planned for o in outs)


def test_hard_braking_preserved_instant_bypass(glide):
  run_frames(glide, 0.2, v_ego=15.0, ld=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0), frames=50)
  assert glide.active
  hard = -3.5
  out = glide.update(hard, v_ego=15.0, lead=lead(d_rel=25.0, v_rel=-15.0, v_lead=0.0))
  assert out == hard


def test_ttc_tightening_never_softens_plan(glide):
  run_frames(glide, 0.0, v_ego=18.0, ld=lead(d_rel=55.0, v_rel=-18.0, v_lead=0.0), frames=50)
  planned = -2.0
  out = glide.update(planned, v_ego=18.0, lead=lead(d_rel=30.0, v_rel=-18.0, v_lead=0.0))
  assert out == planned


def test_gas_override_instant_yield(glide):
  run_frames(glide, 0.2, v_ego=15.0, ld=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0), frames=50)
  assert glide.active
  out = glide.update(0.5, v_ego=15.0, lead=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0), gas_pressed=True)
  assert out == 0.5
  assert not glide.active


def test_long_active_gate_passthrough(glide):
  planned = 0.5
  outs = run_frames(
    glide, planned, v_ego=15.0, ld=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0),
    frames=40, long_active=False,
  )
  assert not glide.active
  assert all(o == planned for o in outs)

  # Engage then drop longActive → clean reset
  run_frames(glide, planned, v_ego=15.0, ld=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0), frames=50)
  assert glide.active
  out = glide.update(planned, v_ego=15.0, lead=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0), long_active=False)
  assert out == planned
  assert not glide.active


def test_stale_radar_instant_yield(glide):
  run_frames(glide, 0.2, v_ego=15.0, ld=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0), frames=50)
  out = glide.update(0.25, v_ego=15.0, lead=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0), radar_valid=False)
  assert out == 0.25
  assert not glide.active


def test_one_frame_lead_switch_zero_step(glide):
  """Unconfirmed 1-frame lead appearance must not engage comfort (confirm gate)."""
  planned = 1.0
  out = glide.update(planned, v_ego=15.0, lead=lead(d_rel=50.0, v_rel=-15.0, v_lead=0.0))
  assert out == planned
  assert not glide.active
  # Drop immediately
  out2 = glide.update(planned, v_ego=15.0, lead=lead(present=False))
  assert out2 == planned


def test_never_accelerates_toward_lead(glide):
  for planned in (-0.1, -0.5, -1.0, -2.5, -3.5):
    g = StoppedLeadGlide(dt=DT_DEFAULT)
    outs = run_frames(g, planned, v_ego=16.0, ld=lead(d_rel=40.0, v_rel=-16.0, v_lead=0.0), frames=50)
    assert outs[-1] <= planned + 1e-9


def test_closer_and_faster_closing_is_stronger():
  far = StoppedLeadGlide(dt=DT_DEFAULT)
  near = StoppedLeadGlide(dt=DT_DEFAULT)
  a_far = run_frames(far, 0.2, v_ego=10.0, ld=lead(d_rel=100.0, v_rel=-8.0, v_lead=0.0), frames=80)[-1]
  a_near = run_frames(near, 0.2, v_ego=20.0, ld=lead(d_rel=35.0, v_rel=-20.0, v_lead=0.0), frames=80)[-1]
  assert far.active and near.active
  assert a_near < a_far
  assert a_near >= GLIDE_ACCEL_STRONG - 1e-6


def test_dict_lead_interface_for_replay(glide):
  planned = 0.1
  outs = []
  for _ in range(50):
    outs.append(glide.update(
      planned, v_ego=12.0,
      lead={"present": True, "dRel": 60.0, "yRel": 0.1, "vRel": -12.0, "vLead": 0.0},
    ))
  assert glide.active
  assert outs[-1] < planned


def test_set_dt_propagates_to_comfort_ceiling(glide):
  glide.set_dt(0.02)
  assert glide.dt == 0.02
  assert glide.ceiling.dt == 0.02
