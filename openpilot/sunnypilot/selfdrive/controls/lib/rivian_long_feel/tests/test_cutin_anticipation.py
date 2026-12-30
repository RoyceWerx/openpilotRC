"""Unit tests for adjacent-lane radar cut-in anticipation (PR #17 fixes)."""
from __future__ import annotations

import pytest

from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.comfort_ceiling import (
  COMFORT_JERK_MAX,
  DT_DEFAULT,
)
from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.cutin_anticipation import (
  CUTIN_ACCEL,
  CUTIN_PERSIST_S,
  CUTIN_V_TRACK_MIN,
  CUTIN_Y_JITTER,
  CUTIN_Y_REL_MIN,
  CutInAnticipation,
  TrackSnapshot,
)

MAX_STEP = COMFORT_JERK_MAX * DT_DEFAULT + 1e-6


@pytest.fixture
def cutin():
  return CutInAnticipation(dt=DT_DEFAULT)


def track(tid: int, *, d_rel: float, y_rel: float, v_rel: float) -> TrackSnapshot:
  return TrackSnapshot(track_id=tid, d_rel=d_rel, y_rel=y_rel, v_rel=v_rel)


def converging_sequence(tid: int = 7, *, y0: float = 2.6, dy: float = 0.08,
                        d_rel: float = 35.0, v_rel: float = -4.0, frames: int = 20,
                        jitter: float = 0.0):
  """Yield tracks whose |yRel| shrinks toward ego; optional single-frame outward jitter."""
  y = y0
  for i in range(frames):
    yi = y
    if jitter and i == frames // 3:
      # One-frame outward blip (radar noise) — must NOT wipe EMA history
      yi = y + jitter
    yield [track(tid, d_rel=d_rel, y_rel=yi, v_rel=v_rel)]
    y = max(CUTIN_Y_REL_MIN + 0.05, y - dy)


def run_frames(c: CutInAnticipation, planned: float, seq, *, v_ego: float = 20.0, **kwargs) -> list[float]:
  outs = []
  for tracks in seq:
    outs.append(c.update(planned, v_ego=v_ego, tracks=tracks, **kwargs))
  return outs


def test_persistence_below_0_3s_rejected(cutin):
  frames = int(0.25 / DT_DEFAULT)
  assert frames * DT_DEFAULT < CUTIN_PERSIST_S
  outs = run_frames(cutin, 0.4, converging_sequence(frames=frames))
  assert not cutin.active
  assert all(o == 0.4 for o in outs)


def test_persistence_at_0_3s_triggers(cutin):
  frames = int(round(CUTIN_PERSIST_S / DT_DEFAULT)) + 12
  outs = run_frames(cutin, 0.4, converging_sequence(frames=frames, dy=0.06))
  assert cutin.active
  assert outs[-1] < 0.4
  assert outs[-1] >= CUTIN_ACCEL - 1e-6


def test_noisy_but_converging_track_confirms(cutin):
  """Single-frame outward jitter < 0.08 m must not wipe the persistence timer."""
  # Jitter exactly at tolerance — one frame outward, then resume inward
  seq = list(converging_sequence(frames=30, dy=0.07, jitter=CUTIN_Y_JITTER * 0.9))
  outs = run_frames(cutin, 0.4, seq)
  assert cutin.active, "EMA tracker should survive sub-jitter outward noise"
  assert outs[-1] < 0.4


def test_clear_outward_divergence_still_resets(cutin):
  # Build some history then diverge clearly for 2+ frames
  y = 2.5
  for _ in range(8):
    cutin.update(0.3, v_ego=20.0, tracks=[track(5, d_rel=40.0, y_rel=y, v_rel=-3.0)])
    y -= 0.06
  # Clear outward beyond jitter for several frames
  for _ in range(6):
    y += 0.15
    cutin.update(0.3, v_ego=20.0, tracks=[track(5, d_rel=40.0, y_rel=y, v_rel=-3.0)])
  # Track memory should be cleared; continue diverging — never confirm
  for _ in range(20):
    y += 0.1
    out = cutin.update(0.3, v_ego=20.0, tracks=[track(5, d_rel=40.0, y_rel=y, v_rel=-3.0)])
  # Either inactive or releasing; must not be holding a confirmed cut-in on a diverging track
  assert cutin.confirmed_track_id is None


def test_oncoming_v_track_rejected(cutin):
  """v_track = vEgo+vRel must be >= 1.5 — oncoming (-17..-20) is rejected."""
  v_ego = 20.0
  # Oncoming: v_rel ≈ -37 → v_track ≈ -17
  y = 2.5
  for _ in range(25):
    out = cutin.update(
      0.3, v_ego=v_ego,
      tracks=[track(3, d_rel=40.0, y_rel=y, v_rel=-(v_ego + 17.0))],
    )
    y -= 0.08
    assert out == 0.3
  assert not cutin.active

  # Borderline below CUTIN_V_TRACK_MIN
  c2 = CutInAnticipation(dt=DT_DEFAULT)
  y = 2.5
  v_rel = CUTIN_V_TRACK_MIN - 0.1 - v_ego  # v_track = 1.4
  for _ in range(25):
    out = c2.update(0.3, v_ego=v_ego, tracks=[track(3, d_rel=40.0, y_rel=y, v_rel=v_rel)])
    y -= 0.08
    assert out == 0.3
  assert not c2.active


def test_stationary_object_rejected(cutin):
  v_ego = 20.0
  y = 2.5
  for _ in range(20):
    out = cutin.update(0.3, v_ego=v_ego, tracks=[track(3, d_rel=25.0, y_rel=y, v_rel=-v_ego)])
    y -= 0.1
    assert out == 0.3
  assert not cutin.active


def test_receding_vehicle_rejected(cutin):
  y = 2.5
  for _ in range(20):
    out = cutin.update(0.3, v_ego=20.0, tracks=[track(4, d_rel=40.0, y_rel=y, v_rel=1.5)])
    y -= 0.1
    assert out == 0.3
  assert not cutin.active


def test_lateral_divergence_rejected(cutin):
  y = 2.0
  for _ in range(20):
    out = cutin.update(0.3, v_ego=20.0, tracks=[track(5, d_rel=40.0, y_rel=y, v_rel=-3.0)])
    y += 0.1
    assert out == 0.3
  assert not cutin.active


def test_outside_lateral_band_ignored(cutin):
  for y_rel in (1.2, 3.8, -1.2, -3.8):
    c = CutInAnticipation(dt=DT_DEFAULT)
    for _ in range(20):
      out = c.update(0.3, v_ego=20.0, tracks=[track(9, d_rel=30.0, y_rel=y_rel, v_rel=-4.0)])
      assert out == 0.3
    assert not c.active


def test_soft_entry_step_bounded(cutin):
  planned = 0.5
  seq = list(converging_sequence(frames=35, dy=0.06))
  prev = planned
  first_engaged = None
  for tracks in seq:
    out = cutin.update(planned, v_ego=20.0, tracks=tracks)
    if out < planned - 1e-6 and first_engaged is None:
      first_engaged = out
      assert planned - out <= MAX_STEP + 1e-9
    if cutin.active:
      assert abs(out - prev) <= MAX_STEP + 1e-9 or out == min(planned, out)
    prev = out
  assert cutin.active
  assert first_engaged is not None


def test_soft_exit_step_bounded(cutin):
  planned = 0.5
  run_frames(cutin, planned, converging_sequence(frames=35, dy=0.06))
  assert cutin.active
  prev = cutin.update(planned, v_ego=20.0, tracks=list(converging_sequence(frames=1))[0])
  for _ in range(50):
    out = cutin.update(planned, v_ego=20.0, tracks=[])
    assert out - prev <= MAX_STEP + 1e-9
    prev = out
  assert not cutin.active
  assert abs(prev - planned) < 1e-4


def test_hard_braking_preserved(cutin):
  run_frames(cutin, 0.5, converging_sequence(frames=35, dy=0.06))
  assert cutin.active
  hard = -2.5
  out = cutin.update(hard, v_ego=20.0, tracks=list(converging_sequence(frames=1))[0])
  assert out == hard


def test_becoming_lead_never_weakens_braking(cutin):
  run_frames(cutin, 0.2, converging_sequence(frames=35, dy=0.06))
  assert cutin.active
  for planned in (-0.5, -1.2, -3.0):
    out = cutin.update(planned, v_ego=18.0, tracks=list(converging_sequence(y0=1.9, frames=1))[0])
    assert out == planned


def test_gas_override_instant_yield(cutin):
  run_frames(cutin, 0.3, converging_sequence(frames=35, dy=0.06))
  assert cutin.active
  out = cutin.update(0.4, v_ego=20.0, tracks=list(converging_sequence(frames=1))[0], gas_pressed=True)
  assert out == 0.4
  assert not cutin.active


def test_stale_radar_instant_yield(cutin):
  run_frames(cutin, 0.3, converging_sequence(frames=35, dy=0.06))
  assert cutin.active
  out = cutin.update(0.4, v_ego=20.0, tracks=list(converging_sequence(frames=1))[0], radar_valid=False)
  assert out == 0.4
  assert not cutin.active


def test_long_active_gate(cutin):
  outs = run_frames(
    cutin, 0.3, converging_sequence(frames=35, dy=0.06), long_active=False,
  )
  assert not cutin.active
  assert all(o == 0.3 for o in outs)


def test_missing_tracks_smooth_release(cutin):
  run_frames(cutin, 0.3, converging_sequence(frames=35, dy=0.06))
  assert cutin.active
  prev = 0.3
  for i in range(int(3.0 / DT_DEFAULT)):
    out = cutin.update(0.3, v_ego=20.0, tracks=[])
    if i > 0:
      assert out - prev <= MAX_STEP + 1e-9
    prev = out
  assert not cutin.active
  assert abs(prev - 0.3) < 1e-4


def test_left_and_right_adjacent_lanes(cutin):
  for sign in (+1.0, -1.0):
    c = CutInAnticipation(dt=DT_DEFAULT)
    y_abs = 2.5
    outs = []
    for _ in range(35):
      outs.append(c.update(0.4, v_ego=22.0, tracks=[track(11, d_rel=32.0, y_rel=y_abs * sign, v_rel=-5.0)]))
      y_abs = max(CUTIN_Y_REL_MIN + 0.05, y_abs - 0.07)
    assert c.active
    assert outs[-1] < 0.4


def test_dict_track_interface_for_replay(cutin):
  y = 2.6
  for _ in range(35):
    cutin.update(
      0.3, v_ego=20.0,
      tracks=[{"trackId": 42, "dRel": 28.0, "yRel": y, "vRel": -4.5}],
    )
    y = max(CUTIN_Y_REL_MIN + 0.05, y - 0.07)
  assert cutin.active
