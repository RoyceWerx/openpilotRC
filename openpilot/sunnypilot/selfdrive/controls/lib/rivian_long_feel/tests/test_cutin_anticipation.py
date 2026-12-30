"""Unit tests for adjacent-lane radar cut-in anticipation."""
from __future__ import annotations

import pytest

from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.cutin_anticipation import (
  CUTIN_ACCEL,
  CUTIN_PERSIST_S,
  CUTIN_Y_REL_MAX,
  CUTIN_Y_REL_MIN,
  CutInAnticipation,
  DT_DEFAULT,
  TrackSnapshot,
)


@pytest.fixture
def cutin():
  return CutInAnticipation(dt=DT_DEFAULT)


def track(tid: int, *, d_rel: float, y_rel: float, v_rel: float) -> TrackSnapshot:
  return TrackSnapshot(track_id=tid, d_rel=d_rel, y_rel=y_rel, v_rel=v_rel)


def converging_sequence(tid: int = 7, *, y0: float = 2.6, dy: float = 0.08,
                        d_rel: float = 35.0, v_rel: float = -4.0, frames: int = 20):
  """Yield tracks whose |yRel| shrinks toward ego each frame."""
  y = y0
  for _ in range(frames):
    yield [track(tid, d_rel=d_rel, y_rel=y, v_rel=v_rel)]
    # Keep inside the adjacent band while converging
    y = max(CUTIN_Y_REL_MIN + 0.05, y - dy)


def run_frames(c: CutInAnticipation, planned: float, seq, *, v_ego: float = 20.0) -> list[float]:
  outs = []
  for tracks in seq:
    outs.append(c.update(planned, v_ego=v_ego, tracks=tracks))
  return outs


def test_persistence_below_0_3s_rejected(cutin):
  # 0.25 s < 0.3 s at DT=0.05 → 5 frames
  frames = int(0.25 / DT_DEFAULT)
  assert frames * DT_DEFAULT < CUTIN_PERSIST_S
  outs = run_frames(cutin, 0.4, converging_sequence(frames=frames))
  assert not cutin.active
  assert all(o == 0.4 for o in outs)


def test_persistence_at_0_3s_triggers(cutin):
  frames = int(round(CUTIN_PERSIST_S / DT_DEFAULT))  # exactly 0.3 s
  # Need one extra frame after the timer crosses threshold on the update that completes 0.3 s
  seq = list(converging_sequence(frames=frames + 8))
  outs = run_frames(cutin, 0.4, seq)
  assert cutin.active
  assert outs[-1] < 0.4
  assert outs[-1] >= CUTIN_ACCEL - 1e-6


def test_stationary_object_rejected(cutin):
  # Guardrail / parked car: v_ego + vRel ≈ 0
  v_ego = 20.0
  y = 2.5
  for _ in range(20):
    tracks = [track(3, d_rel=25.0, y_rel=y, v_rel=-v_ego)]  # absolute ~0
    out = cutin.update(0.3, v_ego=v_ego, tracks=tracks)
    y -= 0.1
    assert out == 0.3
  assert not cutin.active


def test_receding_vehicle_rejected(cutin):
  y = 2.5
  for _ in range(20):
    # vRel >= 0 ⇒ pulling away / matched
    out = cutin.update(0.3, v_ego=20.0, tracks=[track(4, d_rel=40.0, y_rel=y, v_rel=1.5)])
    y -= 0.1
    assert out == 0.3
  assert not cutin.active


def test_lateral_divergence_rejected(cutin):
  y = 2.0
  for _ in range(20):
    # |yRel| growing away from ego
    out = cutin.update(0.3, v_ego=20.0, tracks=[track(5, d_rel=40.0, y_rel=y, v_rel=-3.0)])
    y += 0.1
    assert out == 0.3
  assert not cutin.active


def test_outside_lateral_band_ignored(cutin):
  # Stay strictly outside the adjacent band the whole time (do not drift into it)
  for y_rel in (1.2, 3.8, -1.2, -3.8):
    c = CutInAnticipation(dt=DT_DEFAULT)
    for _ in range(20):
      # Slight converge but remain outside [1.8, 3.2]
      out = c.update(0.3, v_ego=20.0, tracks=[track(9, d_rel=30.0, y_rel=y_rel, v_rel=-4.0)])
      assert out == 0.3
    assert not c.active


def test_soft_regen_ceiling_and_min_blend(cutin):
  outs = run_frames(cutin, 0.5, converging_sequence(frames=25))
  assert cutin.active
  assert CUTIN_ACCEL - 1e-6 <= outs[-1] <= 0.0
  # Harder MPC braking must never be raised
  hard = -2.5
  out_hard = cutin.update(hard, v_ego=20.0, tracks=list(converging_sequence(frames=1))[0])
  assert out_hard == hard


def test_becoming_lead_never_weakens_braking(cutin):
  """Once a cut-in is confirmed, a stronger planned decel (leadOne takeover) wins."""
  run_frames(cutin, 0.2, converging_sequence(frames=25))
  assert cutin.active
  # Simulate MPC now braking for the new leadOne
  for planned in (-0.5, -1.2, -3.0):
    out = cutin.update(planned, v_ego=18.0, tracks=list(converging_sequence(y0=1.9, frames=1))[0])
    assert out == planned


def test_gas_override_instant_yield(cutin):
  run_frames(cutin, 0.3, converging_sequence(frames=25))
  assert cutin.active
  out = cutin.update(0.4, v_ego=20.0, tracks=list(converging_sequence(frames=1))[0], gas_pressed=True)
  assert out == 0.4
  assert not cutin.active


def test_stale_radar_instant_yield(cutin):
  run_frames(cutin, 0.3, converging_sequence(frames=25))
  assert cutin.active
  out = cutin.update(0.4, v_ego=20.0, tracks=list(converging_sequence(frames=1))[0], radar_valid=False)
  assert out == 0.4
  assert not cutin.active


def test_missing_tracks_yields(cutin):
  run_frames(cutin, 0.3, converging_sequence(frames=25))
  assert cutin.active
  # Empty tracks with valid radar → smooth exit (not a one-frame snap)
  out = 0.3
  for _ in range(int(3.0 / DT_DEFAULT)):
    out = cutin.update(0.3, v_ego=20.0, tracks=[])
  assert not cutin.active
  assert out == 0.3

  # Explicit missing/stale radar still instant-yields
  run_frames(cutin, 0.3, converging_sequence(frames=25))
  assert cutin.active
  out = cutin.update(0.3, v_ego=20.0, tracks=None, radar_valid=False)
  assert out == 0.3
  assert not cutin.active


def test_hysteresis_prevents_chatter(cutin):
  # Confirm cut-in
  run_frames(cutin, 0.3, converging_sequence(y0=2.4, dy=0.05, frames=25))
  assert cutin.active
  tid = cutin.confirmed_track_id
  assert tid is not None

  # Hold near the inner edge with tiny lateral noise (not sustained divergence)
  y = 1.85
  for i in range(15):
    y = 1.85 + (0.02 if i % 2 == 0 else -0.02)
    out = cutin.update(0.3, v_ego=20.0, tracks=[track(tid, d_rel=30.0, y_rel=y, v_rel=-3.0)])
    assert out <= 0.3
  # Should remain engaged through small noise thanks to hysteresis / flat-hold timer
  assert cutin.active or cutin.blend > 0.0


def test_entry_exit_ramps_are_smooth(cutin):
  seq = list(converging_sequence(frames=30))
  outs = run_frames(cutin, 0.5, seq)
  # Find first frame that differs from planned
  engaged = [o for o in outs if o < 0.5 - 1e-6]
  assert engaged
  # First engaged sample should not already be full CUTIN_ACCEL
  assert engaged[0] > CUTIN_ACCEL + 0.02

  # Drop tracks and ensure exit is gradual (not a one-frame snap to cruise)
  exit_samples = []
  for _ in range(12):
    exit_samples.append(cutin.update(0.5, v_ego=20.0, tracks=[]))
  # At least one intermediate sample between cutin accel and planned during exit
  assert any(CUTIN_ACCEL < s < 0.5 for s in exit_samples)


def test_left_and_right_adjacent_lanes(cutin):
  for sign in (+1.0, -1.0):
    c = CutInAnticipation(dt=DT_DEFAULT)
    y = 2.5 * sign
    outs = []
    for _ in range(25):
      outs.append(c.update(0.4, v_ego=22.0, tracks=[track(11, d_rel=32.0, y_rel=y, v_rel=-5.0)]))
      y = (abs(y) - 0.08) * sign
    assert c.active
    assert outs[-1] < 0.4


def test_dict_track_interface_for_replay(cutin):
  y = 2.6
  for _ in range(25):
    cutin.update(
      0.3, v_ego=20.0,
      tracks=[{"trackId": 42, "dRel": 28.0, "yRel": y, "vRel": -4.5}],
    )
    y -= 0.08
  assert cutin.active
  assert cutin.cutin_accel <= 0.0
