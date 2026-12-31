"""Unit tests for Jetlink lag attribution (no GPU / tinygrad).

Drive telemetry (Royce 2022 R1S Gen1, 0000006b--ac3f1203f8): a one-shot camerad
CAM_SYNC stall dropped ~5 frames (~250–300 ms) while Jetson inference stayed
~25 ms, pushing unattributed modelV2.frameDropPerc to ~2.43% and falsely
demoting Jetlink past DROP_LIMIT (0.75%).
"""
from __future__ import annotations

import pytest

from openpilot.selfdrive.modeld.lag_attribution import (
  CAMERA_STALL_RECV_S,
  DROP_FILTER_RC_S,
  FrameDropTrackers,
  HEALTHY_MODEL_EXEC_S,
  MODEL_FRAME_PERIOD_S,
  MODEL_RUN_FREQ,
  WARMUP_FRAMES,
  drop_ratio,
  jetlink_lag_drops,
)

# Jetlink JoiningModelState.DROP_LIMIT — keep in sync with jetlink_repo
DROP_LIMIT = 0.0075


def _warmup(trackers: FrameDropTrackers, model_exec: float = 0.025) -> None:
  for _ in range(WARMUP_FRAMES):
    trackers.update(0, recv_wait_s=0.002, prev_model_execution_time=model_exec)


def test_jetlink_lag_drops_ignores_camera_stall_with_healthy_model():
  assert jetlink_lag_drops(5, recv_wait_s=0.25, prev_model_execution_time=0.025) == 0


def test_jetlink_lag_drops_counts_slow_model_with_short_recv():
  assert jetlink_lag_drops(1, recv_wait_s=0.002, prev_model_execution_time=0.055) == 1


def test_jetlink_lag_drops_counts_when_prev_exec_unknown():
  assert jetlink_lag_drops(5, recv_wait_s=0.25, prev_model_execution_time=None) == 5


def test_jetlink_lag_drops_counts_long_recv_when_model_was_slow():
  # Conservative: unhealthy prior exec still attributes drops to Jetlink
  assert jetlink_lag_drops(2, recv_wait_s=0.25, prev_model_execution_time=0.055) == 2


def test_oneshot_camerad_stall_keeps_modelv2_honest_and_jetlink_at_zero():
  """(a) 1-shot 5-frame camerad stall: modelV2 ≈ 2.43%, Jetlink lag 0.0%."""
  trackers = FrameDropTrackers()
  _warmup(trackers, model_exec=0.025)

  model_v2, jetlink = trackers.update(
    vipc_dropped_frames=5,
    recv_wait_s=0.25,
    prev_model_execution_time=0.025,
  )

  # FirstOrderFilter(0, 10, 1/20): alpha = dt/(rc+dt) ≈ 0.004975; 5 drops → x≈0.024875
  alpha = MODEL_FRAME_PERIOD_S / (DROP_FILTER_RC_S + MODEL_FRAME_PERIOD_S)
  expected_model_v2 = drop_ratio(alpha * 5)
  assert model_v2 == pytest.approx(expected_model_v2, abs=1e-6)
  assert model_v2 == pytest.approx(0.02427, abs=5e-4)  # ~2.43% as on the drive
  assert jetlink == 0.0
  assert jetlink < DROP_LIMIT


def test_sustained_slow_jetson_still_crosses_drop_limit():
  """(b) sustained slow Jetson: 2 lagging 1-frame ticks within ~6.5 s cross 0.0075."""
  trackers = FrameDropTrackers()
  _warmup(trackers, model_exec=0.055)

  # First lagging frame
  model_v2_1, jetlink_1 = trackers.update(1, recv_wait_s=0.002, prev_model_execution_time=0.055)
  assert model_v2_1 == jetlink_1
  assert jetlink_1 < DROP_LIMIT  # one drop forgiven

  # Idle frames (~3 s) — still well inside the ~6.5 s second-drop window
  for _ in range(60):
    trackers.update(0, recv_wait_s=0.002, prev_model_execution_time=0.055)

  model_v2_2, jetlink_2 = trackers.update(1, recv_wait_s=0.002, prev_model_execution_time=0.055)
  assert model_v2_2 == jetlink_2
  assert jetlink_2 > DROP_LIMIT


def test_filter_warmup_zeros_both_ratios():
  trackers = FrameDropTrackers()
  for _ in range(WARMUP_FRAMES):
    model_v2, jetlink = trackers.update(5, recv_wait_s=0.002, prev_model_execution_time=0.055)
    assert model_v2 == 0.0
    assert jetlink == 0.0


def test_reset_warmup_clears_lag_after_handover():
  trackers = FrameDropTrackers()
  _warmup(trackers)
  trackers.update(1, recv_wait_s=0.002, prev_model_execution_time=0.055)
  trackers.reset_warmup()
  model_v2, jetlink = trackers.update(5, recv_wait_s=0.002, prev_model_execution_time=0.055)
  assert model_v2 == 0.0
  assert jetlink == 0.0


def test_thresholds_match_frame_budget():
  assert MODEL_RUN_FREQ == 20
  assert MODEL_FRAME_PERIOD_S == pytest.approx(0.05)
  assert HEALTHY_MODEL_EXEC_S == pytest.approx(0.05)
  assert CAMERA_STALL_RECV_S == pytest.approx(0.1)
