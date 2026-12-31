"""Attribute camera-frame drops for Jetlink lag demotion vs modelV2 honesty.

modelV2.frameDropPerc must stay 100% honest for selfdrived's modeldLagging
check. Jetlink's JoiningModelState demotes past DROP_LIMIT (0.75%) on
model.frame_drop_ratio — a one-shot camerad IFE sync stall that drops ~5
frames while Jetson inference itself is healthy must not falsely demote, while
sustained model/link lag still hands back cleanly before selfdrived's 1% soft-disable.

Factored here (no GPU / tinygrad) so pytest can exercise the filters directly.
"""
from __future__ import annotations

from openpilot.common.filter_simple import FirstOrderFilter

MODEL_RUN_FREQ = 20
MODEL_FRAME_PERIOD_S = 1.0 / MODEL_RUN_FREQ
# Blocking in vipc recv longer than this with a healthy prior model exec is a
# camerad-upstream stall (IFE sync / clearAndRequeue), not Jetlink lag.
CAMERA_STALL_RECV_S = 2.0 * MODEL_FRAME_PERIOD_S  # 100 ms
# Previous model.run() finished within one frame budget → not the cause of drops.
HEALTHY_MODEL_EXEC_S = MODEL_FRAME_PERIOD_S  # 50 ms
DROP_FILTER_RC_S = 10.0
WARMUP_FRAMES = 10
MAX_COUNTED_DROPS = 10


def jetlink_lag_drops(
  vipc_dropped_frames: int,
  recv_wait_s: float,
  prev_model_execution_time: float | None,
  *,
  camera_stall_recv_s: float = CAMERA_STALL_RECV_S,
  healthy_model_exec_s: float = HEALTHY_MODEL_EXEC_S,
) -> int:
  """How many of this tick's VIPC drops count against Jetlink lag demotion.

  Camera-upstream stalls: modeld blocked in vipc recv for >> one frame while
  the previous model execution was healthy → attribute 0 to Jetlink.
  Genuine model/link lag: short recv, previous exec slow or unknown → count all.
  """
  drops = max(0, int(vipc_dropped_frames))
  if drops == 0:
    return 0
  if prev_model_execution_time is None:
    return drops
  if recv_wait_s > camera_stall_recv_s and prev_model_execution_time <= healthy_model_exec_s:
    return 0
  return drops


def drop_ratio(frames_dropped: float) -> float:
  return frames_dropped / (1.0 + frames_dropped)


class FrameDropTrackers:
  """Dual FirstOrderFilters: honest modelV2 drops vs Jetlink-attributed lag."""

  def __init__(self, model_run_freq: float = MODEL_RUN_FREQ, rc_s: float = DROP_FILTER_RC_S):
    dt = 1.0 / model_run_freq
    self._model_v2 = FirstOrderFilter(0., rc_s, dt)
    self._jetlink = FirstOrderFilter(0., rc_s, dt)
    self.run_count = 0

  def update(
    self,
    vipc_dropped_frames: int,
    recv_wait_s: float,
    prev_model_execution_time: float | None,
  ) -> tuple[float, float]:
    """Return (model_v2_frame_drop_ratio, jetlink_frame_drop_ratio)."""
    raw = min(max(0, int(vipc_dropped_frames)), MAX_COUNTED_DROPS)
    lag = min(
      jetlink_lag_drops(vipc_dropped_frames, recv_wait_s, prev_model_execution_time),
      MAX_COUNTED_DROPS,
    )

    frames_dropped = self._model_v2.update(raw)
    jetlink_dropped = self._jetlink.update(lag)

    if self.run_count < WARMUP_FRAMES:
      self._model_v2.x = 0.
      self._jetlink.x = 0.
      frames_dropped = 0.
      jetlink_dropped = 0.
    self.run_count += 1

    return drop_ratio(frames_dropped), drop_ratio(jetlink_dropped)

  def reset_warmup(self) -> None:
    """modeld restarts the drop-filter warmup after a Jetlink handover."""
    self.run_count = 0
