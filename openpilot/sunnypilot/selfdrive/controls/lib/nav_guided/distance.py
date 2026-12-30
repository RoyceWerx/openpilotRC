"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

20 Hz dead-reckoned maneuverDistance between 1 Hz navd ticks.

navd publishes ~1 Hz (~31 m between updates at 70 mph). Between those ticks we
coast the distance with v_ego * dt so slowdown / desire windows don't step.
Fresh ticks re-anchor smoothly. Frozen-distance detection stays on the *raw*
navd samples only — never on the coasted estimate — so a stuck GPS /
dropped rivian_bridge feed still fails safe.

Reroute jumps (e.g. 210 m → 521 m when nav switches streets mid-approach) snap
immediately: the soft re-anchor cap alone can never catch up at city speeds
(coast ~17 m/s while re-anchor adds at most 8 m/s).
"""
from __future__ import annotations

# Soft re-anchor: limit how far a single GPS correction may jump the estimate
# so a one-frame snap doesn't step the slowdown target.
REANCHOR_MAX_STEP_M = 8.0
# Below this error, snap fully to the raw tick (navd is authoritative).
REANCHOR_SNAP_EPS_M = 1.5
# Upward jump larger than this on a fresh tick is a reroute / new maneuver
# distance (not a GPS wiggle). Snap immediately so the estimate can never
# count down to 0 m while the banner already shows hundreds of meters ahead.
REANCHOR_REROUTE_JUMP_M = 40.0


class DeadReckonedDistance:
  """Smooth maneuverDistance at the 20 Hz model/planner rate."""

  def __init__(self):
    self._estimated: float | None = None
    self._last_recv_time: float = -1.0
    self._last_raw: float | None = None
    self._raw_ticks: int = 0
    self._coast_frames: int = 0
    self._did_reroute_jump: bool = False

  def reset(self) -> None:
    self._estimated = None
    self._last_recv_time = -1.0
    self._last_raw = None
    self._raw_ticks = 0
    self._coast_frames = 0
    self._did_reroute_jump = False

  @property
  def estimated(self) -> float | None:
    return self._estimated

  @property
  def last_raw(self) -> float | None:
    return self._last_raw

  @property
  def raw_ticks(self) -> int:
    """Number of fresh navd re-anchors observed (for tests / diagnostics)."""
    return self._raw_ticks

  @property
  def coast_frames(self) -> int:
    return self._coast_frames

  @property
  def last_recv_time(self) -> float:
    return self._last_recv_time

  @property
  def did_reroute_jump(self) -> bool:
    """True when the most recent update() snapped on an upward reroute jump."""
    return self._did_reroute_jump

  def is_new_tick(self, recv_time: float) -> bool:
    return recv_time > 0.0 and recv_time != self._last_recv_time

  def synthesize_recv_time(self, raw_distance: float, jump_eps: float = 0.5) -> float:
    """When SubMaster recv_time isn't available (unit tests), tick on raw jumps."""
    if self._last_raw is None or abs(float(raw_distance) - self._last_raw) >= jump_eps:
      return float(self._raw_ticks + 1)
    return float(self._last_recv_time if self._last_recv_time >= 0.0 else 0.0)

  def update(self, raw_distance: float, v_ego: float, dt: float,
             recv_time: float) -> tuple[float, bool]:
    """Return (distance_m, is_new_raw_tick).

    On a new navd tick (`recv_time` advanced): re-anchor toward `raw_distance`.
    Between ticks: coast with `max(0, est - v_ego * dt)`.
    Invalid raw → reset and return a negative sentinel.

    Upward jumps > REANCHOR_REROUTE_JUMP_M snap immediately (reroute / new
    banner). Callers should check `did_reroute_jump` and reset maneuver latch
    state (frozen / desire window / suppress / pre-action).
    """
    self._did_reroute_jump = False
    if raw_distance is None or not (raw_distance == raw_distance) or raw_distance < 0.0:
      self.reset()
      return -1.0, False

    raw = float(raw_distance)
    v = max(float(v_ego), 0.0)
    step = max(float(dt), 0.0)
    new_tick = self.is_new_tick(recv_time)

    if new_tick:
      prev_raw = self._last_raw
      prev_est = self._estimated
      self._last_recv_time = float(recv_time)
      self._last_raw = raw
      self._raw_ticks += 1
      self._coast_frames = 0
      if self._estimated is None:
        self._estimated = raw
      else:
        # Reroute / new-maneuver distance: snap so soft re-anchor can't fall
        # behind a 210→521 m (or 12→250 m) jump at city speeds.
        jump_from_est = (prev_est is not None) and ((raw - prev_est) > REANCHOR_REROUTE_JUMP_M)
        jump_from_raw = (prev_raw is not None) and ((raw - prev_raw) > REANCHOR_REROUTE_JUMP_M)
        if jump_from_est or jump_from_raw:
          self._estimated = raw
          self._did_reroute_jump = True
        else:
          err = raw - self._estimated
          if abs(err) <= REANCHOR_SNAP_EPS_M:
            self._estimated = raw
          else:
            # Rate-limit large GPS corrections to avoid a stepped decel command
            max_step = max(REANCHOR_MAX_STEP_M, v * step * 4.0)
            if err > max_step:
              self._estimated += max_step
            elif err < -max_step:
              self._estimated -= max_step
            else:
              self._estimated = raw
      return float(max(self._estimated, 0.0)), True

    # Coast between navd ticks
    if self._estimated is None:
      self._estimated = raw
      self._last_raw = raw
    else:
      self._estimated = max(0.0, self._estimated - v * step)
    self._coast_frames += 1
    return float(self._estimated), False
