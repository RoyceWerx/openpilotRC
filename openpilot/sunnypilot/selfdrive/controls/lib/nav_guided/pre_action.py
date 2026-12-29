"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

FSD-style Auto pre-action countdown before a nav-guided turn or exit LC fires.

Blinker-confirm stays instant. Auto mode holds 1.5–2.0 s so the driver can
override (brake / opposite blinker / opposing steer) before the desire rises.
"""
from __future__ import annotations

# Midpoint of the 1.5–2.0 s window — long enough to notice, short enough for urban turns
PRE_ACTION_S = 1.75
PRE_ACTION_MIN_S = 1.5
PRE_ACTION_MAX_S = 2.0


class PreActionCountdown:
  """Shared countdown for DesireHelper (gate) and Slowdown (HUD / chime / RiView)."""

  def __init__(self, duration_s: float = PRE_ACTION_S):
    self.duration_s = float(max(PRE_ACTION_MIN_S, min(PRE_ACTION_MAX_S, duration_s)))
    self.remaining_s = 0.0
    self.active = False
    self.ready = False          # countdown completed; action may fire
    self.chime_edge = False     # True for one update when countdown starts

  def reset(self) -> None:
    self.remaining_s = 0.0
    self.active = False
    self.ready = False
    self.chime_edge = False

  def update(self, should_count: bool, dt: float) -> bool:
    """Advance the countdown.

    Returns True when the action is allowed to fire (countdown finished).
    When `should_count` is False the state resets and returns False.
    """
    self.chime_edge = False
    if not should_count:
      self.reset()
      return False

    if self.ready:
      return True

    if not self.active:
      self.active = True
      self.remaining_s = self.duration_s
      self.chime_edge = True
      return False

    self.remaining_s = max(0.0, self.remaining_s - max(dt, 0.0))
    if self.remaining_s <= 1e-9:
      self.remaining_s = 0.0
      self.active = False
      self.ready = True
      return True
    return False

  @property
  def progress(self) -> float:
    """0 → 1 through the countdown (0 when idle)."""
    if self.ready:
      return 1.0
    if not self.active or self.duration_s <= 1e-9:
      return 0.0
    return float(1.0 - self.remaining_s / self.duration_s)
