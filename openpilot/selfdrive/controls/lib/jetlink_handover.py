"""Mid-turn Jetlink fallback steering handover (Level 2 safe).

Smooths the steering-angle command when ``modelV2.big`` drops ``True → False``
while lateral control is active (Jetlink chestnut → local Chronos fallback).

Applied **strictly upstream** of Rivian EPS / ACM rate and angle limiters in
``carcontroller``. This module never touches, widens, or loosens those limits.

Locked UX (100 Hz / ``dt=0.01``):
  * **Phase 1** (``0 → 0.45 s``): cosine blend from the captured pre-fallback
    desired angle into the live fallback target, fed into a ``≤ 75 deg/s``
    slew-rate limiter (``0.75°`` per 10 ms tick).
  * **Phase 2** (``t ≥ 0.45 s``): keep the same slew cap latched until
    ``|cmd - live| ≤ 1.5°``, with a ``1.2 s`` hard timeout.
  * **Instant yield** (same tick): cancel on ``not latActive``,
    ``steeringPressed``, ``brakePressed``, or invalid/stale model.

Trigger only on ``True → False`` while ``latActive`` and the driver is not
overriding. Never activates on ``False → True`` or when ``big`` is constant.
"""
from __future__ import annotations

import math

DT_DEFAULT = 0.01  # controlsd / LatControlAngle rate

# Cosine blend window (s)
BLEND_DURATION_S = 0.45

# Command slew cap during handover (deg/s) → 0.75° per 10 ms tick
HANDOVER_SLEW_DPS = 75.0

# Exit band (deg): release once command is within this of the live target
CONVERGE_DEG = 1.5

# Hard timeout (s): never lag a subsequent turn
HARD_TIMEOUT_S = 1.2


def cosine_blend_weight(t: float, duration: float = BLEND_DURATION_S) -> float:
  """Phase-1 weight on the pre-fallback target.

  ``w = 0.5 * (1 + cos(pi * t / duration))`` — 1.0 at ``t=0``, 0.0 at
  ``t=duration``. Clamped outside the window.
  """
  if duration <= 0.0:
    return 0.0
  if t <= 0.0:
    return 1.0
  if t >= duration:
    return 0.0
  return 0.5 * (1.0 + math.cos(math.pi * t / duration))


class JetlinkHandover:
  """Stateful mid-turn Jetlink ``big True→False`` steering handover."""

  def __init__(self, dt: float = DT_DEFAULT):
    self.dt = float(dt)
    self._prev_big: bool | None = None
    self._last_big_angle_deg: float | None = None
    self._pre_fallback_deg: float | None = None
    self._cmd_deg: float | None = None
    self._t = 0.0
    self.active = False
    self.last_reason = "init"

  def set_dt(self, dt: float) -> None:
    self.dt = float(dt)

  def reset(self) -> None:
    """Full reset — clears tracking and any in-flight handover."""
    self._prev_big = None
    self._last_big_angle_deg = None
    self._pre_fallback_deg = None
    self._cmd_deg = None
    self._t = 0.0
    self.active = False
    self.last_reason = "reset"

  def _cancel(self, reason: str) -> None:
    """Abort an in-flight handover but keep ``big`` edge tracking."""
    self._pre_fallback_deg = None
    self._cmd_deg = None
    self._t = 0.0
    self.active = False
    self.last_reason = reason

  def _slew_toward(self, target: float) -> float:
    assert self._cmd_deg is not None
    max_step = HANDOVER_SLEW_DPS * self.dt
    err = target - self._cmd_deg
    if err > max_step:
      self._cmd_deg += max_step
    elif err < -max_step:
      self._cmd_deg -= max_step
    else:
      self._cmd_deg = target
    return float(self._cmd_deg)

  def update(
    self,
    live_target_deg: float,
    *,
    big: bool,
    lat_active: bool,
    steering_pressed: bool = False,
    brake_pressed: bool = False,
    model_valid: bool = True,
  ) -> float:
    """Return the handover-smoothed desired steer angle (deg).

    When inactive, returns ``live_target_deg`` unchanged.
    """
    live = float(live_target_deg)
    big = bool(big)

    # Instant zero-latency yield — never fight the driver or a dead model.
    if (not lat_active) or steering_pressed or brake_pressed or (not model_valid):
      if not lat_active:
        reason = "not_lat_active"
      elif steering_pressed:
        reason = "steering_pressed"
      elif brake_pressed:
        reason = "brake_pressed"
      else:
        reason = "model_invalid"
      self.reset()
      self.last_reason = reason
      return live

    # Falling-edge detection before updating tracked big-era angle.
    falling = self._prev_big is True and big is False
    if falling and (not self.active):
      pre = self._last_big_angle_deg if self._last_big_angle_deg is not None else live
      self._pre_fallback_deg = float(pre)
      self._cmd_deg = float(pre)
      self._t = 0.0
      self.active = True
      self.last_reason = "start"

    if big:
      self._last_big_angle_deg = live
    self._prev_big = big

    if not self.active:
      self.last_reason = "passthrough"
      return live

    assert self._pre_fallback_deg is not None
    assert self._cmd_deg is not None

    # Hard timeout — release cleanly to the live target (never lag next turn).
    if self._t >= HARD_TIMEOUT_S:
      self._cancel("timeout")
      return live

    # Straight-road / already-close: converge immediately without blend lag.
    if abs(self._cmd_deg - live) <= CONVERGE_DEG:
      self._cancel("converged")
      return live

    if self._t < BLEND_DURATION_S:
      w = cosine_blend_weight(self._t, BLEND_DURATION_S)
      blend_target = w * self._pre_fallback_deg + (1.0 - w) * live
      self.last_reason = "phase1"
    else:
      # Phase 2: slew-only toward live (no snap at the 0.45 s boundary).
      blend_target = live
      self.last_reason = "phase2"

    cmd = self._slew_toward(blend_target)

    # Release once within the converge band. Return ``cmd`` (not a snap to
    # ``live``) so the ≤75 deg/s rate cap holds through the final tick; the
    # residual is ≤ CONVERGE_DEG and the next passthrough tick tracks live.
    if abs(cmd - live) <= CONVERGE_DEG:
      self._cancel("converged")
      return cmd

    self._t += self.dt
    return cmd
