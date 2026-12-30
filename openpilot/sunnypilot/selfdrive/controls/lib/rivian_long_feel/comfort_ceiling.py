"""Shared smoothly-slewed comfort accel ceiling (decel-only vs planned).

Used by stopped-lead glide and cut-in anticipation so entry/exit never step
the command, while harder MPC/AEB braking always bypasses instantly via
``min(planned, ceiling)``.
"""
from __future__ import annotations

DT_DEFAULT = 0.05
COMFORT_JERK_MAX = 1.75  # m/s³ — comfortable entry/exit slew (within 1.5–2.0)


class ComfortCeiling:
  """Stateful comfort accel ceiling with bounded jerk.

  * On first engage, seeds from ``planned`` (or optional ``seed``) so frame-1
    never drops from cruise accel to regen in one tick.
  * Slews toward ``target`` at ``COMFORT_JERK_MAX``.
  * Instantly follows any ``planned`` that is already below the ceiling
    (hard-brake / AEB bypass — zero delay on the way down).
  * Output is always ``min(planned, ceiling)``.
  """

  def __init__(self, dt: float = DT_DEFAULT, jerk_max: float = COMFORT_JERK_MAX):
    self.dt = float(dt)
    self.jerk_max = float(jerk_max)
    self.ceiling: float | None = None
    self.active = False

  def reset(self) -> None:
    self.ceiling = None
    self.active = False

  def update(self, planned: float, target: float | None, *, seed: float | None = None) -> float:
    """Slew comfort ceiling and return ``min(planned, ceiling)``.

    Args:
      planned: planner accel this frame.
      target: desired comfort ceiling while engaged, or ``None`` to release
              (slew upward toward ``planned`` then clear).
      seed: value to initialize the ceiling from on first engage (defaults to
            ``planned``). Pass previous output to bridge flicker without a step.
    """
    planned = float(planned)

    if target is None:
      if self.ceiling is None:
        return planned
      # Release: slew upward toward planned, then clear
      max_delta = self.jerk_max * self.dt
      # Still allow instant hard-brake bypass while releasing
      if planned < self.ceiling:
        self.ceiling = planned
      else:
        self.ceiling = min(planned, self.ceiling + max_delta)
      out = min(planned, self.ceiling)
      if self.ceiling >= planned - 1e-4:
        self.reset()
        return planned
      self.active = True
      return float(out)

    target = float(target)
    if self.ceiling is None:
      self.ceiling = float(planned if seed is None else seed)
      self.active = True

    max_delta = self.jerk_max * self.dt
    # Instant downward follow of harder planned braking (never delay AEB)
    if planned < self.ceiling:
      self.ceiling = planned

    if target < self.ceiling:
      self.ceiling = max(target, self.ceiling - max_delta)
    else:
      self.ceiling = min(target, self.ceiling + max_delta)

    self.active = True
    return float(min(planned, self.ceiling))
