"""SCC-Vision exit soft-release for LongitudinalPlannerSP handoff to cruise/MPC.

Dec 29 replay of PR #16 found vision_controller soft-release never fired: all 17
active→inactive exits stepped a_target *downward* (+0.5 → a_ego), clearing the
latch. The real upward snap is in longitudinalPlan.aTarget when v_cruise jumps
back to full cruise and MPC asks for resume accel (7.10 m/s³ p95).

This helper:
1) Soft-releases v_target toward cruise (navGuided-style) so MPC does not
   suddenly plan hard accel.
2) Upward-only slews final plan aTarget at EXIT_RELEASE_JERK_MAX.
3) Cancels immediately on downward/braking/override with zero delay.
"""
from __future__ import annotations

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import MIN_V

# Match vision_controller / navGuided smooth-release feel
EXIT_RELEASE_JERK_MAX = 2.0  # m/s^3, upward-only on plan aTarget
EXIT_SOFT_RELEASE_S = 2.5  # s, v_target ease-out toward cruise
EXIT_RELEASE_ACCEL = 0.35  # m/s^2, gentle regain while v ramps


class SccVisionExitRelease:
  """Stateful soft-release when SCC-Vision hands longitudinalPlan back to cruise/MPC."""

  def __init__(self):
    self.releasing = False
    self.a_slewing = False
    self._was_active = False
    self._elapsed_s = 0.0
    self._release_v0 = V_CRUISE_UNSET
    self.prev_plan_a = 0.0
    self.last_plan_a = 0.0  # actual previous longitudinalPlan.aTarget

  def reset(self) -> None:
    self.releasing = False
    self.a_slewing = False
    self._was_active = False
    self._elapsed_s = 0.0
    self._release_v0 = V_CRUISE_UNSET
    self.prev_plan_a = 0.0
    self.last_plan_a = 0.0

  def observe_vision(self, *, vision_active: bool, vision_v_target: float,
                     v_ego: float, v_cruise: float, long_enabled: bool, long_override: bool,
                     arm_release: bool = False) -> None:
    """Call each frame *after* vision.update(). Pass arm_release=True on active→inactive.

    Seeds prev_plan_a from last_plan_a (actual previous longitudinalPlan.aTarget), never from
    vision_controller.a_target — seeding from vision (+0.5) while plan was negative caused
    immediate self-cancel on the exit frame (Dec 29: 0/51594 frames changed).
    """
    if long_override or not long_enabled:
      self.releasing = False
      self.a_slewing = False
      self._was_active = vision_active
      return

    if arm_release or (self._was_active and not vision_active):
      self.releasing = True
      self.a_slewing = True
      self._elapsed_s = 0.0
      if vision_v_target < V_CRUISE_UNSET - 1.0:
        base = vision_v_target
      else:
        base = v_ego
      self._release_v0 = float(max(min(base, v_cruise), v_ego, MIN_V))
      # Seed from actual plan aTarget, not vision leaving accel
      self.prev_plan_a = float(self.last_plan_a)

    self._was_active = vision_active

  def inject_release_target(self, v_cruise: float, v_ego: float) -> tuple[float, float] | None:
    """While releasing, return (v_rel, a_rel) for the sccVision min-blend slot, else None."""
    if not self.releasing:
      return None

    if v_ego + 0.8 >= v_cruise:
      self.releasing = False
      return None

    self._elapsed_s += DT_MDL
    linear = min(1.0, self._elapsed_s / EXIT_SOFT_RELEASE_S)
    progress = 1.0 - (1.0 - linear) ** 3  # ease-out cubic
    v_rel = self._release_v0 + (v_cruise - self._release_v0) * progress
    v_rel = float(min(v_cruise, max(v_rel, v_ego, MIN_V)))
    a_rel = float(EXIT_RELEASE_ACCEL * (1.0 - 0.5 * progress))

    if linear >= 1.0 - 1e-6:
      self.releasing = False

    return v_rel, a_rel

  def slew_plan_a_target(self, a_raw: float, *, long_override: bool = False) -> float:
    """Upward-only jerk limit on final longitudinalPlan.aTarget during/after SCC-V exit.

    CRITICAL: any downward / braking command passes through immediately and cancels.
    Always updates last_plan_a so the next active→inactive edge seeds correctly.
    """
    if long_override:
      self.releasing = False
      self.a_slewing = False
      a_out = float(a_raw)
      self.prev_plan_a = a_out
      self.last_plan_a = a_out
      return a_out

    if self.releasing:
      self.a_slewing = True

    if not self.a_slewing:
      a_out = float(a_raw)
      self.prev_plan_a = a_out
      self.last_plan_a = a_out
      return a_out

    if a_raw < self.prev_plan_a - 1e-9:
      # Downward / braking / lead-car decel: zero delay
      self.releasing = False
      self.a_slewing = False
      a_out = float(a_raw)
      self.prev_plan_a = a_out
      self.last_plan_a = a_out
      return a_out

    max_a = self.prev_plan_a + EXIT_RELEASE_JERK_MAX * DT_MDL
    a_out = float(min(a_raw, max_a))
    if abs(a_out - a_raw) < 1e-4:
      self.a_slewing = False  # converged to uncapped request
    self.prev_plan_a = a_out
    self.last_plan_a = a_out
    return a_out
