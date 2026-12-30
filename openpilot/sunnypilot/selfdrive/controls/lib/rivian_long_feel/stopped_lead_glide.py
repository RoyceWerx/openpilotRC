"""Early regen-first stopped/crawling-lead glide for Rivian one-pedal feel.

When ``radarState.leadOne`` is valid and stopped or crawling (``vLead < 2.0``)
inside 110 m while ego is approaching, ease in a smooth ``-0.4`` to ``-1.1``
m/s² regen request earlier than stock MPC would typically demand.

Hard safety rules (never violated):
  * Strictly decel-only: ``min(planned_accel, glide_accel)``
  * Preserve 100% of harder braking / AEB / tight-TTC authority
  * Instant yield on gas override, lead loss, or stale radar
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Planner model tick (20 Hz). Kept as a constant so this module stays free of
# openpilot.common.realtime imports for offline replay / lightweight unit tests.
DT_DEFAULT = 0.05

GLIDE_D_REL_MAX = 110.0  # m — start considering early regen inside this range
GLIDE_D_REL_FULL = 45.0  # m — full glide intensity by this distance
GLIDE_V_LEAD_MAX = 2.0  # m/s — stopped or crawling lead
GLIDE_ACCEL_LIGHT = -0.4  # m/s² — soft entry one-pedal regen
GLIDE_ACCEL_STRONG = -1.1  # m/s² — stronger early regen when close / closing fast
GLIDE_V_CLOSE_FULL = 12.0  # m/s closing speed that saturates closing-speed ramp
GLIDE_ENTRY_TAU_S = 0.55  # s — smooth blend-in time constant
GLIDE_EXIT_TAU_S = 0.35  # s — slightly faster blend-out when conditions soften


def _smoothstep(x: float) -> float:
  x = 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
  return x * x * (3.0 - 2.0 * x)


def _clamp(x: float, lo: float, hi: float) -> float:
  return lo if x < lo else (hi if x > hi else x)


@dataclass(frozen=True)
class LeadSnapshot:
  """Minimal lead view for offline replay (avoids cereal dependency in tests)."""
  present: bool
  d_rel: float
  v_rel: float
  v_lead: float


def lead_from_msg(lead: Any) -> LeadSnapshot:
  """Extract a LeadSnapshot from a cereal LeadData-like object or mapping."""
  if lead is None:
    return LeadSnapshot(False, 0.0, 0.0, 0.0)

  def _g(name: str, alt: str | None = None, default: float = 0.0) -> float:
    if hasattr(lead, name):
      return float(getattr(lead, name))
    if isinstance(lead, dict) and name in lead:
      return float(lead[name])
    if alt is not None:
      if hasattr(lead, alt):
        return float(getattr(lead, alt))
      if isinstance(lead, dict) and alt in lead:
        return float(lead[alt])
    return default

  present = bool(getattr(lead, "present", lead.get("present", False) if isinstance(lead, dict) else False))
  return LeadSnapshot(
    present=present,
    d_rel=_g("dRel", "d_rel"),
    v_rel=_g("vRel", "v_rel"),
    v_lead=_g("vLead", "v_lead"),
  )


class StoppedLeadGlide:
  """Stateful early regen glide behind a stopped/crawling lead.

  Call ``update(planned_accel, ...)`` every planner frame. Returns the
  comfort-blended accel (never greater than ``planned_accel`` when gliding).
  """

  def __init__(self, dt: float = DT_DEFAULT):
    self.dt = float(dt)
    self.active = False
    self.blend = 0.0  # 0..1 smooth engagement
    self.glide_accel = 0.0  # last commanded glide ceiling (≤ 0 when active)
    self.last_reason = "idle"

  def reset(self) -> None:
    self.active = False
    self.blend = 0.0
    self.glide_accel = 0.0
    self.last_reason = "reset"

  def _desired_intensity(self, *, v_ego: float, lead: LeadSnapshot) -> tuple[float, float, str]:
    """Return (intensity 0..1, target_glide_accel ≤ 0, reason)."""
    if not lead.present:
      return 0.0, 0.0, "no_lead"

    if lead.v_lead >= GLIDE_V_LEAD_MAX:
      return 0.0, 0.0, "lead_not_crawling"

    if lead.d_rel <= 0.0 or lead.d_rel > GLIDE_D_REL_MAX:
      return 0.0, 0.0, "out_of_range"

    # Approaching: relative closing (negative vRel) or absolute speed gap
    closing = -lead.v_rel
    if closing < 0.15 and v_ego <= lead.v_lead + 0.15:
      return 0.0, 0.0, "not_approaching"

    # Distance ramp: 0 at GLIDE_D_REL_MAX, 1 at/under GLIDE_D_REL_FULL
    if lead.d_rel <= GLIDE_D_REL_FULL:
      dist_f = 1.0
    else:
      span = GLIDE_D_REL_MAX - GLIDE_D_REL_FULL
      dist_f = _smoothstep((GLIDE_D_REL_MAX - lead.d_rel) / span)

    close_f = _smoothstep(_clamp(closing / GLIDE_V_CLOSE_FULL, 0.0, 1.0))
    # Weight closing speed so far-away slow approaches stay gentle
    intensity = _clamp(dist_f * (0.45 + 0.55 * close_f), 0.0, 1.0)
    target = GLIDE_ACCEL_LIGHT + (GLIDE_ACCEL_STRONG - GLIDE_ACCEL_LIGHT) * intensity
    return intensity, float(target), "glide"

  def update(self, planned_accel: float, *, v_ego: float, lead: Any,
             gas_pressed: bool = False, long_override: bool = False,
             radar_valid: bool = True) -> float:
    """Blend a regen-first glide under the planned accel (decel-only).

    Args:
      planned_accel: accel already selected by cruise/MPC/e2e min-blend.
      v_ego: ego speed (m/s).
      lead: cereal LeadData-like or LeadSnapshot / dict with present/dRel/vRel/vLead.
      gas_pressed / long_override: instant yield (driver has authority).
      radar_valid: False when radarState is stale/invalid → instant yield.

    Returns:
      Comfort-blended accel. Always ``<= planned_accel`` when glide is engaged;
      equal to ``planned_accel`` when yielding or inactive.
    """
    planned = float(planned_accel)

    if gas_pressed or long_override:
      self.reset()
      self.last_reason = "gas_override" if gas_pressed else "long_override"
      return planned

    if not radar_valid:
      self.reset()
      self.last_reason = "stale_radar"
      return planned

    snap = lead if isinstance(lead, LeadSnapshot) else lead_from_msg(lead)
    if not snap.present:
      # Instant yield on lead loss (do not keep coasting regen at a ghost lead)
      self.reset()
      self.last_reason = "lead_lost"
      return planned

    intensity, target_glide, reason = self._desired_intensity(v_ego=float(v_ego), lead=snap)

    # Smooth entry / exit of the blend factor (never an abrupt regen step)
    if intensity > 1e-4:
      alpha = self.dt / (GLIDE_ENTRY_TAU_S + self.dt)
      self.blend = self.blend + alpha * (intensity - self.blend)
      self.active = True
      self.last_reason = reason
    else:
      alpha = self.dt / (GLIDE_EXIT_TAU_S + self.dt)
      self.blend = self.blend + alpha * (0.0 - self.blend)
      if self.blend < 0.02:
        self.blend = 0.0
        self.active = False
        self.glide_accel = 0.0
        self.last_reason = reason
        return planned
      self.last_reason = f"exiting:{reason}"

    # Blended glide ceiling between 0 (no effect) and target_glide
    glide = target_glide * self.blend if intensity > 1e-4 else GLIDE_ACCEL_LIGHT * self.blend
    # Keep glide in the one-pedal regen band even during exit
    glide = _clamp(glide, GLIDE_ACCEL_STRONG, 0.0)
    self.glide_accel = float(glide)

    # Strictly decel-only vs planner — harder braking / tight TTC always wins
    return float(min(planned, glide))
