"""Early regen-first stopped/crawling-lead glide for Rivian one-pedal feel.

When ``radarState.leadOne`` is valid and stopped or crawling
(``-0.5 <= vLead < 2.0``), in-lane (``|yRel| <= 1.5``), inside 110 m, and ego
is approaching above crawl speed, ease in a smooth ``-0.4`` to ``-1.1`` m/s²
regen request via a jerk-limited comfort ceiling.

Hard safety rules (never violated):
  * Strictly decel-only: ``min(planned_accel, comfort_ceiling)``
  * Preserve 100% of harder braking / AEB / tight-TTC authority (instant downward bypass)
  * Clean reset when not longActive / gas override / stale radar
  * Smooth upward release on lead loss / flicker / fade (no command snap)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.comfort_ceiling import (
  COMFORT_JERK_MAX,
  ComfortCeiling,
  DT_DEFAULT,
)

GLIDE_D_REL_MAX = 110.0  # m — start considering early regen inside this range
GLIDE_D_REL_FULL = 45.0  # m — full glide intensity by this distance
GLIDE_V_LEAD_MAX = 2.0  # m/s — stopped or crawling lead (exclusive upper)
GLIDE_V_LEAD_MIN = -0.5  # m/s — exclude oncoming (large negative vLead)
GLIDE_Y_REL_MAX = 1.5  # m — in-lane lead only
GLIDE_V_EGO_MIN = 2.0  # m/s — no glide during standstill / crawl launch
GLIDE_ACCEL_LIGHT = -0.4  # m/s² — soft entry one-pedal regen
GLIDE_ACCEL_STRONG = -1.1  # m/s² — stronger early regen when close / closing fast
GLIDE_V_CLOSE_FULL = 12.0  # m/s closing speed that saturates closing-speed ramp
LEAD_CONFIRM_S = 0.15  # s — brief presence confirmation (rejects 1-frame switches)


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
  y_rel: float
  v_rel: float
  v_lead: float


def lead_from_msg(lead: Any) -> LeadSnapshot:
  """Extract a LeadSnapshot from a cereal LeadData-like object or mapping."""
  if lead is None:
    return LeadSnapshot(False, 0.0, 0.0, 0.0, 0.0)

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
    y_rel=_g("yRel", "y_rel"),
    v_rel=_g("vRel", "v_rel"),
    v_lead=_g("vLead", "v_lead"),
  )


class StoppedLeadGlide:
  """Stateful early regen glide behind a stopped/crawling in-lane lead."""

  def __init__(self, dt: float = DT_DEFAULT, jerk_max: float = COMFORT_JERK_MAX):
    self.dt = float(dt)
    self.ceiling = ComfortCeiling(dt=self.dt, jerk_max=jerk_max)
    self.confirm_s = 0.0
    self.active = False
    self.glide_accel = 0.0  # last comfort target (≤ 0 when desiring)
    self.last_reason = "idle"
    self._prev_out: float | None = None

  def set_dt(self, dt: float) -> None:
    """Keep planner tick and inner comfort ceiling in sync."""
    self.dt = float(dt)
    self.ceiling.dt = float(dt)

  def reset(self) -> None:
    self.ceiling.reset()
    self.confirm_s = 0.0
    self.active = False
    self.glide_accel = 0.0
    self.last_reason = "reset"
    self._prev_out = None

  def _eligible(self, *, v_ego: float, lead: LeadSnapshot) -> tuple[bool, str]:
    if not lead.present:
      return False, "no_lead"
    if v_ego < GLIDE_V_EGO_MIN:
      return False, "ego_too_slow"
    if abs(lead.y_rel) > GLIDE_Y_REL_MAX:
      return False, "lead_off_lane"
    if lead.v_lead >= GLIDE_V_LEAD_MAX:
      return False, "lead_not_crawling"
    if lead.v_lead < GLIDE_V_LEAD_MIN:
      return False, "lead_oncoming"
    if lead.d_rel <= 0.0 or lead.d_rel > GLIDE_D_REL_MAX:
      return False, "out_of_range"
    closing = -lead.v_rel
    if closing < 0.15 and v_ego <= lead.v_lead + 0.15:
      return False, "not_approaching"
    return True, "ok"

  def _target_glide(self, *, v_ego: float, lead: LeadSnapshot) -> tuple[float, float]:
    """Return (intensity 0..1, target_glide_accel ≤ 0)."""
    closing = -lead.v_rel
    if lead.d_rel <= GLIDE_D_REL_FULL:
      dist_f = 1.0
    else:
      span = GLIDE_D_REL_MAX - GLIDE_D_REL_FULL
      dist_f = _smoothstep((GLIDE_D_REL_MAX - lead.d_rel) / span)
    close_f = _smoothstep(_clamp(closing / GLIDE_V_CLOSE_FULL, 0.0, 1.0))
    intensity = _clamp(dist_f * (0.45 + 0.55 * close_f), 0.0, 1.0)
    target = GLIDE_ACCEL_LIGHT + (GLIDE_ACCEL_STRONG - GLIDE_ACCEL_LIGHT) * intensity
    return intensity, float(target)

  def update(self, planned_accel: float, *, v_ego: float, lead: Any,
             gas_pressed: bool = False, long_override: bool = False,
             radar_valid: bool = True, long_active: bool = True) -> float:
    """Blend a regen-first glide under the planned accel (decel-only)."""
    planned = float(planned_accel)

    if (not long_active) or gas_pressed or long_override:
      self.reset()
      if not long_active:
        self.last_reason = "not_long_active"
      else:
        self.last_reason = "gas_override" if gas_pressed else "long_override"
      self._prev_out = planned
      return planned

    if not radar_valid:
      self.reset()
      self.last_reason = "stale_radar"
      self._prev_out = planned
      return planned

    snap = lead if isinstance(lead, LeadSnapshot) else lead_from_msg(lead)
    eligible, reason = self._eligible(v_ego=float(v_ego), lead=snap)

    if eligible:
      self.confirm_s += self.dt
    else:
      self.confirm_s = 0.0

    confirmed = eligible and self.confirm_s + 1e-9 >= LEAD_CONFIRM_S
    if confirmed:
      _intensity, target = self._target_glide(v_ego=float(v_ego), lead=snap)
      self.glide_accel = target
      self.last_reason = "glide"
      seed = self._prev_out if self.ceiling.ceiling is None else None
      out = self.ceiling.update(planned, target, seed=seed)
    else:
      self.glide_accel = 0.0
      self.last_reason = reason if not eligible else "confirming"
      # Smooth release on lead loss / flicker / not-yet-confirmed (no snap to planned)
      out = self.ceiling.update(planned, None)

    self.active = self.ceiling.active
    self._prev_out = out
    return float(out)
