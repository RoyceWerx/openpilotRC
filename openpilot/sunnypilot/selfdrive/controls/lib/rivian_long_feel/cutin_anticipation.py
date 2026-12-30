"""Adjacent-lane radar cut-in anticipation for Rivian longitudinal comfort.

Tracks converging adjacent-lane ``radarTracks`` with lateral offset
``|yRel| ∈ [1.8, 3.2] m`` whose ``|yRel|`` is shrinking toward ego with
negative ``vRel`` (closing) for ``>= 0.3 s``. When confirmed, softly lifts
throttle with a gentle ``-0.3 m/s²`` regen ceiling before the bumper crosses
the lane line.

Hard safety rules (never violated):
  * Strictly decel-only: ``min(planned_accel, comfort_ceiling)``
  * Never weaken or delay harder braking once the vehicle becomes leadOne
  * Ignore stationary / oncoming (``v_track = vEgo+vRel < 1.5``), receding
    (``vRel >= 0``), and laterally stalled / diverging tracks
  * Noise-tolerant EMA convergence (single-frame jitter does not wipe history)
  * Clean reset when not longActive / gas override / stale radar
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.comfort_ceiling import (
  COMFORT_JERK_MAX,
  ComfortCeiling,
  DT_DEFAULT,
)

CUTIN_Y_REL_MIN = 1.8  # m — inside ego lane is leadOne's job; start adjacent here
CUTIN_Y_REL_MAX = 3.2  # m — beyond ~one lane is ignored
CUTIN_Y_REL_EXIT = 3.5  # m — hysteresis: stay active a bit past entry band
CUTIN_Y_REL_ENTER_LANE = 1.5  # m — once this close laterally, cut-in is "in lane"
CUTIN_PERSIST_S = 0.3  # s — converging evidence required before arming
CUTIN_ACCEL = -0.3  # m/s² — soft regen ceiling while anticipating
CUTIN_V_TRACK_MIN = 1.5  # m/s — same-direction moving traffic only (rejects stationary + oncoming)
CUTIN_Y_JITTER = 0.08  # m — tolerate small outward radar noise without wiping history
CUTIN_OUTWARD_FRAMES = 2  # consecutive clear-outward frames before hard reset
CUTIN_EMA_ALPHA = 0.35  # EMA on |yRel| for noise-tolerant inward tracking
CUTIN_CONFIRM_V_INWARD = 0.25  # m/s — required smoothed inward |y| rate to *arm*
CUTIN_HOLD_V_INWARD = 0.10  # m/s — required ongoing inward |y| rate once confirmed
CUTIN_RAW_INWARD_MIN = 0.02  # m/frame — raw |y| must still be closing (blocks EMA-lag after a jump)
CUTIN_NET_INWARD_MIN = 0.30  # m — net EMA inward over the confirmation window
CUTIN_D_REL_MAX = 55.0  # m — far adjacent drift is not an imminent cut-in
CUTIN_D_REL_MIN = 3.0  # m — ignore bumper/glitch points


@dataclass
class TrackSnapshot:
  track_id: int
  d_rel: float
  y_rel: float
  v_rel: float


@dataclass
class _TrackMemory:
  y_abs: float
  y_ema: float
  y0_ema: float
  converging_s: float  # time spent with confirm-grade inward velocity
  v_inward: float  # latest -d(|y_ema|)/dt (positive = toward ego)
  outward_streak: int
  last_seen_s: float


def tracks_from_msg(points: Iterable[Any] | None) -> list[TrackSnapshot]:
  """Normalize cereal RadarPoint list / dicts / TrackSnapshots for offline replay."""
  out: list[TrackSnapshot] = []
  if not points:
    return out
  for pt in points:
    if isinstance(pt, TrackSnapshot):
      out.append(pt)
      continue

    def _g(name: str, alt: str, default: float = 0.0) -> float:
      if hasattr(pt, name):
        return float(getattr(pt, name))
      if isinstance(pt, dict) and name in pt:
        return float(pt[name])
      if hasattr(pt, alt):
        return float(getattr(pt, alt))
      if isinstance(pt, dict) and alt in pt:
        return float(pt[alt])
      return default

    tid_raw = getattr(pt, "trackId", None)
    if tid_raw is None and isinstance(pt, dict):
      tid_raw = pt.get("trackId", pt.get("track_id", -1))
    try:
      tid = int(tid_raw)
    except (TypeError, ValueError):
      continue

    out.append(TrackSnapshot(
      track_id=tid,
      d_rel=_g("dRel", "d_rel"),
      y_rel=_g("yRel", "y_rel"),
      v_rel=_g("vRel", "v_rel"),
    ))
  return out


class CutInAnticipation:
  """Stateful adjacent-lane cut-in soft regen with EMA persistence + comfort slew."""

  def __init__(self, dt: float = DT_DEFAULT, jerk_max: float = COMFORT_JERK_MAX):
    self.dt = float(dt)
    self.ceiling = ComfortCeiling(dt=self.dt, jerk_max=jerk_max)
    self.active = False
    self.cutin_accel = 0.0
    self.confirmed_track_id: int | None = None
    self.last_reason = "idle"
    self._mem: dict[int, _TrackMemory] = {}
    self._time_s = 0.0
    self._prev_out: float | None = None

  def set_dt(self, dt: float) -> None:
    """Keep planner tick and inner comfort ceiling in sync."""
    self.dt = float(dt)
    self.ceiling.dt = float(dt)

  def reset(self) -> None:
    self.ceiling.reset()
    self.active = False
    self.cutin_accel = 0.0
    self.confirmed_track_id = None
    self.last_reason = "reset"
    self._mem.clear()
    self._prev_out = None

  def _prune_stale(self) -> None:
    stale = [tid for tid, m in self._mem.items() if (self._time_s - m.last_seen_s) > 0.35]
    for tid in stale:
      del self._mem[tid]
    if self.confirmed_track_id is not None and self.confirmed_track_id not in self._mem:
      self.confirmed_track_id = None

  def _update_track(self, v_ego: float, tr: TrackSnapshot) -> bool:
    """Update EMA persistence for one track. True only while actively converging."""
    y_abs = abs(tr.y_rel)
    v_track = float(v_ego) + float(tr.v_rel)
    was_confirmed = self.confirmed_track_id == tr.track_id

    # Hard rejects every frame (do not accumulate persistence)
    if tr.d_rel < CUTIN_D_REL_MIN or tr.d_rel > CUTIN_D_REL_MAX:
      self._mem.pop(tr.track_id, None)
      if was_confirmed:
        self.confirmed_track_id = None
      return False
    # Same-direction moving traffic only — rejects stationary AND oncoming
    if v_track < CUTIN_V_TRACK_MIN:
      self._mem.pop(tr.track_id, None)
      if was_confirmed:
        self.confirmed_track_id = None
      return False
    if tr.v_rel >= 0.0:  # not closing longitudinally
      self._mem.pop(tr.track_id, None)
      if was_confirmed:
        self.confirmed_track_id = None
      return False

    in_entry_band = CUTIN_Y_REL_MIN <= y_abs <= CUTIN_Y_REL_MAX
    in_hysteresis = was_confirmed and CUTIN_Y_REL_ENTER_LANE <= y_abs <= CUTIN_Y_REL_EXIT
    if not (in_entry_band or in_hysteresis):
      self._mem.pop(tr.track_id, None)
      if was_confirmed:
        self.confirmed_track_id = None
      return False

    mem = self._mem.get(tr.track_id)
    if mem is None:
      self._mem[tr.track_id] = _TrackMemory(
        y_abs=y_abs, y_ema=y_abs, y0_ema=y_abs,
        converging_s=0.0, v_inward=0.0, outward_streak=0, last_seen_s=self._time_s,
      )
      return False

    # Noise-tolerant EMA of |yRel| and smoothed inward lateral velocity
    y_ema = CUTIN_EMA_ALPHA * y_abs + (1.0 - CUTIN_EMA_ALPHA) * mem.y_ema
    v_inward = (mem.y_ema - y_ema) / self.dt  # positive ⇒ toward ego
    dy_raw = mem.y_abs - y_abs
    mem.last_seen_s = self._time_s
    mem.v_inward = v_inward

    # Confirm-grade inward requires BOTH EMA rate and raw closing this frame.
    # EMA lag after a one-frame jump otherwise looks like continued inward while flat.
    closing_now = v_inward >= CUTIN_CONFIRM_V_INWARD and dy_raw >= CUTIN_RAW_INWARD_MIN

    if closing_now:
      mem.converging_s += self.dt
      mem.outward_streak = 0
    elif dy_raw <= -CUTIN_Y_JITTER or v_inward < -CUTIN_HOLD_V_INWARD:
      # Clear outward beyond jitter / hold threshold
      mem.outward_streak += 1
      if mem.outward_streak >= CUTIN_OUTWARD_FRAMES:
        self._mem.pop(tr.track_id, None)
        if was_confirmed:
          self.confirmed_track_id = None
        return False
      # else: tolerate brief noise; do not grow converging_s
    else:
      # Flat / stall / weak inward — do not grow timer (EMA lag alone is not enough)
      mem.outward_streak = 0

    mem.y_abs = y_abs
    mem.y_ema = y_ema
    net_inward = mem.y0_ema - mem.y_ema

    if was_confirmed:
      # Ongoing inward required — stall or reverse drops confirmation immediately
      if v_inward >= CUTIN_HOLD_V_INWARD and dy_raw >= -CUTIN_Y_JITTER:
        return True
      self.confirmed_track_id = None
      return False

    # Arm only while still actively closing now (EMA rate + raw), with sustained history
    if mem.converging_s + 1e-9 < CUTIN_PERSIST_S:
      return False
    if not closing_now:  # current/recent inward must still be confirm-grade (no 1-frame blip)
      return False
    if net_inward < CUTIN_NET_INWARD_MIN:
      return False
    return True

  def update(self, planned_accel: float, *, v_ego: float, tracks: Iterable[Any] | None,
             gas_pressed: bool = False, long_override: bool = False,
             radar_valid: bool = True, long_active: bool = True) -> float:
    """Soft cut-in regen ceiling under planned accel (decel-only)."""
    planned = float(planned_accel)
    self._time_s += self.dt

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

    snaps = tracks_from_msg(tracks)
    confirmed: list[TrackSnapshot] = []
    for tr in snaps:
      if self._update_track(float(v_ego), tr):
        confirmed.append(tr)
    self._prune_stale()

    if confirmed:
      best = min(confirmed, key=lambda t: t.d_rel)
      self.confirmed_track_id = best.track_id
      desire = True
      self.last_reason = f"cutin:{best.track_id}"
    else:
      # No flat hold without ongoing inward — drop cleanly and release via ceiling
      if self.confirmed_track_id is not None:
        self.confirmed_track_id = None
      desire = False
      self.last_reason = "no_cutin"

    if desire:
      self.cutin_accel = CUTIN_ACCEL
      seed = self._prev_out if self.ceiling.ceiling is None else None
      out = self.ceiling.update(planned, CUTIN_ACCEL, seed=seed)
    else:
      self.cutin_accel = 0.0
      out = self.ceiling.update(planned, None)

    self.active = self.ceiling.active
    self._prev_out = out
    return float(out)
