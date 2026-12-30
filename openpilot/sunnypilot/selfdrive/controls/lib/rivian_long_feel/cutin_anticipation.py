"""Adjacent-lane radar cut-in anticipation for Rivian longitudinal comfort.

Tracks converging adjacent-lane ``radarTracks`` with lateral offset
``|yRel| ∈ [1.8, 3.2] m`` whose ``|yRel|`` is shrinking toward ego with
negative ``vRel`` (closing) for ``>= 0.3 s``. When confirmed, softly lifts
throttle with a gentle ``-0.3 m/s²`` regen ceiling before the bumper crosses
the lane line.

Hard safety rules (never violated):
  * Strictly decel-only: ``min(planned_accel, cutin_accel)``
  * Never weaken or delay harder braking once the vehicle becomes leadOne
  * Ignore stationary objects, receding vehicles, and laterally diverging tracks
  * Persistence filter rejects single-frame radar noise (``< 0.3 s``)
  * Instant yield on gas override or stale/missing radar
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

DT_DEFAULT = 0.05

CUTIN_Y_REL_MIN = 1.8  # m — inside ego lane is leadOne's job; start adjacent here
CUTIN_Y_REL_MAX = 3.2  # m — beyond ~one lane is ignored
CUTIN_Y_REL_EXIT = 3.5  # m — hysteresis: stay active a bit past entry band
CUTIN_Y_REL_ENTER_LANE = 1.5  # m — once this close laterally, cut-in is "in lane"
CUTIN_PERSIST_S = 0.3  # s — converging evidence required before arming
CUTIN_ACCEL = -0.3  # m/s² — soft regen ceiling while anticipating
CUTIN_ENTRY_TAU_S = 0.40  # s — smooth engagement
CUTIN_EXIT_TAU_S = 0.50  # s — smooth release to avoid chatter
CUTIN_STATIONARY_V_ABS = 1.0  # m/s — |v_ego + vRel| below this ⇒ stationary (reject)
CUTIN_LAT_CONV_EPS = 0.02  # m/frame-ish — minimum |y| shrink to count as converging
CUTIN_D_REL_MAX = 80.0  # m — ignore far adjacent clutter
CUTIN_D_REL_MIN = 4.0  # m — ignore bumper/glitch points


def _clamp(x: float, lo: float, hi: float) -> float:
  return lo if x < lo else (hi if x > hi else x)


@dataclass
class TrackSnapshot:
  track_id: int
  d_rel: float
  y_rel: float
  v_rel: float


@dataclass
class _TrackMemory:
  y_abs: float
  converging_s: float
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
  """Stateful adjacent-lane cut-in soft regen with persistence + hysteresis."""

  def __init__(self, dt: float = DT_DEFAULT):
    self.dt = float(dt)
    self.active = False
    self.blend = 0.0
    self.cutin_accel = 0.0
    self.confirmed_track_id: int | None = None
    self.last_reason = "idle"
    self._mem: dict[int, _TrackMemory] = {}
    self._time_s = 0.0

  def reset(self) -> None:
    self.active = False
    self.blend = 0.0
    self.cutin_accel = 0.0
    self.confirmed_track_id = None
    self.last_reason = "reset"
    self._mem.clear()

  def _prune_stale(self) -> None:
    stale = [tid for tid, m in self._mem.items() if (self._time_s - m.last_seen_s) > 0.35]
    for tid in stale:
      del self._mem[tid]
    if self.confirmed_track_id is not None and self.confirmed_track_id not in self._mem:
      self.confirmed_track_id = None

  def _is_stationary(self, v_ego: float, v_rel: float) -> bool:
    return abs(float(v_ego) + float(v_rel)) < CUTIN_STATIONARY_V_ABS

  def _update_track(self, v_ego: float, tr: TrackSnapshot) -> bool:
    """Update persistence for one track. Returns True if this track is confirmed converging."""
    y_abs = abs(tr.y_rel)

    # Hard rejects every frame (do not accumulate persistence)
    if tr.d_rel < CUTIN_D_REL_MIN or tr.d_rel > CUTIN_D_REL_MAX:
      self._mem.pop(tr.track_id, None)
      return False
    if self._is_stationary(v_ego, tr.v_rel):
      self._mem.pop(tr.track_id, None)
      return False
    if tr.v_rel >= 0.0:  # receding or matched speed — not a cut-in threat
      self._mem.pop(tr.track_id, None)
      return False

    # Lateral band with hysteresis for already-confirmed track
    in_entry_band = CUTIN_Y_REL_MIN <= y_abs <= CUTIN_Y_REL_MAX
    in_hysteresis = (
      self.confirmed_track_id == tr.track_id and
      CUTIN_Y_REL_ENTER_LANE <= y_abs <= CUTIN_Y_REL_EXIT
    )
    if not (in_entry_band or in_hysteresis):
      self._mem.pop(tr.track_id, None)
      return False

    mem = self._mem.get(tr.track_id)
    if mem is None:
      self._mem[tr.track_id] = _TrackMemory(y_abs=y_abs, converging_s=0.0, last_seen_s=self._time_s)
      return False

    # Converging: |yRel| shrinking toward ego (and not already past lane center noise)
    dy = mem.y_abs - y_abs  # positive ⇒ moving toward ego
    mem.last_seen_s = self._time_s
    if dy >= CUTIN_LAT_CONV_EPS:
      mem.converging_s += self.dt
    elif dy <= -CUTIN_LAT_CONV_EPS:
      # Laterally diverging — reject
      self._mem.pop(tr.track_id, None)
      return False
    # else: roughly flat lateral — hold timer, don't grow it

    mem.y_abs = y_abs
    return mem.converging_s + 1e-9 >= CUTIN_PERSIST_S

  def update(self, planned_accel: float, *, v_ego: float, tracks: Iterable[Any] | None,
             gas_pressed: bool = False, long_override: bool = False,
             radar_valid: bool = True) -> float:
    """Soft cut-in regen ceiling under planned accel (decel-only).

    Args:
      planned_accel: accel from cruise/MPC/e2e min-blend (and possibly stopped-lead glide).
      v_ego: ego speed (m/s).
      tracks: iterable of RadarPoint-like objects (``radarTracks.points``).
      gas_pressed / long_override: instant yield.
      radar_valid: False when radarTracks / radarState are stale → instant yield.

    Returns:
      Comfort-blended accel. Always ``<= planned_accel`` when cut-in is engaged.
    """
    planned = float(planned_accel)
    self._time_s += self.dt

    if gas_pressed or long_override:
      self.reset()
      self.last_reason = "gas_override" if gas_pressed else "long_override"
      return planned

    if not radar_valid:
      self.reset()
      self.last_reason = "stale_radar"
      return planned

    snaps = tracks_from_msg(tracks)
    confirmed: list[TrackSnapshot] = []
    seen_ids = {tr.track_id for tr in snaps}
    for tr in snaps:
      if self._update_track(float(v_ego), tr):
        confirmed.append(tr)
    self._prune_stale()

    if confirmed:
      # Prefer the closest converging cut-in candidate
      best = min(confirmed, key=lambda t: t.d_rel)
      self.confirmed_track_id = best.track_id
      desire = 1.0
      self.last_reason = f"cutin:{best.track_id}"
    elif (
      self.confirmed_track_id is not None
      and self.confirmed_track_id in seen_ids
      and self.confirmed_track_id in self._mem
    ):
      # Hysteresis hold only while we still see the track this frame (prevents ghost hold)
      desire = 1.0
      self.last_reason = f"hold:{self.confirmed_track_id}"
    else:
      desire = 0.0
      if self.confirmed_track_id is not None and self.confirmed_track_id not in seen_ids:
        self.confirmed_track_id = None
      self.last_reason = "no_cutin"

    if desire > 0.0:
      alpha = self.dt / (CUTIN_ENTRY_TAU_S + self.dt)
      self.blend = self.blend + alpha * (1.0 - self.blend)
      self.active = True
    else:
      alpha = self.dt / (CUTIN_EXIT_TAU_S + self.dt)
      self.blend = self.blend + alpha * (0.0 - self.blend)
      if self.blend < 0.02:
        self.blend = 0.0
        self.active = False
        self.cutin_accel = 0.0
        return planned

    cutin = CUTIN_ACCEL * self.blend
    self.cutin_accel = float(cutin)

    # Strictly decel-only — if the cut-in becomes leadOne and MPC brakes harder, that wins
    return float(min(planned, cutin))
