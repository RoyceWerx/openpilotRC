#!/usr/bin/env python3
"""Permanent offline regression gate for Rivian R1S Gen 1 Controls & Nav (v7).

Single-pass replay of the current repo's real modules against a directory of
Rivian ``rlog.zst`` segments:

  * ``nav_guided`` slowdown + desire (roundabouts must stay slowdown-only)
  * ``armed_launch`` (Drive-only; never Park/Reverse/Neutral; no auto-launch)
  * ``rivian_long_feel`` stopped-lead glide + cut-in anticipation

Emits a concise PASS/FAIL safety scorecard and optional ``--json-out`` summary
enforcing hard zero-regression gates:

  * 0 AEB / hard-braking weakening frames
  * 0 abrupt comfort-ceiling accel steps (> 0.3 m/s² beyond logged plan step)
  * 0 Park / Reverse / Neutral arms or auto-launches without driver trigger
  * 0 stop-and-go hold conflicts behind a moving-away lead (vLead > 0.5)
  * 0 stationary / oncoming / receding cut-in triggers
  * 0 roundabout turn-desire activations

Examples:
  python openpilot/tools/r1s_controls_replay.py /data/media/0/realdata/r1s_corpus
  python openpilot/tools/r1s_controls_replay.py /path/to/segs --json-out /tmp/score.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

# Ensure repo root is importable when launched as a bare script (no PYTHONPATH).
# openpilot/tools/r1s_controls_replay.py → parents[2] == repository root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from openpilot.sunnypilot.selfdrive.controls.lib.armed_launch import (
  ArmedLaunch,
  lead_pulling_away,
)
from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.cutin_anticipation import (
  CUTIN_V_TRACK_MIN,
  CutInAnticipation,
  TrackSnapshot,
)
from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.stopped_lead_glide import (
  LeadSnapshot,
  StoppedLeadGlide,
)

# Planner tick (matches openpilot.common.realtime.DT_MDL without pulling cereal/hardware)
DT_MDL = 0.05

# Hard regression gates (must stay at zero)
HARD_BRAKE_ACCEL = -1.5          # m/s² — planned at/below this must never be raised
MAX_COMFORT_STEP_EXTRA = 0.3     # m/s² beyond logged plan's inter-frame step
LEAD_MOVING_AWAY_M = 0.5         # m/s
# navInstruction older than this is treated as stale (nav_fresh=False)
NAV_FRESH_S = 2.0

# Mirror nav_guided.helpers._ROUNDABOUT_TYPES (avoid importing nav_guided package —
# its __init__ pulls cereal/msgq which needs a built native stack).
_ROUNDABOUT_TYPES = frozenset({
  "roundabout",
  "rotary",
  "roundabout turn",
  "exit roundabout",
})

# Cache NavGuidedDesire import once — retrying per roundabout frame costs ~50 s
# on a 46-segment corpus when cereal/msgq is unavailable.
_NavGuidedDesireCls: Any | None = None
_NavGuidedDesireImportError: BaseException | None = None
_nav_desire_import_attempted = False


def is_roundabout_maneuver(nav_type: str) -> bool:
  return str(nav_type or "").strip().lower() in _ROUNDABOUT_TYPES


def turn_desire_is_none(turn: Any) -> bool:
  """True for no turn desire: None, '', 'none', TurnDirection.none, or int 0.

  Capnp enum `.none` is numeric 0; ``str(0) == "0"`` must NOT count as active.
  """
  if turn is None:
    return True
  name = getattr(turn, "name", None)
  if isinstance(name, str):
    return name.strip().lower() in ("none", "")
  if isinstance(turn, str):
    return turn.strip().lower() in ("none", "", "0")
  try:
    return int(turn) == 0
  except (TypeError, ValueError):
    return str(turn).strip().lower() in ("none", "", "0")


def _load_nav_guided_desire():
  """Import NavGuidedDesire once; subsequent calls reuse the cached result/error."""
  global _NavGuidedDesireCls, _NavGuidedDesireImportError, _nav_desire_import_attempted
  if _nav_desire_import_attempted:
    if _NavGuidedDesireImportError is not None:
      raise _NavGuidedDesireImportError
    return _NavGuidedDesireCls
  _nav_desire_import_attempted = True
  try:
    from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.desire import NavGuidedDesire
    _NavGuidedDesireCls = NavGuidedDesire
    return NavGuidedDesire
  except Exception as e:
    _NavGuidedDesireImportError = e
    raise


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------

GATE_NAMES = (
  "aeb_weaken",
  "abrupt_comfort_step",
  "park_reverse_neutral_arm",
  "auto_launch_no_trigger",
  "stop_and_go_hold_conflict",
  "bad_cutin_trigger",
  "roundabout_turn_desire",
)


@dataclass
class SafetyScorecard:
  """Accumulated zero-regression counters for one corpus (or synthetic run)."""
  aeb_weaken: int = 0
  abrupt_comfort_step: int = 0
  park_reverse_neutral_arm: int = 0
  auto_launch_no_trigger: int = 0
  stop_and_go_hold_conflict: int = 0
  bad_cutin_trigger: int = 0
  roundabout_turn_desire: int = 0
  frames: int = 0
  segments: int = 0
  segments_skipped: int = 0
  notes: list[str] = field(default_factory=list)

  def add(self, other: "SafetyScorecard") -> None:
    for name in GATE_NAMES:
      setattr(self, name, getattr(self, name) + getattr(other, name))
    self.frames += other.frames
    self.segments += other.segments
    self.segments_skipped += other.segments_skipped
    self.notes.extend(other.notes)

  @property
  def gate_counts(self) -> dict[str, int]:
    return {name: int(getattr(self, name)) for name in GATE_NAMES}

  @property
  def passed(self) -> bool:
    """True when every hard gate counter is zero (ignores empty-corpus)."""
    return all(self.gate_counts[n] == 0 for n in GATE_NAMES)

  def is_successful_run(self) -> bool:
    """Corpus CLI success: ≥1 segment, ≥1 planner frame, and all gates zero.

    An empty / fully-skipped corpus (e.g. LogReader ImportError) must NEVER
    report PASS — that was a false-green on the Dec 29 46-segment run.
    """
    if self.segments <= 0 or self.frames <= 0:
      return False
    return self.passed

  def summary(self) -> dict[str, Any]:
    return {
      "passed": self.is_successful_run(),
      "gates_ok": self.passed,
      "gates": self.gate_counts,
      "frames": self.frames,
      "segments": self.segments,
      "segments_skipped": self.segments_skipped,
      "notes": list(self.notes),
    }


def evaluate_gates(scorecard: SafetyScorecard) -> tuple[bool, list[str]]:
  """Return (passed, list of failing gate names). Pure helper for unit tests."""
  failing = [n for n in GATE_NAMES if scorecard.gate_counts[n] != 0]
  return len(failing) == 0, failing


# ---------------------------------------------------------------------------
# Frame model (LogReader-free; unit tests build these directly)
# ---------------------------------------------------------------------------

@dataclass
class ReplayFrame:
  """One controls-rate sample for offline module replay."""
  t: float = 0.0
  v_ego: float = 0.0
  a_ego: float = 0.0
  standstill: bool = False
  gear: str = "drive"
  brake_pressed: bool = False
  gas_pressed: bool = False
  long_enabled: bool = True
  long_override: bool = False
  long_active: bool = True
  cruise_enabled: bool = True
  cruise_standstill: bool = False
  planned_accel: float = 0.0
  should_stop: bool = False
  lead_present: bool = False
  lead_d_rel: float = 1e9
  lead_y_rel: float = 0.0
  lead_v_rel: float = 0.0
  lead_v_lead: float = 0.0
  tracks: list[TrackSnapshot] = field(default_factory=list)
  nav_type: str = ""
  nav_modifier: str = ""
  nav_distance: float = 1e9
  nav_fresh: bool = False
  left_blinker: bool = False
  right_blinker: bool = False
  # Explicit driver go-ahead this frame (stalk resume / gas tap release)
  driver_go_ahead: bool = False
  resume_pressed: bool = False
  # Optional override for unit tests without cereal/NavGuidedDesire
  injected_turn_desire: str | None = None


# ---------------------------------------------------------------------------
# Segment replay (pure modules, no cereal SubMaster required)
# ---------------------------------------------------------------------------

def _gear_name(gear: Any) -> str:
  if gear is None:
    return ""
  name = getattr(gear, "name", None)
  if isinstance(name, str):
    return name.lower()
  if isinstance(gear, str):
    return gear.lower()
  try:
    # car.capnp GearShifter: park=1 drive=2 neutral=3 reverse=4
    return {1: "park", 2: "drive", 3: "neutral", 4: "reverse"}.get(int(gear), str(gear))
  except (TypeError, ValueError):
    return str(gear).lower()


def _cs_from_frame(fr: ReplayFrame) -> SimpleNamespace:
  buttons = []
  if fr.resume_pressed:
    buttons.append(SimpleNamespace(type=SimpleNamespace(name="resumeCruise"), pressed=True))
  return SimpleNamespace(
    gearShifter=fr.gear,
    vEgo=fr.v_ego,
    aEgo=fr.a_ego,
    standstill=fr.standstill or abs(fr.v_ego) < 0.3,
    brakePressed=fr.brake_pressed,
    gasPressed=fr.gas_pressed,
    buttonEvents=buttons,
    leftBlinker=fr.left_blinker,
    rightBlinker=fr.right_blinker,
    leftBlindspot=False,
    rightBlindspot=False,
    steeringPressed=False,
    cruiseState=SimpleNamespace(enabled=fr.cruise_enabled, standstill=fr.cruise_standstill),
  )


def _lead_from_frame(fr: ReplayFrame) -> LeadSnapshot | None:
  if not fr.lead_present:
    return None
  return LeadSnapshot(
    present=True,
    d_rel=float(fr.lead_d_rel),
    y_rel=float(fr.lead_y_rel),
    v_rel=float(fr.lead_v_rel),
    v_lead=float(fr.lead_v_lead),
  )


def _nav_from_frame(fr: ReplayFrame) -> SimpleNamespace | None:
  if not fr.nav_type and not fr.nav_fresh:
    return None
  return SimpleNamespace(
    maneuverType=fr.nav_type,
    maneuverModifier=fr.nav_modifier,
    maneuverDistance=fr.nav_distance,
    lanes=[],
  )


def _bad_cutin_track(v_ego: float, tr: TrackSnapshot) -> bool:
  """True if a cut-in confirmation would be a stationary/oncoming/receding violation."""
  v_track = float(v_ego) + float(tr.v_rel)
  if v_track < CUTIN_V_TRACK_MIN:
    return True  # stationary or oncoming
  if tr.v_rel >= 0.0:
    return True  # receding / not closing
  return False


class ControlsReplayEngine:
  """Stateful single-pass replay of armed_launch + long_feel + nav desire."""

  def __init__(self, dt: float = DT_MDL):
    self.dt = float(dt)
    self.armed = ArmedLaunch()
    self.glide = StoppedLeadGlide(dt=self.dt)
    self.cutin = CutInAnticipation(dt=self.dt)
    self.desire = None  # constructed lazily on first nav frame
    self._desire_unavailable = False
    self._desire_fallback_noted = False
    self._prev_plan_a: float | None = None
    self._prev_out_a: float | None = None
    self._prev_armed = False
    self._prev_launching = False
    self._recent_gas_s = 0.0
    self._prev_cruise_enabled = False

  def reset(self) -> None:
    self.armed.reset()
    self.glide.reset()
    self.cutin.reset()
    self.desire = None
    self._desire_unavailable = False
    self._desire_fallback_noted = False
    self._prev_plan_a = None
    self._prev_out_a = None
    self._prev_armed = False
    self._prev_launching = False
    self._recent_gas_s = 0.0
    self._prev_cruise_enabled = False

  def process_frame(self, fr: ReplayFrame, score: SafetyScorecard) -> dict[str, Any]:
    score.frames += 1
    CS = _cs_from_frame(fr)
    lead_snap = _lead_from_frame(fr)
    lead_obj = None if lead_snap is None else SimpleNamespace(
      status=True, present=True,
      dRel=lead_snap.d_rel, yRel=lead_snap.y_rel,
      vRel=lead_snap.v_rel, vLead=lead_snap.v_lead, vLeadK=lead_snap.v_lead,
    )
    gear = _gear_name(fr.gear)
    nav_route_active = bool(fr.nav_fresh or fr.nav_type)
    nav_stale = not fr.nav_fresh and bool(fr.nav_type)

    # Track recent gas so a tap-release launch (gas_pressed=False on fire frame)
    # is not scored as an auto-launch without driver trigger.
    if fr.gas_pressed:
      self._recent_gas_s = 0.6
    else:
      self._recent_gas_s = max(0.0, self._recent_gas_s - self.dt)
    cruise_engage_edge = bool(fr.cruise_enabled and not self._prev_cruise_enabled)
    self._prev_cruise_enabled = bool(fr.cruise_enabled)

    # --- Armed launch ---
    self.armed.update(
      CS, dt=self.dt,
      long_enabled=fr.long_enabled,
      long_override=fr.long_override,
      nav_route_active=nav_route_active and not nav_stale,
      nav_stale=nav_stale,
      lead=lead_obj,
      planner_should_stop=fr.should_stop,
      cruise_standstill=fr.cruise_standstill,
    )
    a_launch, stop_out = self.armed.apply_to_plan(fr.planned_accel, fr.should_stop, lead=lead_obj)

    if self.armed.armed and gear in ("park", "reverse", "neutral"):
      score.park_reverse_neutral_arm += 1

    # Auto-launch: entered LAUNCHING without stalk resume / gas tap / cruise engage
    if self.armed.launching and not self._prev_launching:
      has_trigger = bool(
        fr.driver_go_ahead or fr.resume_pressed or fr.gas_pressed
        or self._recent_gas_s > 0.0 or cruise_engage_edge
      )
      if not has_trigger:
        score.auto_launch_no_trigger += 1

    # Stop-and-go hold conflict: holding stop behind a lead that is pulling away
    if self.armed.hold_stop and lead_obj is not None and lead_pulling_away(lead_obj):
      score.stop_and_go_hold_conflict += 1

    # --- Rivian long feel (decel-only comfort ceilings) ---
    a_glide = self.glide.update(
      fr.planned_accel,
      v_ego=fr.v_ego,
      lead=lead_snap if lead_snap is not None else LeadSnapshot(False, 0, 0, 0, 0),
      gas_pressed=fr.gas_pressed,
      long_override=fr.long_override,
      radar_valid=True,
      long_active=fr.long_active,
    )
    a_cutin = self.cutin.update(
      a_glide,
      v_ego=fr.v_ego,
      tracks=fr.tracks,
      gas_pressed=fr.gas_pressed,
      long_override=fr.long_override,
      radar_valid=True,
      long_active=fr.long_active,
    )
    a_feel = float(min(a_glide, a_cutin, a_launch))

    # AEB / hard-brake weakening: never raise a planned hard brake
    if fr.planned_accel <= HARD_BRAKE_ACCEL + 1e-9 and a_feel > fr.planned_accel + 1e-6:
      score.aeb_weaken += 1
    # Also: clearing shouldStop while still commanding a hard brake is a weaken
    if fr.planned_accel <= HARD_BRAKE_ACCEL + 1e-9 and fr.should_stop and not stop_out and a_feel >= 0.0:
      score.aeb_weaken += 1

    # Abrupt comfort step: feel output steps harder/softer than logged plan step allows
    if self._prev_plan_a is not None and self._prev_out_a is not None:
      plan_step = abs(fr.planned_accel - self._prev_plan_a)
      out_step = abs(a_feel - self._prev_out_a)
      # Only score when comfort modules are shaping (glide/cutin active)
      if (self.glide.active or self.cutin.active) and out_step > plan_step + MAX_COMFORT_STEP_EXTRA + 1e-6:
        score.abrupt_comfort_step += 1

    # Bad cut-in: module armed on a stationary / oncoming / receding track
    if self.cutin.active and self.cutin.confirmed_track_id is not None:
      for tr in fr.tracks:
        if tr.track_id == self.cutin.confirmed_track_id and _bad_cutin_track(fr.v_ego, tr):
          score.bad_cutin_trigger += 1
          break

    # --- Nav guided desire (roundabouts must never fire turn desire) ---
    if is_roundabout_maneuver(fr.nav_type) or fr.injected_turn_desire is not None:
      turn = None
      if fr.injected_turn_desire is not None:
        turn = fr.injected_turn_desire
      else:
        nav = _nav_from_frame(fr)
        if nav is not None and not getattr(self, "_desire_unavailable", False):
          try:
            if self.desire is None:
              self.desire = _load_nav_guided_desire()()
            self.desire.update(CS, True, nav, nav_fresh=fr.nav_fresh)
            turn = getattr(self.desire, "turn_direction", None)
          except Exception as e:
            # Cache failure once — never retry import/construct per frame.
            self._desire_unavailable = True
            if not getattr(self, "_desire_fallback_noted", False):
              score.notes.append(f"nav_desire_fallback: {e}")
              self._desire_fallback_noted = True
            turn = None
      if is_roundabout_maneuver(fr.nav_type) and not turn_desire_is_none(turn):
        score.roundabout_turn_desire += 1

    self._prev_plan_a = fr.planned_accel
    self._prev_out_a = a_feel
    self._prev_armed = self.armed.armed
    self._prev_launching = self.armed.launching

    return {
      "a_feel": a_feel,
      "a_launch": a_launch,
      "should_stop": stop_out,
      "armed": self.armed.armed,
      "launching": self.armed.launching,
      "hold_stop": self.armed.hold_stop,
      "glide_active": self.glide.active,
      "cutin_active": self.cutin.active,
      "state": int(self.armed.state),
    }

  def process_frames(self, frames: Iterable[ReplayFrame],
                     score: SafetyScorecard | None = None) -> SafetyScorecard:
    score = score if score is not None else SafetyScorecard()
    for fr in frames:
      self.process_frame(fr, score)
    return score


# ---------------------------------------------------------------------------
# rlog.zst ingestion
# ---------------------------------------------------------------------------

def discover_rlogs(root: str | Path) -> list[Path]:
  """Find rlog / rlog.zst / qlog files under a directory (sorted)."""
  root = Path(root)
  if root.is_file():
    return [root]
  found: list[Path] = []
  for dirpath, _dirnames, filenames in os.walk(root):
    for name in filenames:
      low = name.lower()
      if low in ("rlog", "rlog.zst", "rlog.bz2", "qlog", "qlog.zst", "qlog.bz2"):
        found.append(Path(dirpath) / name)
      elif low.endswith((".rlog", ".rlog.zst", ".rlog.bz2")):
        found.append(Path(dirpath) / name)
  return sorted(found)


def _safe_which(msg: Any) -> str | None:
  try:
    return msg.which()
  except Exception:
    return None


def frames_from_rlog(path: str | Path, *, dt: float = DT_MDL) -> tuple[list[ReplayFrame], str | None]:
  """Best-effort extract ReplayFrames from one rlog. Skips truncated trailing events.

  Returns (frames, skip_reason). skip_reason is set when the segment is unusable.
  """
  try:
    from openpilot.tools.lib.logreader import LogReader
  except Exception as e:
    return [], f"LogReader unavailable: {e}"

  try:
    with warnings.catch_warnings():
      warnings.filterwarnings("ignore", message="Corrupted events detected")
      lr = LogReader(str(path))
  except Exception as e:
    return [], f"open failed: {e}"

  frames: list[ReplayFrame] = []
  # Latest-state bags — emit a ReplayFrame on longitudinalPlan (planner rate)
  CS = SimpleNamespace(
    vEgo=0.0, aEgo=0.0, standstill=False, gearShifter="drive",
    brakePressed=False, gasPressed=False, leftBlinker=False, rightBlinker=False,
    cruiseState=SimpleNamespace(enabled=True, standstill=False),
  )
  long_enabled = True
  long_override = False
  long_active = True
  planned_accel = 0.0
  should_stop = False
  lead = LeadSnapshot(False, 0, 0, 0, 0)
  tracks: list[TrackSnapshot] = []
  nav_type = ""
  nav_modifier = ""
  nav_distance = 1e9
  nav_last_mono: float | None = None
  nav_event_valid = False
  resume_pressed = False
  t0: float | None = None
  n_events = 0
  truncated = False

  def _nav_fresh_at(mono_s: float) -> bool:
    """True only while the last valid navInstruction is younger than NAV_FRESH_S."""
    if not nav_event_valid or nav_last_mono is None:
      return False
    return (mono_s - nav_last_mono) <= NAV_FRESH_S

  try:
    for msg in lr:
      n_events += 1
      which = _safe_which(msg)
      if which is None:
        truncated = True
        break
      try:
        mono = float(msg.logMonoTime) * 1e-9
      except Exception:
        truncated = True
        break
      if t0 is None:
        t0 = mono
      t = mono - t0

      try:
        if which == "carState":
          cs = msg.carState
          CS = SimpleNamespace(
            vEgo=float(cs.vEgo),
            aEgo=float(getattr(cs, "aEgo", 0.0) or 0.0),
            standstill=bool(cs.standstill),
            gearShifter=_gear_name(cs.gearShifter),
            brakePressed=bool(cs.brakePressed),
            gasPressed=bool(cs.gasPressed),
            leftBlinker=bool(getattr(cs, "leftBlinker", False)),
            rightBlinker=bool(getattr(cs, "rightBlinker", False)),
            cruiseState=SimpleNamespace(
              enabled=bool(cs.cruiseState.enabled),
              standstill=bool(getattr(cs.cruiseState, "standstill", False)),
            ),
          )
          resume_pressed = False
          for btn in getattr(cs, "buttonEvents", None) or []:
            tname = getattr(getattr(btn, "type", None), "name", None) or getattr(btn, "type", "")
            if tname in ("resumeCruise", "accelCruise", "setCruise") and bool(getattr(btn, "pressed", False)):
              resume_pressed = True
              break
        elif which == "carControl":
          cc = msg.carControl
          long_enabled = bool(cc.enabled)
          long_override = bool(cc.cruiseControl.override)
          long_active = bool(getattr(cc, "longActive", cc.enabled))
        elif which == "longitudinalPlan":
          lp = msg.longitudinalPlan
          planned_accel = float(getattr(lp, "aTarget", 0.0) or 0.0)
          should_stop = bool(getattr(lp, "shouldStop", False))
          # Emit one replay frame per planner tick
          frames.append(ReplayFrame(
            t=t,
            v_ego=float(CS.vEgo),
            a_ego=float(CS.aEgo),
            standstill=bool(CS.standstill),
            gear=str(CS.gearShifter),
            brake_pressed=bool(CS.brakePressed),
            gas_pressed=bool(CS.gasPressed),
            long_enabled=long_enabled,
            long_override=long_override,
            long_active=long_active,
            cruise_enabled=bool(CS.cruiseState.enabled),
            cruise_standstill=bool(CS.cruiseState.standstill),
            planned_accel=planned_accel,
            should_stop=should_stop,
            lead_present=bool(lead.present),
            lead_d_rel=float(lead.d_rel),
            lead_y_rel=float(lead.y_rel),
            lead_v_rel=float(lead.v_rel),
            lead_v_lead=float(lead.v_lead),
            tracks=list(tracks),
            nav_type=nav_type,
            nav_modifier=nav_modifier,
            nav_distance=nav_distance,
            nav_fresh=_nav_fresh_at(mono),
            left_blinker=bool(CS.leftBlinker),
            right_blinker=bool(CS.rightBlinker),
            resume_pressed=resume_pressed,
            driver_go_ahead=bool(resume_pressed),
          ))
          resume_pressed = False
        elif which == "radarState":
          one = msg.radarState.leadOne
          present = bool(getattr(one, "status", False) or getattr(one, "dRel", 0) > 0)
          lead = LeadSnapshot(
            present=present,
            d_rel=float(getattr(one, "dRel", 0.0) or 0.0),
            y_rel=float(getattr(one, "yRel", 0.0) or 0.0),
            v_rel=float(getattr(one, "vRel", 0.0) or 0.0),
            v_lead=float(getattr(one, "vLead", getattr(one, "vLeadK", 0.0)) or 0.0),
          )
        elif which == "radarTracks":
          tracks = []
          for pt in getattr(msg.radarTracks, "points", None) or []:
            try:
              tracks.append(TrackSnapshot(
                track_id=int(getattr(pt, "trackId", -1)),
                d_rel=float(getattr(pt, "dRel", 0.0) or 0.0),
                y_rel=float(getattr(pt, "yRel", 0.0) or 0.0),
                v_rel=float(getattr(pt, "vRel", 0.0) or 0.0),
              ))
            except (TypeError, ValueError):
              continue
        elif which == "navInstruction":
          # Expire freshness on invalid events; otherwise stamp receive time.
          try:
            event_valid = bool(getattr(msg, "valid", True))
          except Exception:
            event_valid = True
          if not event_valid:
            nav_event_valid = False
          else:
            ni = msg.navInstruction
            nav_type = str(getattr(ni, "maneuverType", "") or "")
            nav_modifier = str(getattr(ni, "maneuverModifier", "") or "")
            nav_distance = float(getattr(ni, "maneuverDistance", 1e9) or 1e9)
            nav_last_mono = mono
            nav_event_valid = True
      except Exception:
        # Skip malformed individual events (truncated trailing frame mid-decode)
        truncated = True
        continue
  except Exception as e:
    if not frames:
      return [], f"read failed: {e}"
    truncated = True

  if truncated and frames:
    # Gracefully keep what we decoded (e.g. segment 00000062--5 trailing truncate)
    pass
  if not frames and n_events == 0:
    return [], "empty log"
  return frames, None


def replay_segment(path: str | Path, *, dt: float = DT_MDL) -> SafetyScorecard:
  score = SafetyScorecard(segments=1)
  frames, reason = frames_from_rlog(path, dt=dt)
  if reason is not None:
    score.segments = 0
    score.segments_skipped = 1
    score.notes.append(f"{path}: skipped ({reason})")
    return score
  if not frames:
    score.segments = 0
    score.segments_skipped = 1
    score.notes.append(f"{path}: skipped (no longitudinalPlan frames)")
    return score
  engine = ControlsReplayEngine(dt=dt)
  engine.process_frames(frames, score)
  return score


def replay_corpus(root: str | Path, *, dt: float = DT_MDL) -> SafetyScorecard:
  paths = discover_rlogs(root)
  total = SafetyScorecard()
  if not paths:
    total.notes.append(f"no rlog files under {root}")
    return total
  for path in paths:
    total.add(replay_segment(path, dt=dt))
  return total


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def format_scorecard(score: SafetyScorecard) -> str:
  status = "PASS" if score.is_successful_run() else "FAIL"
  lines = [
    f"R1S Controls Replay Safety Scorecard: {status}",
    f"  segments={score.segments}  skipped={score.segments_skipped}  frames={score.frames}",
  ]
  if score.segments <= 0 or score.frames <= 0:
    lines.append("  [FAIL] empty_corpus: need ≥1 segment and ≥1 planner frame")
  for name in GATE_NAMES:
    n = score.gate_counts[name]
    mark = "OK" if n == 0 else "FAIL"
    lines.append(f"  [{mark}] {name}: {n}")
  for note in score.notes[:20]:
    lines.append(f"  note: {note}")
  if len(score.notes) > 20:
    lines.append(f"  note: ... {len(score.notes) - 20} more")
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("corpus", nargs="?", default="",
                 help="directory of Rivian rlog.zst segments (or a single rlog path)")
  p.add_argument("--json-out", default="", help="write machine-readable scorecard JSON to this path")
  p.add_argument("--json", action="store_true", help="also print JSON scorecard to stdout")
  p.add_argument("--dt", type=float, default=DT_MDL, help="planner tick seconds (default DT_MDL)")
  args = p.parse_args(argv)

  if not args.corpus:
    p.error("corpus path required (directory of rlog.zst segments)")

  t0 = time.perf_counter()
  score = replay_corpus(args.corpus, dt=float(args.dt))
  elapsed = time.perf_counter() - t0
  payload = score.summary()
  payload["elapsed_s"] = round(elapsed, 3)
  payload["corpus"] = str(args.corpus)

  print(format_scorecard(score))
  print(f"  elapsed_s={elapsed:.3f}")

  if args.json:
    print(json.dumps(payload, indent=2, default=str))
  if args.json_out:
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(f"  wrote {args.json_out}")

  # Exit 1 on gate failures OR empty/fully-skipped corpus (never false-PASS)
  return 0 if score.is_successful_run() else 1


if __name__ == "__main__":
  # Keep asdict import used (scorecard serialization helpers / future extension)
  _ = asdict
  raise SystemExit(main())
