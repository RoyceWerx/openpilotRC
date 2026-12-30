"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Parse Mapbox-style navInstruction maneuverType / maneuverModifier into a
compact intent used by nav-guided slowdown and desire controllers.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import IntEnum

from openpilot.common.constants import CV


class NavGuidedTriggerMode(IntEnum):
  BLINKER_CONFIRM = 0  # default: slowdown auto; turns / exit LCs wait for blinker or nudge
  AUTO = 1             # auto-fire turn / exit LC once inside the safe window (Level 2)
  # Back-compat alias used by older tests / docs
  HANDS_FREE = 1


class NavManeuverKind(IntEnum):
  NONE = 0
  TURN = 1          # intersection turn → turnLeft / turnRight desire + slowdown
  EXIT = 2          # highway off-ramp / fork → laneChange* desire + slowdown
  CONTINUE = 3      # keep going; no desire, optional mild slowdown only if needed
  ROUNDABOUT = 4    # roundabout / rotary / exit roundabout → late turn desire + slow entry


class NavManeuverSide(IntEnum):
  NONE = 0
  LEFT = 1
  RIGHT = 2


# Mapbox banner primary.type values that mean an intersection turn
_TURN_TYPES = frozenset({
  "turn",
  "end of road",
})

# Mapbox types for roundabouts / rotaries (entry, in-circle turn, exit)
_ROUNDABOUT_TYPES = frozenset({
  "roundabout",
  "rotary",
  "roundabout turn",
  "exit roundabout",
})

# Mapbox types that mean leave the current through lanes (exit / fork)
_EXIT_TYPES = frozenset({
  "off ramp",
  "fork",
  "exit",
})

# Modifiers that clearly pick a side. slight* still counts for exits/forks.
_LEFT_MODIFIERS = frozenset({"left", "slight left", "sharp left", "uturn"})
_RIGHT_MODIFIERS = frozenset({"right", "slight right", "sharp right"})

# Frozen maneuverDistance while moving → treat as stale (GPS / rivian_bridge freeze)
FROZEN_DIST_EPS_M = 0.75
FROZEN_DIST_MIN_SPEED = 2.0  # m/s
FROZEN_DIST_MAX_S = 2.0

# Back-to-back off-ramp → turn / roundabout chain window (m between apexes)
CHAIN_GAP_MIN_M = 50.0
CHAIN_GAP_MAX_M = 120.0


@dataclass(frozen=True)
class NavManeuver:
  kind: NavManeuverKind
  side: NavManeuverSide
  distance: float  # m
  maneuver_type: str
  maneuver_modifier: str
  # Normalized maneuverPrimaryText (street name). Included in `key` so a
  # same-side turn onto a different street (Fields Blvd → North State St)
  # resets slowdown / desire state instead of holding a stale countdown.
  primary_text: str = ""

  @property
  def valid(self) -> bool:
    return self.kind != NavManeuverKind.NONE and self.side != NavManeuverSide.NONE and self.distance >= 0.

  @property
  def key(self) -> tuple:
    """Stable identity for maneuver-change resets (suppress / exit-LC latch)."""
    return (self.kind, self.side, self.maneuver_type, self.maneuver_modifier, self.primary_text)


def _side_from_modifier(modifier: str) -> NavManeuverSide:
  mod = (modifier or "").strip().lower()
  if mod in _LEFT_MODIFIERS:
    return NavManeuverSide.LEFT
  if mod in _RIGHT_MODIFIERS:
    return NavManeuverSide.RIGHT
  return NavManeuverSide.NONE


def parse_nav_maneuver(maneuver_type: str | None,
                       maneuver_modifier: str | None,
                       maneuver_distance: float | None,
                       primary_text: str | None = None) -> NavManeuver:
  """Classify a navInstruction into turn / exit / roundabout / none.

  Fail-safe: missing type, unknown type, straight-only, or bad distance → NONE.
  Note: type == "notification" is NEVER treated as an exit — those are routine
  "keep left/right" highway prompts, not off-ramps.

  `primary_text` defaults to "" for full backwards compatibility with callers
  that only pass type / modifier / distance.
  """
  mtype = (maneuver_type or "").strip().lower()
  modifier = (maneuver_modifier or "").strip().lower()
  primary = (primary_text or "").strip()
  try:
    distance = float(maneuver_distance) if maneuver_distance is not None else -1.0
  except (TypeError, ValueError):
    distance = -1.0

  if not mtype or distance < 0. or not (distance == distance):  # NaN check
    return NavManeuver(NavManeuverKind.NONE, NavManeuverSide.NONE, -1.0, mtype, modifier, primary)

  side = _side_from_modifier(modifier)
  if side == NavManeuverSide.NONE:
    return NavManeuver(NavManeuverKind.NONE, NavManeuverSide.NONE, distance, mtype, modifier, primary)

  if mtype in _TURN_TYPES:
    return NavManeuver(NavManeuverKind.TURN, side, distance, mtype, modifier, primary)

  if mtype in _ROUNDABOUT_TYPES:
    return NavManeuver(NavManeuverKind.ROUNDABOUT, side, distance, mtype, modifier, primary)

  if mtype in _EXIT_TYPES:
    return NavManeuver(NavManeuverKind.EXIT, side, distance, mtype, modifier, primary)

  return NavManeuver(NavManeuverKind.NONE, NavManeuverSide.NONE, distance, mtype, modifier, primary)


def next_chained_maneuver(all_maneuvers,
                          current: NavManeuver,
                          *,
                          gap_min_m: float = CHAIN_GAP_MIN_M,
                          gap_max_m: float = CHAIN_GAP_MAX_M) -> NavManeuver | None:
  """Next turn/roundabout after an exit within the back-to-back gap window.

  `all_maneuvers` is Mapbox/navd's list of {distance, type, modifier} (absolute
  remaining distances). Returns None when there is no chained follow-up.
  """
  if current is None or not current.valid or current.kind != NavManeuverKind.EXIT:
    return None
  if all_maneuvers is None:
    return None

  try:
    items = list(all_maneuvers)
  except TypeError:
    return None

  best: NavManeuver | None = None
  best_gap = float("inf")
  for item in items:
    try:
      if isinstance(item, dict):
        mtype, mod, dist = item.get("type"), item.get("modifier"), item.get("distance")
      else:
        mtype = getattr(item, "type", None)
        mod = getattr(item, "modifier", None)
        dist = getattr(item, "distance", None)
    except Exception:
      continue
    nxt = parse_nav_maneuver(mtype, mod, dist)
    if not nxt.valid or nxt.kind not in (NavManeuverKind.TURN, NavManeuverKind.ROUNDABOUT):
      continue
    gap = float(nxt.distance) - float(current.distance)
    # Same absolute distance as current (duplicate of the active exit) → skip
    if gap < gap_min_m - 1e-3:
      continue
    if gap > gap_max_m + 1e-3:
      continue
    if gap < best_gap:
      best_gap = gap
      best = nxt
  return best


def nav_instruction_fresh(sm, service: str = "navInstruction", max_age: float = 3.0,
                          now: float | None = None) -> bool:
  """True when navInstruction is valid and recently received.

  navd publishes at 1 Hz; 3 s covers a couple of missed frames without hanging
  onto a cancelled route after rivian_bridge / navd go quiet. Stock SubMaster
  alive for 1 Hz is ~10 s — too long for fail-safe, so we age off recv_time.
  """
  try:
    if not sm.seen.get(service, False) or not sm.valid.get(service, False):
      return False
    recv = sm.recv_time.get(service, 0.0)
    if recv <= 0.0:
      return False
    return ((now if now is not None else time.monotonic()) - recv) <= max_age
  except Exception:
    return False


class FrozenDistanceTracker:
  """Detects a frozen maneuverDistance while the vehicle is moving.

  navd / rivian_bridge can keep republishing the same distance under a GPS
  freeze; recv_time stays fresh so the age check alone is not enough.
  """

  def __init__(self):
    self._last_distance: float | None = None
    self._frozen_s: float = 0.0

  def reset(self) -> None:
    self._last_distance = None
    self._frozen_s = 0.0

  def update(self, distance: float, v_ego: float, dt: float) -> bool:
    """Return True when distance looks frozen while moving (caller should treat as stale)."""
    if distance is None or not (distance == distance) or distance < 0.0:
      self.reset()
      return False

    if self._last_distance is not None and abs(distance - self._last_distance) < FROZEN_DIST_EPS_M:
      if v_ego >= FROZEN_DIST_MIN_SPEED:
        self._frozen_s += max(dt, 0.0)
        if self._frozen_s >= FROZEN_DIST_MAX_S:
          return True
      else:
        # Stopped at a light — distance not advancing is expected
        self._frozen_s = 0.0
    else:
      self._frozen_s = 0.0

    self._last_distance = float(distance)
    return False


def maneuver_direction_int(side: NavManeuverSide) -> int:
  """HUD cereal: -1 left, 0 none, +1 right."""
  if side == NavManeuverSide.LEFT:
    return -1
  if side == NavManeuverSide.RIGHT:
    return 1
  return 0


def maneuver_kind_label(maneuver_type: str | None) -> str:
  """HUD wording: 'turn' / 'exit' / 'roundabout' from Mapbox maneuverType."""
  mtype = (maneuver_type or "").strip().lower()
  if mtype in _EXIT_TYPES:
    return "exit"
  if mtype in _ROUNDABOUT_TYPES:
    return "roundabout"
  return "turn"


def nav_guided_slowdown_cue(maneuver_type: str | None, target_speed_ms: float, *,
                            is_metric: bool = False) -> str:
  """Driver-facing slowdown cue: why + how much (e.g. 'Slowing for turn · 15 mph')."""
  kind = maneuver_kind_label(maneuver_type)
  if target_speed_ms > 0.5:
    if is_metric:
      return f"Slowing for {kind} · {int(round(target_speed_ms * CV.MS_TO_KPH))} km/h"
    return f"Slowing for {kind} · {int(round(target_speed_ms * CV.MS_TO_MPH))} mph"
  return f"Slowing for {kind}"


# Cereal / RiView blockReason values (append-only contract with LongitudinalPlanSP.NavGuided)
BLOCK_REASON_NONE = "none"
BLOCK_REASON_BLINDSPOT = "blindspot"
BLOCK_REASON_ROAD_EDGE = "road_edge"
BLOCK_REASON_SPEED_HIGH = "speed_high"
BLOCK_REASON_DRIVER_OVERRIDE = "driver_override"
BLOCK_REASON_STALE_NAV = "stale_nav"

BLOCK_REASON_VALUES = frozenset({
  BLOCK_REASON_NONE,
  BLOCK_REASON_BLINDSPOT,
  BLOCK_REASON_ROAD_EDGE,
  BLOCK_REASON_SPEED_HIGH,
  BLOCK_REASON_DRIVER_OVERRIDE,
  BLOCK_REASON_STALE_NAV,
})


def nav_guided_block_cue(block_reason: str | None, *, lane_prep_active: bool = False,
                         maneuver_kind: int = 0) -> str:
  """Concise Level-2 HUD cue when holding for BSM / prep / override."""
  reason = (block_reason or BLOCK_REASON_NONE).strip().lower()
  if reason == BLOCK_REASON_BLINDSPOT:
    return "Waiting: BSM"
  if reason == BLOCK_REASON_ROAD_EDGE:
    return "Waiting: road edge"
  if reason == BLOCK_REASON_SPEED_HIGH:
    return "Waiting: speed"
  if reason == BLOCK_REASON_DRIVER_OVERRIDE:
    return "Waiting: override"
  if reason == BLOCK_REASON_STALE_NAV:
    return "Waiting: nav"
  if lane_prep_active:
    # Arterial intersection turn pocket vs highway exit / ramp
    if maneuver_kind == int(NavManeuverKind.TURN):
      return "Prep turn lane"
    return "Prep exit lane"
  return ""


def nav_guided_pre_action_cue(maneuver_direction: int, pre_action_s: float, *,
                              maneuver_kind: int = 1) -> str:
  """Directional Auto pre-action cue (e.g. '→ turn right in 1.7s')."""
  side = 'left' if maneuver_direction < 0 else 'right' if maneuver_direction > 0 else ''
  if maneuver_kind == int(NavManeuverKind.EXIT):
    kind = 'exit'
  elif maneuver_kind == int(NavManeuverKind.ROUNDABOUT):
    kind = 'roundabout'
  else:
    kind = 'turn'
  if pre_action_s > 0.05:
    arrow = '←' if maneuver_direction < 0 else '→' if maneuver_direction > 0 else ''
    label = f'{kind} {side}'.strip() if side else kind
    return f'{arrow} {label} in {pre_action_s:.1f}s'.strip()
  return f'Auto {kind} ready' if not side else f'Auto {kind} {side}'
