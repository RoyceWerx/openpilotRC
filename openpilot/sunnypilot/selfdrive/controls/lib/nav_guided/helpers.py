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


class NavManeuverSide(IntEnum):
  NONE = 0
  LEFT = 1
  RIGHT = 2


# Mapbox banner primary.type values that mean an intersection turn
_TURN_TYPES = frozenset({
  "turn",
  "end of road",
  "roundabout turn",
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


@dataclass(frozen=True)
class NavManeuver:
  kind: NavManeuverKind
  side: NavManeuverSide
  distance: float  # m
  maneuver_type: str
  maneuver_modifier: str

  @property
  def valid(self) -> bool:
    return self.kind != NavManeuverKind.NONE and self.side != NavManeuverSide.NONE and self.distance >= 0.


def _side_from_modifier(modifier: str) -> NavManeuverSide:
  mod = (modifier or "").strip().lower()
  if mod in _LEFT_MODIFIERS:
    return NavManeuverSide.LEFT
  if mod in _RIGHT_MODIFIERS:
    return NavManeuverSide.RIGHT
  return NavManeuverSide.NONE


def parse_nav_maneuver(maneuver_type: str | None,
                       maneuver_modifier: str | None,
                       maneuver_distance: float | None) -> NavManeuver:
  """Classify a navInstruction into turn / exit / none.

  Fail-safe: missing type, unknown type, straight-only, or bad distance → NONE.
  """
  mtype = (maneuver_type or "").strip().lower()
  modifier = (maneuver_modifier or "").strip().lower()
  try:
    distance = float(maneuver_distance) if maneuver_distance is not None else -1.0
  except (TypeError, ValueError):
    distance = -1.0

  if not mtype or distance < 0. or not (distance == distance):  # NaN check
    return NavManeuver(NavManeuverKind.NONE, NavManeuverSide.NONE, -1.0, mtype, modifier)

  side = _side_from_modifier(modifier)
  if side == NavManeuverSide.NONE:
    return NavManeuver(NavManeuverKind.NONE, NavManeuverSide.NONE, distance, mtype, modifier)

  if mtype in _TURN_TYPES:
    # uturn is a turn; slight left/right on a plain "turn" is still a turn desire
    return NavManeuver(NavManeuverKind.TURN, side, distance, mtype, modifier)

  if mtype in _EXIT_TYPES:
    return NavManeuver(NavManeuverKind.EXIT, side, distance, mtype, modifier)

  # "notification" with a side often precedes an exit lane decision
  if mtype == "notification" and modifier in ("left", "right", "slight left", "slight right"):
    return NavManeuver(NavManeuverKind.EXIT, side, distance, mtype, modifier)

  return NavManeuver(NavManeuverKind.NONE, NavManeuverSide.NONE, distance, mtype, modifier)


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


def maneuver_direction_int(side: NavManeuverSide) -> int:
  """HUD cereal: -1 left, 0 none, +1 right."""
  if side == NavManeuverSide.LEFT:
    return -1
  if side == NavManeuverSide.RIGHT:
    return 1
  return 0
