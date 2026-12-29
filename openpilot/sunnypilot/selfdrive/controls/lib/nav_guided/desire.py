"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Nav-triggered intersection turns and highway-exit lane changes.

Runs inside DesireHelper so Jetlink big-model and on-device small-model paths
share the same rising-edge / re-pulse / cooldown / BSM / road-edge guardrails.
"""
from __future__ import annotations

import time

from openpilot.cereal import log, custom
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.geometry import (
  RouteGeometry,
  desire_distance_window,
  fallback_geometry,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.helpers import (
  NavGuidedTriggerMode,
  NavManeuverKind,
  NavManeuverSide,
  nav_instruction_fresh,
  parse_nav_maneuver,
)

TurnDirection = custom.ModelDataV2SP.TurnDirection
LaneChangeDirection = log.LaneChangeDirection

# Intersection turn: request turn desire inside this distance (m)
TURN_DESIRE_MAX_M = 90.0
TURN_DESIRE_MIN_M = 2.0
TURN_DESIRE_MAX_SPEED = 25.0 * CV.MPH_TO_MS

# Highway exit lane change window (m) and minimum speed
EXIT_LC_MAX_M = 250.0
EXIT_LC_MIN_M = 40.0
EXIT_LC_MIN_SPEED = 20.0 * CV.MPH_TO_MS

NAV_STALE_S = 3.0

# Exit-bearing completion: once heading change reaches this fraction of the
# geometry turn angle, the turn is "far enough" — stop re-pulsing (started).
# Past this fraction, release the turn desire even if the blinker is still on
# so the R1S doesn't cut the inside / hold into the next driveway.
EXIT_BEARING_STARTED_FRAC = 0.55
EXIT_BEARING_COMPLETE_FRAC = 0.92


class NavGuidedDesire:
  """Suggests turn / lane-change intents from a fresh navInstruction (+ optional geometry)."""

  def __init__(self):
    self.params = Params()
    self.frame = 0
    self.enabled = self.params.get_bool("NavGuidedDriving")
    self.trigger_mode = NavGuidedTriggerMode(
      self.params.get("NavGuidedTriggerMode", return_default=True) or NavGuidedTriggerMode.BLINKER_CONFIRM
    )

    self.turn_direction = TurnDirection.none
    self.lane_change_direction = LaneChangeDirection.none
    # Auto mode: ask DesireHelper to auto-start the LC (like ALC nudgeless)
    self.auto_lane_change = False
    self.auto_turn = False

    # Geometry hints for DesireHelper turn latch / completion
    self.exit_bearing_delta_rad = 0.0
    self.turn_complete = False  # heading has swept through the geometry turn

    self._suppressed = False  # latched cancel (opposite blinker / opposing steer)
    self._prev_left_blinker = False
    self._prev_right_blinker = False

  def _update_params(self) -> None:
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.enabled = self.params.get_bool("NavGuidedDriving")
      raw = self.params.get("NavGuidedTriggerMode", return_default=True)
      try:
        self.trigger_mode = NavGuidedTriggerMode(int(raw if raw is not None else 0))
      except (TypeError, ValueError):
        self.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM

  def _clear(self) -> None:
    self.turn_direction = TurnDirection.none
    self.lane_change_direction = LaneChangeDirection.none
    self.auto_lane_change = False
    self.auto_turn = False
    self.turn_complete = False

  def _hard_cancel(self, CS, nav_side: NavManeuverSide) -> bool:
    """Opposite blinker or opposing steer — latches suppress until matching blinker rises."""
    opposite_blinker = (
      (nav_side == NavManeuverSide.LEFT and CS.rightBlinker and not CS.leftBlinker) or
      (nav_side == NavManeuverSide.RIGHT and CS.leftBlinker and not CS.rightBlinker)
    )
    if opposite_blinker:
      return True
    if CS.steeringPressed:
      if nav_side == NavManeuverSide.LEFT and CS.steeringTorque < -0.5:
        return True
      if nav_side == NavManeuverSide.RIGHT and CS.steeringTorque > 0.5:
        return True
    return False

  def _blinker_matches(self, CS, side: NavManeuverSide) -> bool:
    if side == NavManeuverSide.LEFT:
      return bool(CS.leftBlinker and not CS.rightBlinker)
    if side == NavManeuverSide.RIGHT:
      return bool(CS.rightBlinker and not CS.leftBlinker)
    return False

  def _matching_blinker_rising(self, CS, side: NavManeuverSide) -> bool:
    if side == NavManeuverSide.LEFT:
      return bool(CS.leftBlinker and not self._prev_left_blinker)
    if side == NavManeuverSide.RIGHT:
      return bool(CS.rightBlinker and not self._prev_right_blinker)
    return False

  def _steering_nudge_matches(self, CS, side: NavManeuverSide, lateral_active: bool) -> bool:
    if not (lateral_active and CS.steeringPressed):
      return False
    if side == NavManeuverSide.LEFT:
      return CS.steeringTorque > 0
    if side == NavManeuverSide.RIGHT:
      return CS.steeringTorque < 0
    return False

  def update(self, CS, lateral_active: bool, nav_instruction, *,
             blindspot_left: bool = False, blindspot_right: bool = False,
             left_edge: bool = False, right_edge: bool = False,
             nav_fresh: bool | None = None, now: float | None = None,
             geometry: RouteGeometry | None = None,
             turn_heading_rad: float = 0.0) -> None:
    """Update suggested turn / lane-change from nav.

    `geometry` (optional) widens/narrows the desire window and drives exit-bearing
    completion. `turn_heading_rad` is DesireHelper's accumulated heading toward
    the signalled side — used with geometry to finish the turn cleanly.
    """
    self.frame += 1
    self._update_params()
    self._clear()

    if not self.enabled or not lateral_active:
      self._suppressed = False
      self.exit_bearing_delta_rad = 0.0
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    fresh = nav_fresh if nav_fresh is not None else True
    if nav_instruction is None or not fresh:
      self._suppressed = False
      self.exit_bearing_delta_rad = 0.0
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    maneuver = parse_nav_maneuver(
      nav_instruction.maneuverType,
      nav_instruction.maneuverModifier,
      nav_instruction.maneuverDistance,
    )
    if not maneuver.valid:
      self._suppressed = False
      self.exit_bearing_delta_rad = 0.0
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    # Fresh matching blinker rising edge re-arms after a hard cancel (or brake-tap aftermath)
    if self._matching_blinker_rising(CS, maneuver.side):
      self._suppressed = False

    if self._hard_cancel(CS, maneuver.side):
      self._suppressed = True

    # Brake blocks this frame only — tapping for a red light must not latch forever
    blocked = self._suppressed or CS.brakePressed

    geom = geometry if (geometry is not None and geometry.valid) else fallback_geometry(maneuver.kind, maneuver.maneuver_modifier)
    self.exit_bearing_delta_rad = geom.exit_bearing_delta_rad

    # Exit-bearing completion: heading has swept through the geometry turn
    if maneuver.kind == NavManeuverKind.TURN and geom.exit_bearing_delta_rad > 0.1:
      frac = turn_heading_rad / geom.exit_bearing_delta_rad
      self.turn_complete = frac >= EXIT_BEARING_COMPLETE_FRAC
    else:
      self.turn_complete = False

    if blocked or self.turn_complete:
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    auto_mode = self.trigger_mode == NavGuidedTriggerMode.AUTO
    confirmed = (
      self._blinker_matches(CS, maneuver.side) or
      self._steering_nudge_matches(CS, maneuver.side, lateral_active)
    )

    # --- Intersection turns ---
    if maneuver.kind == NavManeuverKind.TURN:
      d_min, d_max = desire_distance_window(maneuver.kind, geom, TURN_DESIRE_MIN_M, TURN_DESIRE_MAX_M)
      in_window = d_min <= maneuver.distance <= d_max
      speed_ok = CS.vEgo <= TURN_DESIRE_MAX_SPEED
      blindspot = (blindspot_left if maneuver.side == NavManeuverSide.LEFT else blindspot_right)
      if in_window and speed_ok and not blindspot:
        if auto_mode or confirmed:
          self.turn_direction = (
            TurnDirection.turnLeft if maneuver.side == NavManeuverSide.LEFT else TurnDirection.turnRight
          )
          self.auto_turn = auto_mode and not confirmed

    # --- Highway exit / fork lane changes ---
    elif maneuver.kind == NavManeuverKind.EXIT:
      in_window = EXIT_LC_MIN_M <= maneuver.distance <= EXIT_LC_MAX_M
      speed_ok = CS.vEgo >= EXIT_LC_MIN_SPEED
      blindspot = (blindspot_left if maneuver.side == NavManeuverSide.LEFT else blindspot_right)
      edge = (left_edge if maneuver.side == NavManeuverSide.LEFT else right_edge)
      if in_window and speed_ok and not blindspot and not edge:
        if auto_mode or confirmed:
          self.lane_change_direction = (
            LaneChangeDirection.left if maneuver.side == NavManeuverSide.LEFT else LaneChangeDirection.right
          )
          self.auto_lane_change = auto_mode or self._blinker_matches(CS, maneuver.side)

    self._prev_left_blinker = CS.leftBlinker
    self._prev_right_blinker = CS.rightBlinker


def nav_instruction_from_sm(sm, now: float | None = None):
  """Return (nav_instruction_or_None, fresh: bool) for DesireHelper / tests."""
  if sm is None:
    return None, False
  fresh = nav_instruction_fresh(sm, max_age=NAV_STALE_S, now=now if now is not None else time.monotonic())
  if not fresh:
    return None, False
  return sm["navInstruction"], True
