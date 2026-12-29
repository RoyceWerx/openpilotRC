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
# Allow nav turns up to this speed (m/s); above this, treat as lane-change territory
TURN_DESIRE_MAX_SPEED = 25.0 * CV.MPH_TO_MS

# Highway exit lane change window (m) and minimum speed
EXIT_LC_MAX_M = 250.0
EXIT_LC_MIN_M = 40.0
EXIT_LC_MIN_SPEED = 20.0 * CV.MPH_TO_MS  # matches DesireHelper.LANE_CHANGE_SPEED_MIN

NAV_STALE_S = 3.0


class NavGuidedDesire:
  """Suggests turn / lane-change intents from a fresh navInstruction."""

  def __init__(self):
    self.params = Params()
    self.frame = 0
    self.enabled = self.params.get_bool("NavGuidedDriving")
    self.trigger_mode = NavGuidedTriggerMode(
      self.params.get("NavGuidedTriggerMode", return_default=True) or NavGuidedTriggerMode.BLINKER_CONFIRM
    )

    self.turn_direction = TurnDirection.none
    self.lane_change_direction = LaneChangeDirection.none
    # Hands-free: ask DesireHelper to auto-start the LC (like ALC nudgeless)
    self.auto_lane_change = False
    # Hands-free turn: inject turn without requiring blinker
    self.hands_free_turn = False

    self._suppressed = False  # driver override this episode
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
    self.hands_free_turn = False

  def _driver_override(self, CS, nav_side: NavManeuverSide) -> bool:
    """Cancel immediately on opposite blinker, brake, or opposing steer nudge."""
    opposite_blinker = (
      (nav_side == NavManeuverSide.LEFT and CS.rightBlinker and not CS.leftBlinker) or
      (nav_side == NavManeuverSide.RIGHT and CS.leftBlinker and not CS.rightBlinker)
    )
    if opposite_blinker:
      return True
    if CS.brakePressed:
      return True
    # Opposite steering torque while pressed cancels a hands-free request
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
             nav_fresh: bool | None = None, now: float | None = None) -> None:
    """Update suggested turn / lane-change from nav.

    `nav_instruction` is the cereal NavInstruction reader, or None when absent.
    DesireHelper applies BSM / road-edge / cooldown on top of these suggestions.
    """
    self.frame += 1
    self._update_params()
    self._clear()

    if not self.enabled or not lateral_active:
      self._suppressed = False
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    fresh = nav_fresh if nav_fresh is not None else True
    if nav_instruction is None or not fresh:
      self._suppressed = False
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
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    if self._driver_override(CS, maneuver.side):
      self._suppressed = True

    if self._suppressed:
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    hands_free = self.trigger_mode == NavGuidedTriggerMode.HANDS_FREE
    confirmed = (
      self._blinker_matches(CS, maneuver.side) or
      self._steering_nudge_matches(CS, maneuver.side, lateral_active)
    )

    # --- Intersection turns ---
    if maneuver.kind == NavManeuverKind.TURN:
      in_window = TURN_DESIRE_MIN_M <= maneuver.distance <= TURN_DESIRE_MAX_M
      speed_ok = CS.vEgo <= TURN_DESIRE_MAX_SPEED
      blindspot = (blindspot_left if maneuver.side == NavManeuverSide.LEFT else blindspot_right)
      if in_window and speed_ok and not blindspot:
        if hands_free or confirmed:
          self.turn_direction = (
            TurnDirection.turnLeft if maneuver.side == NavManeuverSide.LEFT else TurnDirection.turnRight
          )
          self.hands_free_turn = hands_free and not confirmed

    # --- Highway exit / fork lane changes ---
    elif maneuver.kind == NavManeuverKind.EXIT:
      in_window = EXIT_LC_MIN_M <= maneuver.distance <= EXIT_LC_MAX_M
      speed_ok = CS.vEgo >= EXIT_LC_MIN_SPEED
      blindspot = (blindspot_left if maneuver.side == NavManeuverSide.LEFT else blindspot_right)
      edge = (left_edge if maneuver.side == NavManeuverSide.LEFT else right_edge)
      if in_window and speed_ok and not blindspot and not edge:
        if hands_free or confirmed:
          self.lane_change_direction = (
            LaneChangeDirection.left if maneuver.side == NavManeuverSide.LEFT else LaneChangeDirection.right
          )
          # Auto-start when hands-free, or when blinker-confirm already has blinker
          # (nudge path still goes through DesireHelper torque_applied)
          self.auto_lane_change = hands_free or self._blinker_matches(CS, maneuver.side)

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
