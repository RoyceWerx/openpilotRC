"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Nav-aware pre-turn / pre-exit slowdown.

Feeds a v_target into LongitudinalPlannerSP's min-blend alongside SCC Vision/Map
so it cooperates instead of fighting. Comfortable decel/jerk limits keep the
R1S from slamming the brakes when maneuverDistance shrinks.
"""
from __future__ import annotations

import math
import time

import openpilot.cereal.messaging as messaging
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.helpers import (
  NavManeuverKind,
  nav_instruction_fresh,
  parse_nav_maneuver,
)

# Start decelerating this far from the maneuver (m)
TURN_SLOWDOWN_START_M = 160.0
EXIT_SLOWDOWN_START_M = 320.0

# Target speed at the maneuver (m/s)
TURN_TARGET_SPEED = 15.0 * CV.MPH_TO_MS   # ~6.7 m/s — intersection turn
EXIT_TARGET_SPEED = 40.0 * CV.MPH_TO_MS   # ~17.9 m/s — highway off-ramp

# Comfortable longitudinal limits (aligned with SCC-Map style)
TARGET_ACCEL_MIN = -1.2   # m/s^2
TARGET_JERK_MIN = -0.6    # m/s^3
RELEASE_ACCEL = 0.4       # m/s^2 soft release when maneuver ends
MIN_SLOWDOWN_SPEED = 5.0 * CV.MPH_TO_MS  # do not command below this via nav alone

# Hold the target this many seconds of distance before the maneuver
TARGET_OFFSET_S = 1.0

NAV_STALE_S = 3.0


def _required_decel(v_ego: float, v_target: float, distance: float) -> float:
  """Constant-accel decel needed to reach v_target over `distance` meters."""
  if distance <= 0.5 or v_ego <= v_target:
    return 0.0
  # v^2 = v0^2 + 2 a d  →  a = (v^2 - v0^2) / (2 d)
  return (v_target ** 2 - v_ego ** 2) / (2.0 * distance)


def compute_nav_slowdown_target(v_ego: float, a_ego: float, distance: float,
                                v_maneuver: float, start_distance: float) -> tuple[float, float]:
  """Return (v_target, a_target) for a comfortable approach, or (unset, 0) if none.

  Pure function — unit-tested without Params / SubMaster.
  """
  if distance < 0. or distance > start_distance or v_ego <= v_maneuver + 0.3:
    return V_CRUISE_UNSET, 0.0

  # Extra distance so we arrive at target slightly before the maneuver point
  approach_distance = max(distance - max(v_maneuver, 1.0) * TARGET_OFFSET_S, 0.5)

  a_needed = _required_decel(v_ego, v_maneuver, approach_distance)
  a_cmd = max(a_needed, TARGET_ACCEL_MIN)

  # Jerk-limit: don't jump a_ego down faster than TARGET_JERK_MIN
  a_jerk_limited = max(a_cmd, a_ego + TARGET_JERK_MIN * DT_MDL * 20)  # ~1 s horizon feel
  a_jerk_limited = max(a_jerk_limited, TARGET_ACCEL_MIN)

  # Project a short-horizon v_target so the cruise blend decelerates smoothly
  # without undershooting hard (same idea as SCC-Vision's no-overshoot horizon)
  horizon = 4.0
  v_proj = max(v_ego + a_jerk_limited * horizon, v_maneuver, MIN_SLOWDOWN_SPEED)

  # If we still have plenty of room, keep v_target closer to cruise by using
  # the kinematic coast speed at the maneuver rather than slamming now.
  if a_needed > TARGET_ACCEL_MIN * 0.5:
    # Mild: coast toward maneuver speed
    v_proj = max(v_maneuver, min(v_proj, v_ego + a_jerk_limited * horizon))

  return float(v_proj), float(a_jerk_limited)


class NavGuidedSlowdown:
  """Produces a cruise-style v_target for LongitudinalPlannerSP min-blend."""

  output_v_target: float = V_CRUISE_UNSET
  output_a_target: float = 0.0

  def __init__(self):
    self.params = Params()
    self.frame = -1
    self.enabled = self.params.get_bool("NavGuidedDriving")
    self.is_enabled = False
    self.is_active = False
    self.v_target = V_CRUISE_UNSET
    self.a_target = 0.0

  def _update_params(self) -> None:
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.enabled = self.params.get_bool("NavGuidedDriving")

  def _reset_output(self) -> None:
    self.v_target = V_CRUISE_UNSET
    self.a_target = 0.0
    self.is_active = False
    self.output_v_target = V_CRUISE_UNSET
    self.output_a_target = 0.0

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool,
             v_ego: float, a_ego: float, v_cruise: float, now: float | None = None) -> None:
    self.frame += 1
    self._update_params()

    self.is_enabled = bool(self.enabled and long_enabled)
    if not self.is_enabled or long_override:
      # Soft release if we were actively slowing
      if self.is_active and v_ego + 0.5 < v_cruise:
        self.a_target = RELEASE_ACCEL
        self.v_target = min(v_cruise, v_ego + RELEASE_ACCEL * 4.0)
        self.output_v_target = self.v_target
        self.output_a_target = self.a_target
        self.is_active = False
        return
      self._reset_output()
      return

    if not nav_instruction_fresh(sm, max_age=NAV_STALE_S, now=now if now is not None else time.monotonic()):
      self._reset_output()
      return

    ni = sm["navInstruction"]
    maneuver = parse_nav_maneuver(ni.maneuverType, ni.maneuverModifier, ni.maneuverDistance)
    if not maneuver.valid:
      self._reset_output()
      return

    if maneuver.kind == NavManeuverKind.TURN:
      v_maneuver, start_m = TURN_TARGET_SPEED, TURN_SLOWDOWN_START_M
    elif maneuver.kind == NavManeuverKind.EXIT:
      v_maneuver, start_m = EXIT_TARGET_SPEED, EXIT_SLOWDOWN_START_M
    else:
      self._reset_output()
      return

    v_t, a_t = compute_nav_slowdown_target(v_ego, a_ego, maneuver.distance, v_maneuver, start_m)
    if v_t >= V_CRUISE_UNSET - 1.0 or not math.isfinite(v_t):
      self._reset_output()
      return

    # Never raise the cruise setpoint — only slow down
    if v_t >= v_cruise:
      self._reset_output()
      return

    self.v_target = v_t
    self.a_target = a_t
    self.is_active = True
    self.output_v_target = v_t
    self.output_a_target = a_t
