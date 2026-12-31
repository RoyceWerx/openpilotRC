"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Nav-aware pre-turn / pre-exit slowdown.

Feeds a v_target into LongitudinalPlannerSP's min-blend alongside SCC Vision/Map
so it cooperates instead of fighting. Comfortable decel/jerk limits keep the
R1S from slamming the brakes when maneuverDistance shrinks. Target speed is
geometry-aware when navRoute is available.
"""
from __future__ import annotations

import math
import time

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.navigation.rivian_route_match import read_nav_route_handoff
# Match LongitudinalPlanner.A_CRUISE_MIN without importing the planner (circular).
A_CRUISE_MIN = -0.5
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.distance import DeadReckonedDistance
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.geometry import (
  A_LAT_COMFORT,
  CHAIN_CURVATURE_LOOKAHEAD_M,
  DEFAULT_STEER_RATIO,
  DEFAULT_WHEELBASE_M,
  EXIT_SPEED_MIN,
  ROUNDABOUT_SPEED_MIN,
  RoutePolylineCache,
  TURN_SPEED_MIN,
  apply_rack_headroom,
  fallback_geometry,
  is_slight_gentle_curve,
  peak_curvature_lookahead,
  peak_curvature_rate_from_xy,
  resolve_geometry_from_sm,
  target_speed_from_geometry,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.desire import (
  ARTERIAL_LANE_PREP_MAX_M,
  ARTERIAL_LANE_PREP_MIN_M,
  EXIT_LC_MAX_M,
  EXIT_LC_MIN_M,
  ROUNDABOUT_DESIRE_MAX_M,
  ROUNDABOUT_DESIRE_MAX_SPEED,
  ROUNDABOUT_DESIRE_MIN_M,
  TURN_DESIRE_MAX_M,
  TURN_DESIRE_MAX_SPEED,
  TURN_DESIRE_MIN_M,
  WINDOW_HYSTERESIS_M,
  exit_lc_max_distance,
  lane_guidance_supports,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.helpers import (
  BLOCK_REASON_BLINDSPOT,
  BLOCK_REASON_DRIVER_OVERRIDE,
  BLOCK_REASON_NONE,
  BLOCK_REASON_ROAD_EDGE,
  BLOCK_REASON_SPEED_HIGH,
  BLOCK_REASON_STALE_NAV,
  FrozenDistanceTracker,
  NavGuidedTriggerMode,
  NavManeuver,
  NavManeuverKind,
  NavManeuverSide,
  maneuver_direction_int,
  nav_instruction_fresh,
  next_chained_maneuver,
  parse_nav_maneuver,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.pre_action import PreActionCountdown

# Reference start distances (used as floors/ceilings around the speed-dependent plan)
TURN_SLOWDOWN_START_M = 160.0
EXIT_SLOWDOWN_START_M = 320.0
ROUNDABOUT_SLOWDOWN_START_M = 140.0
# Heavy exit decel only this close — LC window opens earlier (see desire.EXIT_LC_MAX_M)
EXIT_HEAVY_DECEL_M = 120.0
# In-lane gentle floor before the heavy window (keep highway travel lane near cruise)
EXIT_GENTLE_FLOOR = 55.0 * CV.MPH_TO_MS

# Legacy fixed targets kept for tests / fallback reference
TURN_TARGET_SPEED = 15.0 * CV.MPH_TO_MS
EXIT_TARGET_SPEED = 40.0 * CV.MPH_TO_MS
ROUNDABOUT_TARGET_SPEED = 13.0 * CV.MPH_TO_MS

# Comfortable longitudinal limits.
# Planning accel uses |A_CRUISE_MIN| so start distance isn't undershot when the
# cruise law (capped at -0.5) is the path that actually decelerates.
TARGET_ACCEL_MIN = -1.2   # m/s^2 — allowed seed into MPC; cruise law still uses A_CRUISE_MIN
TARGET_JERK_MIN = -0.6    # m/s^3  — onset of braking (never slam)
TARGET_JERK_MAX = 0.45    # m/s^3  — ease off the brake without a spike
RELEASE_ACCEL = 0.35      # m/s^2 soft release when maneuver ends / nav goes stale
RELEASE_RAMP_S = 2.5      # multi-frame ease-out release (heavy EV + regen)
MIN_SLOWDOWN_SPEED = 5.0 * CV.MPH_TO_MS
# Between cruise-law |A_CRUISE_MIN| (0.5) and TARGET_ACCEL_MIN (1.2): early enough
# that a 55 mph turn / 75 mph exit doesn't undershoot when MPC + cruise share the work.
SLOWDOWN_PLAN_ACCEL = 0.8
SLOWDOWN_START_BUFFER_M = 40.0
# Front-load fraction of the constant-accel profile so late braking never spikes.
# progress=0 at start_distance, progress=1 at the apex → ease-in cubic on |a|.
DECEL_EASE_IN_POWER = 1.35

TARGET_OFFSET_S = 1.0
NAV_STALE_S = 3.0
EXIT_LC_MIN_SPEED = 20.0 * CV.MPH_TO_MS

# Maneuver-stability dwell: block aggressive aTarget until type/modifier hold steady.
# Transient rematch instruction flips (< 0.8 s) must not stab TARGET_ACCEL_MIN on a straightaway.
MANEUVER_STABILITY_DWELL_S = 0.8
MANEUVER_DISTANCE_JITTER_M = 5.0  # tolerate minor GPS jitter while still "approaching"
AGGRESSIVE_DECEL_M_S2 = -0.25  # aTarget below this requires a stable maneuver dwell


def slowdown_start_distance(v_ego: float, v_target: float, *,
                            floor_m: float, ceiling_m: float,
                            a_comfort: float = SLOWDOWN_PLAN_ACCEL,
                            buffer_m: float = SLOWDOWN_START_BUFFER_M) -> float:
  """Speed-dependent start distance so 55 mph turns / 75 mph exits don't undershoot."""
  if v_ego <= v_target or a_comfort <= 1e-3:
    return floor_m
  needed = (v_ego ** 2 - v_target ** 2) / (2.0 * a_comfort) + buffer_m
  return float(np.clip(needed, floor_m, ceiling_m))


def _required_decel(v_ego: float, v_target: float, distance: float) -> float:
  """Constant-accel decel needed to reach v_target over `distance` meters."""
  if distance <= 0.5 or v_ego <= v_target:
    return 0.0
  return (v_target ** 2 - v_ego ** 2) / (2.0 * distance)


def _shaped_decel(a_needed: float, distance: float, start_distance: float) -> float:
  """Ease-in |a| early in the window so the R1S never gets a late braking spike.

  At the outer edge we ask for a fraction of the constant-accel need; as we
  approach the apex the fraction rises smoothly to 1.0. Cap still applies.
  """
  if start_distance <= 1.0 or a_needed >= -1e-6:
    return a_needed
  # progress: 0 at start_distance, 1 near the apex
  progress = float(np.clip(1.0 - distance / start_distance, 0.0, 1.0))
  gain = progress ** DECEL_EASE_IN_POWER
  # Never ask for less than ~35% of needed once we're inside the window —
  # that keeps the integral on track without a last-second dump.
  gain = max(gain, 0.35)
  return max(a_needed * gain, TARGET_ACCEL_MIN)


def _vehicle_geometry_params(sm) -> tuple[float, float]:
  """Optional vehicleParameters.steerRatio override; wheelbase stays R1 default.

  Fail-safe: missing/invalid → DEFAULT_WHEELBASE_M / DEFAULT_STEER_RATIO.
  """
  wheelbase = DEFAULT_WHEELBASE_M
  steer_ratio = DEFAULT_STEER_RATIO
  try:
    if sm is not None and sm.seen.get("vehicleParameters", False):
      vp = sm["vehicleParameters"]
      sr = float(getattr(vp, "steerRatio", 0.0) or 0.0)
      if math.isfinite(sr) and 5.0 <= sr <= 30.0:
        steer_ratio = sr
  except Exception:
    pass
  return wheelbase, steer_ratio


def _model_v2_curvature_rate(sm) -> float:
  """Peak |dκ/ds| from live modelV2 path in [4 m, 30 m], or 0.0 if unusable."""
  try:
    if sm is None:
      return 0.0
    # modelV2 is the plannerd poll — prefer seen when present, else try read
    seen = sm.seen.get("modelV2", True) if hasattr(sm, "seen") else True
    if not seen:
      return 0.0
    pos = sm["modelV2"].position
    return peak_curvature_rate_from_xy(pos.x, pos.y)
  except Exception:
    return 0.0


def _kind_speed_floor(kind: NavManeuverKind) -> float:
  if kind == NavManeuverKind.EXIT:
    return EXIT_SPEED_MIN
  if kind == NavManeuverKind.ROUNDABOUT:
    return ROUNDABOUT_SPEED_MIN
  return TURN_SPEED_MIN


def compute_nav_slowdown_target(v_ego: float, a_ego: float, distance: float,
                                v_maneuver: float, start_distance: float,
                                a_prev_cmd: float = 0.0) -> tuple[float, float]:
  """Return (v_target, a_target) for a comfortable approach, or (unset, 0) if none.

  Jerk-limits a_target against the previous *commanded* a_target (not noisy a_ego).
  Deceleration is ease-in shaped so a heavy EV with strong regen never spikes late.
  """
  del a_ego  # intentionally unused — jerk limit uses a_prev_cmd
  if distance < 0. or distance > start_distance or v_ego <= v_maneuver + 0.3:
    return V_CRUISE_UNSET, 0.0

  approach_distance = max(distance - max(v_maneuver, 1.0) * TARGET_OFFSET_S, 0.5)
  a_needed = _required_decel(v_ego, v_maneuver, approach_distance)
  a_shaped = _shaped_decel(a_needed, distance, start_distance)
  a_cmd = max(a_shaped, TARGET_ACCEL_MIN)
  # Bidirectional jerk limit: onset of braking AND release of braking
  a_jerk_limited = float(np.clip(
    a_cmd,
    a_prev_cmd + TARGET_JERK_MIN * DT_MDL,
    a_prev_cmd + TARGET_JERK_MAX * DT_MDL,
  ))
  a_jerk_limited = max(a_jerk_limited, TARGET_ACCEL_MIN)
  # Never command acceleration while still approaching the maneuver
  a_jerk_limited = min(a_jerk_limited, 0.0)

  horizon = 4.0
  v_proj = max(v_ego + a_jerk_limited * horizon, v_maneuver, MIN_SLOWDOWN_SPEED)

  return float(v_proj), float(a_jerk_limited)


class NavGuidedSlowdown:
  """Produces a cruise-style v_target for LongitudinalPlannerSP min-blend + HUD fields."""

  output_v_target: float = V_CRUISE_UNSET
  output_a_target: float = 0.0

  def __init__(self):
    self.params = Params()
    self.frame = -1
    self.enabled = self.params.get_bool("NavGuidedDriving")
    self.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
    # Align HUD / Auto-chime turn gate with DesireHelper (LaneTurnValue soft cap)
    self.lane_turn_value = float(self.params.get("LaneTurnValue", return_default=True) or 20.0) * CV.MPH_TO_MS
    self.is_enabled = False
    self.is_active = False
    self.v_target = V_CRUISE_UNSET
    self.a_target = 0.0
    self._prev_a_cmd = 0.0
    self._releasing = False
    self._release_elapsed_s = 0.0
    self._release_v0 = V_CRUISE_UNSET
    self._approach_start_m = None

    # HUD / cereal status
    self.awaiting_confirm = False
    self.about_to_fire = False
    self.maneuver_direction = 0
    self.maneuver_distance = 0.0
    self.target_speed = 0.0
    self.geometry_turn_angle_deg = 0.0
    self.geometry_from_route = False
    self.pre_action_s = 0.0
    self.maneuver_kind = 0  # NavManeuverKind int
    self.chime_request = False
    self.route_source = ""  # rivian_google_maps | mapbox_fallback | ""
    self.block_reason = BLOCK_REASON_NONE
    self.lane_prep_active = False

    self._frozen = FrozenDistanceTracker()
    self._distance = DeadReckonedDistance()
    self._route_cache = RoutePolylineCache()
    self._pre_action = PreActionCountdown()
    self._maneuver_key = None
    self._last_raw_tick_time: float | None = None
    self._in_desire_window = False
    self._route_source_frame = -10_000
    # (maneuverType, maneuverModifier) dwell tracker for aggressive-decel gate
    self._stability_type: str | None = None
    self._stability_modifier: str | None = None
    self._stability_distance: float | None = None
    self._stability_elapsed_s = 0.0

  def _update_params(self) -> None:
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.enabled = self.params.get_bool("NavGuidedDriving")
      if not self.enabled:
        return
      raw = self.params.get("NavGuidedTriggerMode", return_default=True)
      try:
        self.trigger_mode = NavGuidedTriggerMode(int(raw if raw is not None else 0))
      except (TypeError, ValueError):
        self.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
      try:
        self.lane_turn_value = float(self.params.get("LaneTurnValue", return_default=True) or 20.0) * CV.MPH_TO_MS
      except (TypeError, ValueError):
        self.lane_turn_value = 20.0 * CV.MPH_TO_MS

  def _clear_hud(self) -> None:
    self.awaiting_confirm = False
    self.about_to_fire = False
    self.maneuver_direction = 0
    self.maneuver_distance = 0.0
    self.target_speed = 0.0
    self.geometry_turn_angle_deg = 0.0
    self.geometry_from_route = False
    self.pre_action_s = 0.0
    self.maneuver_kind = 0
    self.chime_request = False
    self.block_reason = BLOCK_REASON_NONE
    self.lane_prep_active = False
    self._pre_action.reset()

  def _refresh_route_source(self) -> None:
    """Best-effort read of navd's routeSource stamp (RiView / HUD). ~1 Hz."""
    if self.frame - self._route_source_frame < int(1.0 / DT_MDL):
      return
    self._route_source_frame = self.frame
    try:
      data = read_nav_route_handoff()
      src = data.get("routeSource") if isinstance(data, dict) else None
      self.route_source = str(src) if isinstance(src, str) else ""
    except Exception:
      pass

  def _reset_maneuver_stability(self) -> None:
    self._stability_type = None
    self._stability_modifier = None
    self._stability_distance = None
    self._stability_elapsed_s = 0.0

  def _maneuver_stable_for_aggressive_decel(self, maneuver_type: str, maneuver_modifier: str,
                                            distance: float) -> bool:
    """True after MANEUVER_STABILITY_DWELL_S of unchanged type/modifier approaching the apex.

    Distance must be non-increasing within MANEUVER_DISTANCE_JITTER_M. A type/modifier
    flip or large upward distance jump resets the dwell — transient rematch blips cannot
    command aTarget < AGGRESSIVE_DECEL_M_S2. Real turns from >100 m easily satisfy this
    before slowdown onset.
    """
    mtype = (maneuver_type or "").strip().lower()
    mmod = (maneuver_modifier or "").strip().lower()
    if (mtype, mmod) != (self._stability_type, self._stability_modifier):
      self._stability_type = mtype
      self._stability_modifier = mmod
      self._stability_distance = float(distance)
      self._stability_elapsed_s = 0.0
      return False

    prev = self._stability_distance if self._stability_distance is not None else float(distance)
    if float(distance) > prev + MANEUVER_DISTANCE_JITTER_M:
      self._stability_distance = float(distance)
      self._stability_elapsed_s = 0.0
      return False

    if float(distance) < prev:
      self._stability_distance = float(distance)
    self._stability_elapsed_s += DT_MDL
    return self._stability_elapsed_s + 1e-9 >= MANEUVER_STABILITY_DWELL_S

  def _reset_tracking(self) -> None:
    self._frozen.reset()
    self._distance.reset()
    self._last_raw_tick_time = None
    self._maneuver_key = None
    self._in_desire_window = False
    self._pre_action.reset()
    self._reset_maneuver_stability()

  def _turn_speed_ok(self, v_ego: float, *, roundabout: bool = False) -> bool:
    """Same LaneTurnValue clamp as NavGuidedDesire._turn_speed_ok."""
    hard = ROUNDABOUT_DESIRE_MAX_SPEED if roundabout else TURN_DESIRE_MAX_SPEED
    cap = min(hard, max(self.lane_turn_value, 5.0 * CV.MPH_TO_MS))
    return v_ego <= cap

  def _window_with_hysteresis(self, distance: float, d_min: float, d_max: float) -> bool:
    """Enter at d_max; once inside, stay until distance > d_max + WINDOW_HYSTERESIS_M."""
    if self._in_desire_window:
      in_window = d_min <= distance <= (d_max + WINDOW_HYSTERESIS_M)
    else:
      in_window = d_min <= distance <= d_max
    self._in_desire_window = in_window
    return in_window

  def _reset_output(self) -> None:
    self._approach_start_m = None
    self.v_target = V_CRUISE_UNSET
    self.a_target = 0.0
    self._prev_a_cmd = 0.0
    self.is_active = False
    self._releasing = False
    self._release_elapsed_s = 0.0
    self._release_v0 = V_CRUISE_UNSET
    self.output_v_target = V_CRUISE_UNSET
    self.output_a_target = 0.0
    self._clear_hud()
    # Drop routeSource when navInstruction is invalid/stale/cleared so HUD
    # never keeps a prior trip's rivian_google_maps / mapbox_fallback stamp.
    self.route_source = ""

  def _begin_or_continue_release(self, v_ego: float, v_cruise: float) -> bool:
    """Multi-frame ease-out ramp toward cruise. Returns True while still releasing."""
    if not (self.is_active or self._releasing):
      return False
    # Drop approach latch immediately — never hold start_m across a release.
    self._approach_start_m = None
    if v_ego + 0.8 >= v_cruise:
      self._reset_output()
      return False

    if not self._releasing:
      self._releasing = True
      self._release_elapsed_s = 0.0
      base = self.v_target if self.v_target < V_CRUISE_UNSET - 1.0 else v_ego
      self._release_v0 = float(min(base, v_cruise))

    self.is_active = False
    self._release_elapsed_s += DT_MDL
    # Ease-out cubic: quick initial recovery, then settle into cruise (no step)
    linear = min(1.0, self._release_elapsed_s / RELEASE_RAMP_S)
    progress = 1.0 - (1.0 - linear) ** 3
    self.a_target = RELEASE_ACCEL * (1.0 - 0.5 * progress)  # taper accel as we approach
    self.v_target = self._release_v0 + (v_cruise - self._release_v0) * progress
    self.v_target = min(v_cruise, max(self.v_target, v_ego))
    self._prev_a_cmd = self.a_target
    self.output_v_target = self.v_target
    self.output_a_target = self.a_target
    # Clear stale turn HUD while the longitudinal release ramp continues.
    # Callers may still set block_reason (e.g. STALE_NAV) immediately after.
    self._clear_hud()

    if linear >= 1.0 - 1e-6:
      self._reset_output()
      return False
    return True

  def _resolve_geometry(self, sm, maneuver, distance: float):
    return resolve_geometry_from_sm(
      sm, distance, maneuver.kind, maneuver.maneuver_modifier, cache=self._route_cache,
    )

  def _chain_followup_speed(self, sm, maneuver: NavManeuver, distance: float,
                            v_current: float) -> float | None:
    """More-restrictive target from a back-to-back turn/roundabout after an exit.

    Uses allManeuvers gap (50–120 m) when present, and clamps via navRoute
    peak_curvature_lookahead beyond the current apex when ego has been
    projected onto the cached polyline (along_m + maneuverDistance). Fail-safe
    skips the curvature clamp when last_along_m is unknown so a mid-trip exit
    cannot sample early-route driveway curvature.
    """
    if maneuver is None or not maneuver.valid or maneuver.kind != NavManeuverKind.EXIT:
      return None

    v_next: float | None = None
    try:
      all_m = sm["navInstruction"].allManeuvers if sm is not None else None
    except Exception:
      all_m = None
    nxt = next_chained_maneuver(all_m, maneuver)
    if nxt is not None:
      next_geom = resolve_geometry_from_sm(
        sm, float(nxt.distance), nxt.kind, nxt.maneuver_modifier, cache=self._route_cache,
      )
      if not next_geom.valid:
        next_geom = fallback_geometry(nxt.kind, nxt.maneuver_modifier)
      v_next = target_speed_from_geometry(nxt.kind, next_geom, nxt.maneuver_modifier)

    # Peak curvature beyond the current apex — must use cumulative arc length
    # (ego along + remaining maneuverDistance), not bare maneuverDistance.
    cached = self._route_cache.cached
    along_m = self._route_cache.last_along_m
    if cached is not None and along_m is not None:
      try:
        kappa_ahead = peak_curvature_lookahead(
          cached, float(along_m) + float(distance), CHAIN_CURVATURE_LOOKAHEAD_M,
        )
        if kappa_ahead > 1e-4:
          v_curve = max(TURN_SPEED_MIN, math.sqrt(A_LAT_COMFORT / kappa_ahead))
          v_next = v_curve if v_next is None else min(v_next, v_curve)
      except Exception:
        pass

    if v_next is None:
      return None
    return float(min(v_current, v_next))

  def _side_blocked(self, CS, side: NavManeuverSide, *,
                    left_edge: bool = False, right_edge: bool = False) -> tuple[bool, bool]:
    """Return (blindspot, road_edge) for the maneuver side. Never bypass Level-2 checks."""
    if side == NavManeuverSide.LEFT:
      return bool(getattr(CS, "leftBlindspot", False)), bool(left_edge)
    if side == NavManeuverSide.RIGHT:
      return bool(getattr(CS, "rightBlindspot", False)), bool(right_edge)
    return False, False

  def _update_hud(self, maneuver, distance: float, v_maneuver: float, CS,
                  lanes=None, *, geometry=None, left_edge: bool = False,
                  right_edge: bool = False, suppress_prompt: bool = False) -> None:
    self.maneuver_direction = maneuver_direction_int(maneuver.side)
    self.maneuver_distance = float(distance)
    self.target_speed = float(v_maneuver)
    self.maneuver_kind = int(maneuver.kind)

    lane_ok = False
    d_max_exit = EXIT_LC_MAX_M
    if maneuver.kind == NavManeuverKind.TURN:
      in_window = self._window_with_hysteresis(distance, TURN_DESIRE_MIN_M, TURN_DESIRE_MAX_M)
      # Arterial turn-pocket prep: multi-lane (>=2) + matching side (fail-safe when empty)
      lane_ok = lane_guidance_supports(maneuver.side, lanes, require_multi_lane=True)
    elif maneuver.kind == NavManeuverKind.ROUNDABOUT:
      in_window = self._window_with_hysteresis(distance, ROUNDABOUT_DESIRE_MIN_M, ROUNDABOUT_DESIRE_MAX_M)
    elif maneuver.kind == NavManeuverKind.EXIT:
      lane_ok = lane_guidance_supports(maneuver.side, lanes)
      d_max_exit = exit_lc_max_distance(CS.vEgo, lane_guidance_ok=lane_ok)
      in_window = self._window_with_hysteresis(distance, EXIT_LC_MIN_M, d_max_exit)
    else:
      in_window = False
      self._in_desire_window = False

    # Highway-exit prep (lanes optional bonus via d_max) OR arterial multi-lane
    # turn-pocket prep 250–400 m ahead when lanes confirm the turn side.
    # Uses a plain range (not _window_with_hysteresis) so it cannot clobber the
    # closer turn desire-window latch shared via _in_desire_window.
    arterial_prep = bool(
      maneuver.kind == NavManeuverKind.TURN
      and lane_ok
      and ARTERIAL_LANE_PREP_MIN_M <= distance <= ARTERIAL_LANE_PREP_MAX_M
    )
    self.lane_prep_active = bool(
      (maneuver.kind == NavManeuverKind.EXIT and in_window) or arterial_prep
    )

    blinker_match = (
      (maneuver.side == NavManeuverSide.LEFT and CS.leftBlinker and not CS.rightBlinker) or
      (maneuver.side == NavManeuverSide.RIGHT and CS.rightBlinker and not CS.leftBlinker)
    )
    auto_mode = self.trigger_mode == NavGuidedTriggerMode.AUTO

    # Match DesireHelper / NavGuidedDesire gates (LaneTurnValue soft cap)
    if maneuver.kind == NavManeuverKind.TURN:
      fire_speed_ok = self._turn_speed_ok(CS.vEgo)
    elif maneuver.kind == NavManeuverKind.ROUNDABOUT:
      fire_speed_ok = self._turn_speed_ok(CS.vEgo, roundabout=True)
    elif maneuver.kind == NavManeuverKind.EXIT:
      fire_speed_ok = CS.vEgo >= EXIT_LC_MIN_SPEED
    else:
      fire_speed_ok = False

    blindspot, edge = self._side_blocked(CS, maneuver.side, left_edge=left_edge, right_edge=right_edge)

    # Priority: driver override → BSM → road edge → speed. stale_nav set by update().
    if CS.brakePressed:
      self.block_reason = BLOCK_REASON_DRIVER_OVERRIDE
    elif blindspot:
      self.block_reason = BLOCK_REASON_BLINDSPOT
    elif edge:
      self.block_reason = BLOCK_REASON_ROAD_EDGE
    elif in_window and not fire_speed_ok:
      self.block_reason = BLOCK_REASON_SPEED_HIGH
    else:
      self.block_reason = BLOCK_REASON_NONE

    # Roundabout is slowdown-only (Level-2): never prompt "Signal to take turn"
    # or arm about_to_fire — injecting turnLeft/turnRight cuts the center island.
    if maneuver.kind == NavManeuverKind.ROUNDABOUT:
      self.awaiting_confirm = False
      self.about_to_fire = False
      self._pre_action.reset()
      self.chime_request = False
      self.pre_action_s = 0.0
      return

    # Shared ≤30° slight-* gentle-curve filter: never prompt a turn on a shallow highway curve
    gentle_skip = suppress_prompt or is_slight_gentle_curve(geometry, maneuver.maneuver_modifier)

    self.awaiting_confirm = bool(
      self.is_enabled and in_window and fire_speed_ok and not auto_mode and not blinker_match
      and not gentle_skip and not blindspot and not edge and not CS.brakePressed
    )

    # Auto pre-action: countdown while in window, speed OK, no blinker yet, no brake override
    should_count = bool(
      self.is_enabled and in_window and fire_speed_ok and auto_mode
      and not blinker_match and not CS.brakePressed and not gentle_skip
      and not blindspot and not edge
    )
    self._pre_action.update(should_count, DT_MDL)
    self.chime_request = bool(self._pre_action.chime_edge)
    self.pre_action_s = float(self._pre_action.remaining_s) if self._pre_action.active else 0.0
    # aboutToFire covers the whole countdown (and stays True once ready until blinker/window ends)
    self.about_to_fire = bool(should_count and (self._pre_action.active or self._pre_action.ready))

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool,
             v_ego: float, a_ego: float, v_cruise: float, now: float | None = None,
             *, left_edge: bool = False, right_edge: bool = False) -> None:
    self.frame += 1
    self._update_params()
    now = now if now is not None else time.monotonic()

    self.is_enabled = bool(self.enabled and long_enabled)

    # Gas override: never leave a v_target < v_cruise under the driver's foot
    if long_override:
      self._reset_output()
      self._reset_tracking()
      self.block_reason = BLOCK_REASON_DRIVER_OVERRIDE
      return

    if not self.is_enabled:
      # Hot-path no-op when feature is off (aside from soft-release unwind)
      if self._begin_or_continue_release(v_ego, v_cruise):
        return
      self._reset_output()
      return

    if not nav_instruction_fresh(sm, max_age=NAV_STALE_S, now=now):
      if self._begin_or_continue_release(v_ego, v_cruise):
        self.block_reason = BLOCK_REASON_STALE_NAV
        return
      self._reset_output()
      self._reset_tracking()
      self.block_reason = BLOCK_REASON_STALE_NAV
      return

    ni = sm["navInstruction"]
    raw_distance = ni.maneuverDistance
    maneuver = parse_nav_maneuver(
      ni.maneuverType, ni.maneuverModifier, raw_distance,
      primary_text=getattr(ni, "maneuverPrimaryText", ""),
    )
    if not maneuver.valid:
      # Always clear stale maneuver/distance tracker — even mid-release — so a
      # same-key follow-up (e.g. next "Turn left" at 34.9 m) re-anchors cleanly
      # instead of rate-limiting from a leftover ~0 m estimate (desire parity).
      # Preserve the jerk-limited release ramp itself (vTarget/aTarget/HUD).
      releasing = self._begin_or_continue_release(v_ego, v_cruise)
      self._reset_tracking()
      if releasing:
        return
      self._reset_output()
      return

    if self._maneuver_key != maneuver.key:
      self._maneuver_key = maneuver.key
      self._frozen.reset()
      self._distance.reset()
      self._last_raw_tick_time = None
      self._in_desire_window = False
      self._pre_action.reset()
      self._reset_maneuver_stability()
      self._approach_start_m = None

    recv = float(sm.recv_time.get("navInstruction", 0.0) or 0.0)
    if recv <= 0.0:
      recv = self._distance.synthesize_recv_time(float(raw_distance))

    distance, is_raw_tick = self._distance.update(float(raw_distance), v_ego, DT_MDL, recv)
    if distance < 0.0:
      if self._begin_or_continue_release(v_ego, v_cruise):
        return
      self._reset_output()
      return

    # Same-key upward reroute jump (empty/unchanged street name): snap already
    # happened in DeadReckonedDistance — clear latches so we don't keep a stale
    # slowdown / desire window from the previous countdown.
    if self._distance.did_reroute_jump:
      self._frozen.reset()
      self._in_desire_window = False
      self._pre_action.reset()
      self._approach_start_m = None

    # Frozen-distance guard samples *raw* navd ticks only (not coasted estimates)
    if is_raw_tick:
      raw_dt = DT_MDL if self._last_raw_tick_time is None else max(now - self._last_raw_tick_time, DT_MDL)
      self._last_raw_tick_time = now
      if self._frozen.update(float(raw_distance), v_ego, raw_dt):
        if self._begin_or_continue_release(v_ego, v_cruise):
          self.block_reason = BLOCK_REASON_STALE_NAV
          return
        self._reset_output()
        self.block_reason = BLOCK_REASON_STALE_NAV
        return

    geom = self._resolve_geometry(sm, maneuver, distance)
    self.geometry_turn_angle_deg = geom.abs_turn_angle_deg
    self.geometry_from_route = geom.from_route

    wheelbase, steer_ratio = _vehicle_geometry_params(sm)
    v_maneuver = target_speed_from_geometry(
      maneuver.kind, geom, maneuver.maneuver_modifier,
      wheelbase=wheelbase, steer_ratio=steer_ratio,
    )

    # Live modelV2 path rack-headroom (x∈[4,30] m): only trims further on a
    # real curvature reversal during an active maneuver; invalid/empty → no-op.
    dk_model = _model_v2_curvature_rate(sm)
    if dk_model > 0.0:
      v_maneuver = apply_rack_headroom(
        v_maneuver, dk_model, v_floor=_kind_speed_floor(maneuver.kind),
        wheelbase=wheelbase, steer_ratio=steer_ratio,
      )

    # Off-ramp → immediate turn/roundabout: hold the tighter of the two so we
    # never accelerate back toward cruise between apexes.
    chained = self._chain_followup_speed(sm, maneuver, distance, v_maneuver)
    if chained is not None:
      v_maneuver = chained

    self._refresh_route_source()
    CS = sm["carState"]
    lanes = getattr(ni, "lanes", None)
    blindspot, _edge = self._side_blocked(CS, maneuver.side, left_edge=left_edge, right_edge=right_edge)

    if maneuver.kind == NavManeuverKind.TURN:
      # Shared ≤30° slight-* gentle-curve gate (PR #9 + desire parity).
      # At highway speed skip the comfort brake; desire also suppresses at ≤20 mph.
      if is_slight_gentle_curve(geom, maneuver.maneuver_modifier) and v_ego >= EXIT_LC_MIN_SPEED:
        if self._begin_or_continue_release(v_ego, v_cruise):
          return
        self.output_v_target = V_CRUISE_UNSET
        self.output_a_target = 0.0
        self.is_active = False
        self._update_hud(maneuver, distance, v_maneuver, CS, lanes=lanes,
                         geometry=geom, left_edge=left_edge, right_edge=right_edge,
                         suppress_prompt=True)
        return
      floor_m = 100.0 if geom.is_gentle else TURN_SLOWDOWN_START_M
      ceiling_m = 420.0 if geom.is_sharp else 360.0
      start_m = slowdown_start_distance(v_ego, v_maneuver, floor_m=floor_m, ceiling_m=ceiling_m)
    elif maneuver.kind == NavManeuverKind.ROUNDABOUT:
      floor_m = ROUNDABOUT_SLOWDOWN_START_M
      ceiling_m = 360.0
      start_m = slowdown_start_distance(v_ego, v_maneuver, floor_m=floor_m, ceiling_m=ceiling_m)
    elif maneuver.kind == NavManeuverKind.EXIT:
      # Cap in-lane slowdown gently until close enough for the ramp / post-LC —
      # but never lift above a chained follow-up turn/roundabout target.
      #
      # Travel-lane exit guard: when BSM blocks the exit LC, keep EXIT_GENTLE_FLOOR
      # even inside EXIT_HEAVY_DECEL_M so we don't dump into heavy decel while still
      # stuck in the highway travel lane. Driver brake/override always wins above;
      # BSM / road-edge checks are never bypassed.
      hold_gentle = (distance > EXIT_HEAVY_DECEL_M) or blindspot
      if hold_gentle and chained is None:
        v_maneuver = max(v_maneuver, EXIT_GENTLE_FLOOR)
      floor_m = 160.0 if geom.is_gentle else 200.0
      ceiling_m = max(EXIT_SLOWDOWN_START_M, 480.0)
      # With a chained follow-up, start slowing earlier so the envelope is monotonic
      if chained is not None:
        floor_m = max(floor_m, TURN_SLOWDOWN_START_M)
        ceiling_m = max(ceiling_m, 520.0)
      start_m = slowdown_start_distance(v_ego, v_maneuver, floor_m=floor_m, ceiling_m=ceiling_m)
    else:
      if self._begin_or_continue_release(v_ego, v_cruise):
        return
      self._reset_output()
      return

    # Keep an already-started turn approach latched. The sampled turn angle can
    # cross the 45/70 deg classification boundaries, and slowing down itself
    # shrinks the speed-dependent start window. Safety exits above are unchanged.
    if maneuver.kind in (NavManeuverKind.TURN, NavManeuverKind.ROUNDABOUT) and self.is_active \
        and self._approach_start_m is not None:
      start_m = max(start_m, self._approach_start_m)

    self._update_hud(maneuver, distance, v_maneuver, CS, lanes=lanes,
                     geometry=geom, left_edge=left_edge, right_edge=right_edge)

    v_t, a_t = compute_nav_slowdown_target(
      v_ego, a_ego, distance, v_maneuver, start_m, a_prev_cmd=self._prev_a_cmd,
    )
    # Defense-in-depth: require stable maneuver dwell before aggressive braking.
    # Fail-safe when nav is stale/missing is handled above (release / reset).
    stable = self._maneuver_stable_for_aggressive_decel(
      getattr(ni, "maneuverType", "") or "",
      getattr(ni, "maneuverModifier", "") or "",
      distance,
    )
    if not stable and a_t < AGGRESSIVE_DECEL_M_S2:
      a_t = AGGRESSIVE_DECEL_M_S2
    if v_t >= V_CRUISE_UNSET - 1.0 or not math.isfinite(v_t) or v_t >= v_cruise:
      # Chained follow-up still ahead: do not soft-release / accel toward cruise
      if chained is not None and self.is_active:
        self.output_v_target = min(self.v_target if self.v_target < V_CRUISE_UNSET - 1.0 else v_maneuver,
                                   v_maneuver)
        self.output_a_target = min(self.a_target, 0.0)
        self.is_active = True
        self._releasing = False
        return
      if self.is_active or self._releasing:
        if self._begin_or_continue_release(v_ego, v_cruise):
          return
      # Reached turn speed / soft exit — drop approach latch with the release.
      self._approach_start_m = None
      self.output_v_target = V_CRUISE_UNSET
      self.output_a_target = 0.0
      self.is_active = False
      self._releasing = False
      self._prev_a_cmd = 0.0
      self.v_target = V_CRUISE_UNSET
      self.a_target = 0.0
      return

    self._releasing = False
    self._release_elapsed_s = 0.0
    # Monotonic envelope: never raise v_target mid-chain once we're already slowing
    if chained is not None and self.is_active and self.v_target < V_CRUISE_UNSET - 1.0:
      v_t = min(v_t, self.v_target)
    self.v_target = v_t
    self.a_target = a_t
    self._prev_a_cmd = a_t
    self.is_active = True
    self.output_v_target = v_t
    self.output_a_target = a_t
    if maneuver.kind in (NavManeuverKind.TURN, NavManeuverKind.ROUNDABOUT):
      self._approach_start_m = float(start_m)
    else:
      self._approach_start_m = None
