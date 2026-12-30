"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Nav-triggered intersection turns and highway-exit lane changes.

Runs inside DesireHelper so Jetlink big-model and on-device small-model paths
share the same rising-edge / re-pulse / cooldown / BSM / road-edge guardrails.
"""
from __future__ import annotations

import math
import time

from openpilot.cereal import log, custom
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.distance import DeadReckonedDistance
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.geometry import (
  RouteGeometry,
  RoutePolylineCache,
  desire_distance_window,
  fallback_geometry,
  is_slight_gentle_curve,
  resolve_geometry_from_sm,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.helpers import (
  FrozenDistanceTracker,
  NavGuidedTriggerMode,
  NavManeuverKind,
  NavManeuverSide,
  nav_instruction_fresh,
  parse_nav_maneuver,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.pre_action import PreActionCountdown

TurnDirection = custom.ModelDataV2SP.TurnDirection
LaneChangeDirection = log.LaneChangeDirection

# Intersection turn: request turn desire inside this distance (m)
TURN_DESIRE_MAX_M = 90.0
TURN_DESIRE_MIN_M = 2.0
TURN_DESIRE_MAX_SPEED = 25.0 * CV.MPH_TO_MS  # hard ceiling; LaneTurnValue is the soft cap

# Roundabout: fire late so we don't cut across the center island
ROUNDABOUT_DESIRE_MAX_M = 55.0
ROUNDABOUT_DESIRE_MIN_M = 4.0
ROUNDABOUT_DESIRE_MAX_SPEED = 20.0 * CV.MPH_TO_MS

# Highway exit lane change window (m) — opens earlier than heavy exit decel
EXIT_LC_MAX_M = 400.0
EXIT_LC_MIN_M = 40.0
EXIT_LC_MIN_SPEED = 20.0 * CV.MPH_TO_MS
# Speed-scaled outer window: at 75 mph open earlier so multi-lane prep has room.
EXIT_LC_TIME_S = 14.0          # seconds of lookahead at cruise
EXIT_LC_MAX_CEILING_M = 550.0  # hard cap (Mapbox / vision horizon)
EXIT_LC_LANE_BONUS_M = 80.0    # extra when banner lane guidance confirms the side

# Multi-lane arterial intersection turn-pocket prep (HUD lanePrepActive only).
# Fail-safe: requires navInstruction.lanes matching the turn side; empty → no prep.
ARTERIAL_LANE_PREP_MIN_M = 250.0
ARTERIAL_LANE_PREP_MAX_M = 400.0

NAV_STALE_S = 3.0


def exit_lc_max_distance(v_ego: float, *, lane_guidance_ok: bool = False) -> float:
  """Speed-scaled highway-exit LC window outer edge (meters)."""
  speed_m = max(float(v_ego), EXIT_LC_MIN_SPEED) * EXIT_LC_TIME_S
  d_max = float(min(EXIT_LC_MAX_CEILING_M, max(EXIT_LC_MAX_M, speed_m)))
  if lane_guidance_ok:
    d_max = min(EXIT_LC_MAX_CEILING_M, d_max + EXIT_LC_LANE_BONUS_M)
  return d_max


def lane_guidance_supports(side: NavManeuverSide, lanes, *, require_multi_lane: bool = False) -> bool:
  """True when navInstruction.lanes has an active lane whose activeDirection matches side.

  Fail-safe: missing / empty / malformed lanes → False (no early window bonus).
  When require_multi_lane=True (arterial turn-pocket prep), also require len(lanes) >= 2
  so a single-lane road never triggers multi-lane prep.
  """
  if side == NavManeuverSide.NONE or lanes is None:
    return False
  want = "left" if side == NavManeuverSide.LEFT else "right" if side == NavManeuverSide.RIGHT else ""
  if not want:
    return False
  try:
    items = list(lanes)
  except TypeError:
    return False
  if require_multi_lane and len(items) < 2:
    return False
  for lane in items:
    try:
      if isinstance(lane, dict):
        active = bool(lane.get("active", False))
        direction = (lane.get("activeDirection") or lane.get("active_direction") or "")
      else:
        active = bool(getattr(lane, "active", False))
        direction = getattr(lane, "activeDirection", None) or getattr(lane, "active_direction", None) or ""
      direction = str(direction).strip().lower()
      if active and want in direction:
        return True
    except Exception:
      continue
  return False

# Exit-bearing completion: once heading change reaches this fraction of the
# geometry turn angle, the turn is "far enough" — stop re-pulsing (started).
# Past this fraction, release the turn desire even if the blinker is still on
# so the R1S (3.45 m wheelbase) doesn't cut the inside / hold into the next
# driveway. Complete slightly earlier than a short-wheelbase car so the long
# chassis finishes tracking the exit bearing without over-rotating.
EXIT_BEARING_STARTED_FRAC = 0.55
EXIT_BEARING_COMPLETE_FRAC = 0.88
# Never fire exit-bearing turn_complete while still mid-apex: route geometry can
# under-report the real turn angle (e.g. 55° polyline vs ~75° actual), so the
# 0.88 frac alone can release early with the wheel still cranked. Require the
# car to be unwinding before releasing. Hard timeout / max-angle caps elsewhere
# still prevent a stuck turn desire.
TURN_COMPLETE_MAX_YAW_RATE = 0.15   # rad/s ≈ 8.6°/s — mid-apex was ~0.39
TURN_COMPLETE_MAX_STEER_DEG = 90.0  # never drop while |steer| ≥ 90° (e.g. −208°)

# Hold a brief steering-nudge confirmation long enough for DesireHelper's
# preLaneChange to see torque_applied before nav_lc_active drops.
CONFIRM_HOLD_S = 0.6

# GPS re-anchor bounce at the outer desire window edge: once inside, stay
# in-window until distance exceeds d_max + this hysteresis (meters).
WINDOW_HYSTERESIS_M = 4.0


class NavGuidedDesire:
  """Suggests turn / lane-change intents from a fresh navInstruction (+ optional geometry)."""

  def __init__(self):
    self.params = Params()
    self.frame = 0
    self.enabled = self.params.get_bool("NavGuidedDriving")
    self.trigger_mode = NavGuidedTriggerMode(
      self.params.get("NavGuidedTriggerMode", return_default=True) or NavGuidedTriggerMode.BLINKER_CONFIRM
    )
    # Align with stock LaneTurnDesire speed cap (LaneTurnValue, mph → m/s)
    self.lane_turn_value = float(self.params.get("LaneTurnValue", return_default=True) or 20.0) * CV.MPH_TO_MS

    self.turn_direction = TurnDirection.none
    self.lane_change_direction = LaneChangeDirection.none
    # Auto mode only: ask DesireHelper to auto-start the LC (blinker-confirm uses ALC)
    self.auto_lane_change = False
    self.auto_turn = False

    # Geometry hints for DesireHelper turn latch / completion
    self.exit_bearing_delta_rad = 0.0
    self.turn_complete = False
    # Side of the turn that just completed (DesireHelper releases matching lane-turn)
    self.completed_turn_direction = TurnDirection.none
    self.geometry_from_route = False

    self._suppressed = False  # latched cancel (opposite blinker / opposing steer)
    self._prev_left_blinker = False
    self._prev_right_blinker = False

    # Per-maneuver latch: at most one nav exit LC per maneuver identity
    self._maneuver_key = None
    self._exit_lc_done = False
    # Latch blinker/nudge confirmation so a brief steer press doesn't drop nav_lc
    self._confirm_latched = False
    self._confirm_hold_s = 0.0
    # Outer-window hysteresis: once inside, tolerate small GPS re-anchors
    self._in_desire_window = False

    self._frozen = FrozenDistanceTracker()
    self._distance = DeadReckonedDistance()
    self._route_cache = RoutePolylineCache()
    # Wall-time dt between raw navd ticks for the frozen-distance guard
    self._last_raw_tick_time: float | None = None

    # Auto-mode pre-action countdown (blinker-confirm stays instant)
    self._pre_action = PreActionCountdown()
    self.pre_action_s = 0.0
    self.pre_action_active = False
    self.chime_request = False

  @property
  def estimated_distance(self) -> float | None:
    """Latest dead-reckoned maneuverDistance, or None before the first tick."""
    return self._distance.estimated

  def geometry_from_sm(self, sm, distance: float, kind: NavManeuverKind,
                       maneuver_modifier: str | None) -> RouteGeometry:
    """Resolve route geometry via the shared polyline cache (modeld hot path)."""
    return resolve_geometry_from_sm(
      sm, distance, kind, maneuver_modifier, cache=self._route_cache,
    )

  def _update_params(self) -> None:
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.enabled = self.params.get_bool("NavGuidedDriving")
      if not self.enabled:
        return  # skip remaining param reads when feature is off
      raw = self.params.get("NavGuidedTriggerMode", return_default=True)
      try:
        self.trigger_mode = NavGuidedTriggerMode(int(raw if raw is not None else 0))
      except (TypeError, ValueError):
        self.trigger_mode = NavGuidedTriggerMode.BLINKER_CONFIRM
      try:
        self.lane_turn_value = float(self.params.get("LaneTurnValue", return_default=True) or 20.0) * CV.MPH_TO_MS
      except (TypeError, ValueError):
        self.lane_turn_value = 20.0 * CV.MPH_TO_MS

  def _clear(self) -> None:
    self.turn_direction = TurnDirection.none
    self.lane_change_direction = LaneChangeDirection.none
    self.auto_lane_change = False
    self.auto_turn = False
    self.turn_complete = False
    self.completed_turn_direction = TurnDirection.none
    self.geometry_from_route = False
    self.chime_request = False

  def _reset_pre_action(self) -> None:
    self._pre_action.reset()
    self.pre_action_s = 0.0
    self.pre_action_active = False
    self.chime_request = False

  def _reset_maneuver_state(self) -> None:
    self._suppressed = False
    self._exit_lc_done = False
    self._confirm_latched = False
    self._confirm_hold_s = 0.0
    self._in_desire_window = False
    self._frozen.reset()
    self._distance.reset()
    self._last_raw_tick_time = None
    self._reset_pre_action()

  def _window_with_hysteresis(self, distance: float, d_min: float, d_max: float) -> bool:
    """Enter at d_max; once inside, stay until distance > d_max + WINDOW_HYSTERESIS_M."""
    if self._in_desire_window:
      in_window = d_min <= distance <= (d_max + WINDOW_HYSTERESIS_M)
    else:
      in_window = d_min <= distance <= d_max
    self._in_desire_window = in_window
    return in_window

  @property
  def exit_lc_done(self) -> bool:
    return self._exit_lc_done

  def mark_exit_lc_done(self) -> None:
    """DesireHelper calls this once a nav exit LC has started/finished."""
    self._exit_lc_done = True
    self._confirm_latched = False
    self._confirm_hold_s = 0.0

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

  def _turn_speed_ok(self, v_ego: float, *, roundabout: bool = False) -> bool:
    # Soft cap from LaneTurnValue; hard ceiling from TURN / ROUNDABOUT max
    hard = ROUNDABOUT_DESIRE_MAX_SPEED if roundabout else TURN_DESIRE_MAX_SPEED
    cap = min(hard, max(self.lane_turn_value, 5.0 * CV.MPH_TO_MS))
    return v_ego <= cap

  def _fire_turn_desire(self, side: NavManeuverSide, auto_mode: bool, confirmed: bool,
                        _auto_may_fire) -> None:
    if _auto_may_fire():
      self.turn_direction = (
        TurnDirection.turnLeft if side == NavManeuverSide.LEFT else TurnDirection.turnRight
      )
      self.auto_turn = auto_mode and not confirmed

  def update(self, CS, lateral_active: bool, nav_instruction, *,
             blindspot_left: bool = False, blindspot_right: bool = False,
             left_edge: bool = False, right_edge: bool = False,
             nav_fresh: bool | None = None, now: float | None = None,
             geometry: RouteGeometry | None = None,
             turn_heading_rad: float = 0.0,
             nav_recv_time: float | None = None,
             yaw_rate: float | None = None,
             steering_angle_deg: float | None = None) -> None:
    """Update suggested turn / lane-change from nav.

    `geometry` (optional) widens/narrows the desire window and drives exit-bearing
    completion. `turn_heading_rad` is DesireHelper's accumulated heading toward
    the signalled side — used with geometry to finish the turn cleanly.
    `yaw_rate` / `steering_angle_deg` (optional) gate exit-bearing release so a
    under-reported polyline angle can't drop turn desire mid-apex.
    `nav_recv_time` (SubMaster recv_time) drives 20 Hz dead-reckoning between
    1 Hz navd ticks; frozen-distance only samples raw ticks.
    """
    self.frame += 1
    self._update_params()
    self._clear()

    if not self.enabled or not lateral_active:
      # Hot-path no-op when feature is off — no parse / geometry / dead-reckon
      if self._maneuver_key is not None or self._distance.estimated is not None:
        self._reset_maneuver_state()
      self.exit_bearing_delta_rad = 0.0
      self._maneuver_key = None
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    fresh = nav_fresh if nav_fresh is not None else True
    if nav_instruction is None or not fresh:
      self._reset_maneuver_state()
      self.exit_bearing_delta_rad = 0.0
      self._maneuver_key = None
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    raw_distance = nav_instruction.maneuverDistance
    maneuver = parse_nav_maneuver(
      nav_instruction.maneuverType,
      nav_instruction.maneuverModifier,
      raw_distance,
      primary_text=getattr(nav_instruction, "maneuverPrimaryText", ""),
    )
    if not maneuver.valid:
      self._reset_maneuver_state()
      self.exit_bearing_delta_rad = 0.0
      self._maneuver_key = None
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    # Maneuver change → clear suppress / exit-LC latch / confirm hold.
    # Critical for exit → immediate turn/roundabout chains: a stale exit-LC
    # latch must never block the following turn desire. primary_text is part of
    # the key so Fields Blvd → North State St (same turn-right) resets too.
    if self._maneuver_key != maneuver.key:
      self._maneuver_key = maneuver.key
      self._reset_maneuver_state()

    # 20 Hz dead-reckon between 1 Hz navd ticks; freeze-check raw ticks only
    if nav_recv_time is not None:
      recv = float(nav_recv_time)
    else:
      recv = self._distance.synthesize_recv_time(float(raw_distance))

    distance, is_raw_tick = self._distance.update(float(raw_distance), CS.vEgo, DT_MDL, recv)
    if distance < 0.0:
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    # Same-key upward reroute jump: distance already snapped; clear latches so
    # a stale near-apex window / suppress / exit-LC done flag can't linger.
    if self._distance.did_reroute_jump:
      self._suppressed = False
      self._exit_lc_done = False
      self._confirm_latched = False
      self._confirm_hold_s = 0.0
      self._in_desire_window = False
      self._frozen.reset()
      self._reset_pre_action()

    if is_raw_tick:
      now_t = now if now is not None else time.monotonic()
      raw_dt = DT_MDL if self._last_raw_tick_time is None else max(now_t - self._last_raw_tick_time, DT_MDL)
      self._last_raw_tick_time = now_t
      if self._frozen.update(float(raw_distance), CS.vEgo, raw_dt):
        self._prev_left_blinker = CS.leftBlinker
        self._prev_right_blinker = CS.rightBlinker
        return

    # Fresh matching blinker rising edge re-arms after a hard cancel
    if self._matching_blinker_rising(CS, maneuver.side):
      self._suppressed = False

    if self._hard_cancel(CS, maneuver.side):
      self._suppressed = True
      self._confirm_latched = False
      self._confirm_hold_s = 0.0
      self._reset_pre_action()

    # Brake cancels this frame's desire (incl. active Auto) but does NOT latch —
    # a subsequent matching blinker rising edge / still-on blinker can re-arm.
    # Instant driver override also clears the Auto pre-action countdown.
    brake_blocks = bool(CS.brakePressed)
    if brake_blocks:
      self._reset_pre_action()
    blocked = self._suppressed or brake_blocks

    # Prefer live navRoute geometry (from modeld cache) so exit-bearing completion
    # tracks the real polyline on comma four / Jetlink — fallback only when absent.
    geom = geometry if (geometry is not None and geometry.valid) else fallback_geometry(maneuver.kind, maneuver.maneuver_modifier)
    self.exit_bearing_delta_rad = geom.exit_bearing_delta_rad
    self.geometry_from_route = bool(geom.from_route)

    # Exit-bearing completion: heading has swept through the geometry turn,
    # but only release once the car is actually unwinding (not mid-apex).
    if maneuver.kind in (NavManeuverKind.TURN, NavManeuverKind.ROUNDABOUT) and geom.exit_bearing_delta_rad > 0.1:
      frac = turn_heading_rad / geom.exit_bearing_delta_rad
      heading_done = frac >= EXIT_BEARING_COMPLETE_FRAC
      still_turning = False
      if yaw_rate is not None and math.isfinite(float(yaw_rate)):
        still_turning = still_turning or abs(float(yaw_rate)) >= TURN_COMPLETE_MAX_YAW_RATE
      if steering_angle_deg is not None and math.isfinite(float(steering_angle_deg)):
        still_turning = still_turning or abs(float(steering_angle_deg)) >= TURN_COMPLETE_MAX_STEER_DEG
      self.turn_complete = bool(heading_done and not still_turning)
      if self.turn_complete:
        self.completed_turn_direction = (
          TurnDirection.turnLeft if maneuver.side == NavManeuverSide.LEFT else TurnDirection.turnRight
        )
      else:
        self.completed_turn_direction = TurnDirection.none
    else:
      self.turn_complete = False
      self.completed_turn_direction = TurnDirection.none

    if blocked or self.turn_complete:
      if self.turn_complete:
        self._reset_pre_action()
      self._prev_left_blinker = CS.leftBlinker
      self._prev_right_blinker = CS.rightBlinker
      return

    auto_mode = self.trigger_mode == NavGuidedTriggerMode.AUTO
    blinker_ok = self._blinker_matches(CS, maneuver.side)
    nudge_ok = self._steering_nudge_matches(CS, maneuver.side, lateral_active)

    # Latch confirmation so a brief nudge isn't lost before preLaneChange runs
    if blinker_ok or nudge_ok:
      self._confirm_latched = True
      self._confirm_hold_s = CONFIRM_HOLD_S
    elif self._confirm_latched:
      self._confirm_hold_s = max(0.0, self._confirm_hold_s - DT_MDL)
      if self._confirm_hold_s <= 0.0 and not blinker_ok:
        self._confirm_latched = False

    confirmed = blinker_ok or nudge_ok or self._confirm_latched

    def _auto_may_fire() -> bool:
      """Blinker-confirm / nudge: fire now. Auto alone: wait out the pre-action countdown."""
      if confirmed:
        self._reset_pre_action()
        return True
      if not auto_mode:
        return False
      fired = self._pre_action.update(True, DT_MDL)
      self.pre_action_s = float(self._pre_action.remaining_s)
      self.pre_action_active = bool(self._pre_action.active)
      self.chime_request = bool(self._pre_action.chime_edge)
      return fired

    # --- Intersection turns ---
    if maneuver.kind == NavManeuverKind.TURN:
      # Shared ≤30° slight-* gentle-curve gate (parity with slowdown.py):
      # slow highway traffic (≤20 mph) on a shallow highway curve must never
      # arm a spurious turn desire — geometry confirms it is not an intersection.
      if is_slight_gentle_curve(geom, maneuver.maneuver_modifier):
        self._reset_pre_action()
        self._prev_left_blinker = CS.leftBlinker
        self._prev_right_blinker = CS.rightBlinker
        return
      d_min, d_max = desire_distance_window(maneuver.kind, geom, TURN_DESIRE_MIN_M, TURN_DESIRE_MAX_M)
      in_window = self._window_with_hysteresis(distance, d_min, d_max)
      speed_ok = self._turn_speed_ok(CS.vEgo)
      blindspot = (blindspot_left if maneuver.side == NavManeuverSide.LEFT else blindspot_right)
      edge = (left_edge if maneuver.side == NavManeuverSide.LEFT else right_edge)
      if in_window and speed_ok and not blindspot and not edge:
        if auto_mode or confirmed:
          self._fire_turn_desire(maneuver.side, auto_mode, confirmed, _auto_may_fire)
      else:
        self._reset_pre_action()

    # --- Roundabouts / rotaries: slowdown-only (never inject turn desire) ---
    # Mapbox roundabout/rotary/roundabout-turn banners previously armed
    # turnLeft/turnRight here, which cut the raised center-island curb on the R1S.
    # NavGuidedSlowdown still decelerates to ~12–15 mph; desire stays none.
    elif maneuver.kind == NavManeuverKind.ROUNDABOUT:
      self.turn_direction = TurnDirection.none
      self._reset_pre_action()

    # --- Highway exit / fork lane changes ---
    elif maneuver.kind == NavManeuverKind.EXIT:
      if self._exit_lc_done:
        # One nav exit LC per maneuver — never chain toward the shoulder
        self._reset_pre_action()
        self._prev_left_blinker = CS.leftBlinker
        self._prev_right_blinker = CS.rightBlinker
        return

      lanes = getattr(nav_instruction, "lanes", None)
      lane_ok = lane_guidance_supports(maneuver.side, lanes)
      d_max = exit_lc_max_distance(CS.vEgo, lane_guidance_ok=lane_ok)
      in_window = self._window_with_hysteresis(distance, EXIT_LC_MIN_M, d_max)
      speed_ok = CS.vEgo >= EXIT_LC_MIN_SPEED
      # Hard Level 2: never bypass blind-spot or road-edge checks
      blindspot = (blindspot_left if maneuver.side == NavManeuverSide.LEFT else blindspot_right)
      edge = (left_edge if maneuver.side == NavManeuverSide.LEFT else right_edge)
      if in_window and speed_ok and not blindspot and not edge:
        if auto_mode or confirmed:
          if _auto_may_fire():
            self.lane_change_direction = (
              LaneChangeDirection.left if maneuver.side == NavManeuverSide.LEFT else LaneChangeDirection.right
            )
            # Auto mode may bypass ALC nudge/delay; blinker-confirm must use ALC
            self.auto_lane_change = auto_mode
      else:
        self._reset_pre_action()
    else:
      self._reset_pre_action()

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
