#!/usr/bin/env python3
import json
import math
import os
import time

import numpy as np
import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.api import API_HOST, Api
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.route import along_path, local_meters
from openpilot.selfdrive.navigation.rivian_route_match import (
  DEVIATION_COUNTER_MIN, NAV_ROUTE_FILE, ROUTE_SOURCE_FALLBACK, ROUTE_SOURCE_RIVIAN,
  EGO_OFF_RIVIAN_M, bearings_param, ego_distance_to_rivian_m,
  max_cross_track_m, read_nav_route_handoff,
  route_deviation_needs_rematch, sample_constrained_coordinates,
  sample_dense_rematch_coordinates, update_route_source, validate_handoff,
  waypoints_param,
)

REROUTE_DISTANCE = 25
MANEUVER_TRANSITION_THRESHOLD = 10
REROUTE_COUNTER_MIN = 3
ROUTE_RESEND_PERIOD = 10  # updates (seconds); a restarted mapsd gets the route within this
RECOMPUTE_HOLD = 10  # updates (seconds) between route requests; a new destination skips it
POLYLINE_REROUTE_HOLD = 3  # updates between Rivian Google Maps polyline-change recalcs (debounce)
# Debounce between Google Maps off-route dense rematches (separate from off-route ego hold)
DEVIATION_REROUTE_HOLD = 5
# Rivian progress refreshes (prefix-trim / ETA) change polyline_hash without leaving the corridor.
# Ahead cross-track at/under this keeps PR #23's rematch stall latch and skips force_polyline.
SAME_CORRIDOR_XT_M = 30.0
# GPS sanity gate: reject poor fixes and single-tick teleports that would corrupt step_idx / vias.
GPS_HACC_MAX_M = 35.0
GPS_JUMP_FLOOR_M = 40.0
GPS_JUMP_MIN_SPEED_MS = 10.0
GPS_JUMP_FACTOR = 2.5
GPS_TELEPORT_CONFIRM_N = 3
LAST_POSITION_PARAM = "LastGPSPositionFused"  # mapd's fallback position; gps_fuser also saves it every 60 s, navd at stops
LAST_POSITION_MIN_MOVE = 50  # meters moved before the saved position is updated
LAST_POSITION_PERIOD = 300  # seconds between saves while moving; a stop is saved right away
STOPPED_SPEED = 1.0  # m/s
# Auto-pop head NavDestinationWaypoints once ego is within this radius (haversine).
# Keeps remaining vias across off-route reroutes; empty list removes the Params key.
WAYPOINT_ARRIVAL_M = 50.0
_EARTH_RADIUS_M = 6371008.8  # mean Earth radius (matches route.METERS_PER_DEGREE)


# Mapbox's lane arrows ("slight right", "sharp left", "uturn"...) as navInstruction's Direction
def lane_direction(text: str) -> str:
  if 'straight' in text:
    return 'straight'
  for side in ('left', 'right'):
    if side in text:
      return 'slight' + side.capitalize() if 'slight' in text else side
  return 'none'


def banner_lanes(banner) -> list[dict]:
  """The lanes in a Mapbox banner's sub-banner, leftmost first; empty where Mapbox has no lane data.
  A lane is 'active' when it can be used for the maneuver."""
  sub = banner.get('sub') or {}
  lanes = []
  for component in sub.get('components') or []:
    if component.get('type') != 'lane':
      continue
    lane = {
      'directions': [lane_direction(d) for d in component.get('directions') or []],
      'active': bool(component.get('active', False)),
    }
    if component.get('active_direction'):
      lane['activeDirection'] = lane_direction(component['active_direction'])
    lanes.append(lane)
  return lanes


def intersection_lanes(step) -> list[dict]:
  """Mapbox step.intersections[].lanes → navInstruction.lanes (fail-soft when absent).

  Banner sub-lanes are preferred when present; many arterial turns only expose
  lane guidance on the maneuver intersection (`valid` / `indications` /
  `valid_indication`). Prefer the last intersection that carries lanes.
  """
  intersections = step.get('intersections') if isinstance(step, dict) else None
  if not intersections:
    return []
  for inter in reversed(list(intersections)):
    if not isinstance(inter, dict):
      continue
    raw = inter.get('lanes')
    if not raw:
      continue
    lanes = []
    for item in raw:
      if not isinstance(item, dict):
        continue
      indications = item.get('indications') or []
      directions = [lane_direction(str(d)) for d in indications]
      # Mapbox: valid=True means this lane can be used for the upcoming maneuver
      active = bool(item.get('valid', False)) or bool(item.get('active', False))
      lane = {
        'directions': directions,
        'active': active,
      }
      valid_ind = item.get('valid_indication') or item.get('active_direction') or item.get('activeDirection')
      if valid_ind:
        lane['activeDirection'] = lane_direction(str(valid_ind))
      elif active and len(directions) == 1:
        lane['activeDirection'] = directions[0]
      lanes.append(lane)
    if lanes:
      return lanes
  return []


def select_banner(banners, distance_to_maneuver):
  """The banner to show now: the last one still ahead of the ego, else the first."""
  if not banners:
    return None
  return next((b for b in reversed(banners) if distance_to_maneuver < b['distanceAlongGeometry']), banners[0])


def set_banner(instruction, banners, distance_to_maneuver, step=None):
  """Fill the banner fields from the banner to show now: the last one still ahead of the ego, else the first.

  When the banner has no sub-lanes, fall back to Mapbox `step.intersections[].lanes`
  so arterial multi-lane guidance can populate `navInstruction.lanes`.
  """
  banner = select_banner(banners, distance_to_maneuver)
  if banner is None:
    if step is not None:
      instruction.lanes = intersection_lanes(step)
    return
  instruction.showFull = distance_to_maneuver < banner['distanceAlongGeometry']
  primary = banner['primary']
  instruction.maneuverPrimaryText = primary.get('text') or ''
  instruction.maneuverType = primary.get('type') or ''
  instruction.maneuverModifier = primary.get('modifier') or ''
  if banner.get('secondary') is not None:
    instruction.maneuverSecondaryText = banner['secondary']['text']
  lanes = banner_lanes(banner)
  if not lanes and step is not None:
    lanes = intersection_lanes(step)
  instruction.lanes = lanes


def validate_via_waypoint(wp) -> tuple[float, float] | None:
  """Classic NavDestinationWaypoints entry [[lon, lat], ...] → (lon, lat) if in range."""
  try:
    if not isinstance(wp, (list, tuple)) or len(wp) < 2:
      return None
    lon, lat = float(wp[0]), float(wp[1])
    if not (math.isfinite(lon) and math.isfinite(lat)):
      return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
      return None
    return lon, lat
  except (TypeError, ValueError):
    return None


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
  """Great-circle distance in meters between two (lon, lat) points."""
  p1 = math.radians(lat1)
  p2 = math.radians(lat2)
  dphi = math.radians(lat2 - lat1)
  dlmb = math.radians(lon2 - lon1)
  a = math.sin(dphi * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb * 0.5) ** 2
  return 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def upcoming_maneuvers(route, step_idx, along_geometry, distance_to_maneuver):
  """Build navInstruction.allManeuvers from route steps (absolute remaining distances).

  Mirrors stock comma navd: each step with bannerInstructions contributes a
  {distance, type, modifier} entry so callers can look ahead to chained
  off-ramp → turn/roundabout envelopes.
  """
  if route is None or step_idx is None:
    return []
  maneuvers = []
  for i, step_i in enumerate(route):
    banners = step_i.get('bannerInstructions') or []
    if not banners:
      continue
    if i < step_idx:
      distance = -sum(route[j]['distance'] for j in range(i + 1, step_idx)) - along_geometry
    elif i == step_idx:
      distance = distance_to_maneuver
    else:
      distance = distance_to_maneuver + sum(route[j]['distance'] for j in range(step_idx + 1, i + 1))
    banner = select_banner(banners, distance)
    if banner is None:
      continue
    primary = banner.get('primary') or {}
    mtype = primary.get('type') or ''
    if not mtype:
      continue
    maneuvers.append({
      'distance': float(distance),
      'type': mtype,
      'modifier': primary.get('modifier') or '',
    })
  return maneuvers


class RouteEngine:
  def __init__(self, sm, pm, params=None, rivian_route_file: str | None = None):
    self.sm = sm
    self.pm = pm
    self.params = params if params is not None else Params()
    self.rivian_route_file = rivian_route_file if rivian_route_file is not None else NAV_ROUTE_FILE

    self.last_position = None  # (longitude, latitude)
    self.last_bearing = None

    self.nav_destination = None
    self.step_idx = None
    self.route = None
    self.route_geometry = None  # an (n, 2) array of (longitude, latitude) per step

    self.recompute_hold = 0
    self.reroute_counter = 0
    self.requested_destination = None  # the last destination a route was requested for
    self.requested_polyline_hash = None  # Rivian Google Maps polyline last used for a request
    self.requested_stop_index = None  # Rivian multi-stop index last used for a request
    self.route_source = ROUTE_SOURCE_FALLBACK
    self.polyline_recompute_hold = 0
    self.deviation_counter = 0
    self.deviation_recompute_hold = 0
    self.previously_deviated = False
    self._pending_dense_divergence: int | None = None  # set when a dense rematch is requested
    # Polyline hash for which a dense rematch failed to improve XT (suppress rematch thrash)
    self._rematch_stalled_hash: str | None = None
    self._pending_rematch_xt: float | None = None  # XT at the moment a dense rematch was forced
    self._dense_rematch_done = False  # one dense rematch per Rivian corridor
    self._dense_rematch_xt: float | None = None
    self._v_ego_ms: float | None = None
    # Last Rivian Google Maps points [(lat, lon), ...] used for matching / same-corridor checks
    self._last_rivian_points_latlon: list[tuple[float, float]] | None = None
    # GPS teleport hold: candidate (lon, lat, bearing) + consecutive consistent confirmations
    self._gps_candidate: tuple[float, float, float] | None = None
    self._gps_candidate_count = 0
    self._gps_prev_mono: float | None = None

    # Until the GPS has a fix after a cold start, route from where the car was last seen.
    # A real fix replaces it, and the usual off-route check reroutes if the car moved.
    self.saved_position = self.load_last_position()
    self.saved_at = -float('inf')  # the first fix is saved right away
    self.last_position = self.saved_position

    self.mapbox_token = os.environ.get("MAPBOX_TOKEN")
    self.api = Api(self.params.get("DongleId")) if self.mapbox_token is None else None
    self.mapbox_host = "https://api.mapbox.com" if self.mapbox_token is not None else API_HOST.rstrip('/') + '/v1/nav'

  def _gps_max_jump_m(self, *, v_ego: float, gps_speed: float, dt: float) -> float:
    """Single-tick jump threshold (m): floor 40 m, or 2.5× max(v, gps_speed, 10)×dt."""
    return max(GPS_JUMP_FLOOR_M, max(v_ego, gps_speed, GPS_JUMP_MIN_SPEED_MS) * dt * GPS_JUMP_FACTOR)

  def _accept_gps_fix(self, gps, *, now_mono: float | None = None) -> bool:
    """Gate last_position updates: reject no-fix, poor hAcc, and unconfirmed teleports.

    Returns True when this tick's fix was applied to last_position / last_bearing.
    A held teleport never pops waypoints or drives step_idx / recompute.
    """
    if gps is None or not bool(getattr(gps, "hasFix", False)):
      return False
    try:
      hacc = float(getattr(gps, "horizontalAccuracy", 0.0) or 0.0)
    except (TypeError, ValueError):
      hacc = 0.0
    if hacc > GPS_HACC_MAX_M:
      return False

    try:
      lon = float(gps.longitude)
      lat = float(gps.latitude)
      bearing = float(getattr(gps, "bearingDeg", 0.0) or 0.0)
    except (TypeError, ValueError, AttributeError):
      return False
    if not (math.isfinite(lon) and math.isfinite(lat)):
      return False

    speed_raw = getattr(gps, "speed", None)
    try:
      gps_speed = float(speed_raw) if speed_raw is not None else 0.0
    except (TypeError, ValueError):
      gps_speed = 0.0
    if not math.isfinite(gps_speed):
      gps_speed = 0.0
    v_ego = float(self._v_ego_ms) if self._v_ego_ms is not None else gps_speed

    now = time.monotonic() if now_mono is None else float(now_mono)
    dt = 1.0 if self._gps_prev_mono is None else max(now - self._gps_prev_mono, 1e-3)
    self._gps_prev_mono = now
    max_jump = self._gps_max_jump_m(v_ego=v_ego, gps_speed=gps_speed, dt=dt)

    if self.last_position is not None:
      jump = haversine_m(self.last_position[0], self.last_position[1], lon, lat)
      if jump > max_jump:
        # Hold until GPS_TELEPORT_CONFIRM_N consecutive consistent fixes agree.
        if self._gps_candidate is not None:
          cand_jump = haversine_m(self._gps_candidate[0], self._gps_candidate[1], lon, lat)
          if cand_jump <= max_jump:
            self._gps_candidate = (lon, lat, bearing)
            self._gps_candidate_count += 1
          else:
            self._gps_candidate = (lon, lat, bearing)
            self._gps_candidate_count = 1
        else:
          self._gps_candidate = (lon, lat, bearing)
          self._gps_candidate_count = 1

        if self._gps_candidate_count < GPS_TELEPORT_CONFIRM_N:
          cloudlog.event(
            "navd.gps_teleport_held",
            jump_m=round(jump, 1),
            max_jump_m=round(max_jump, 1),
            confirm=self._gps_candidate_count,
          )
          return False

        lon, lat, bearing = self._gps_candidate
        self._gps_candidate = None
        self._gps_candidate_count = 0
        cloudlog.event("navd.gps_teleport_confirmed", jump_m=round(jump, 1))
      else:
        self._gps_candidate = None
        self._gps_candidate_count = 0
    else:
      self._gps_candidate = None
      self._gps_candidate_count = 0

    self.last_position = (lon, lat)
    self.last_bearing = bearing
    if speed_raw is not None and math.isfinite(gps_speed):
      self._v_ego_ms = gps_speed
    return True

  def update(self):
    self.sm.update(0)

    source = latest_gps_source(self.sm)
    gps_ok = False
    if source is not None:
      gps = self.sm[source]
      gps_ok = self._accept_gps_fix(gps)
      if gps_ok:
        speed = getattr(gps, 'speed', None)
        self.save_last_position(speed)
    # Pop already-passed via stops before any reroute so Mapbox never routes
    # back to a waypoint the R1S has already driven through. Strictly requires
    # a current GPS fix — never pop from a stale saved last_position alone.
    self.maybe_pop_passed_waypoints(gps_ok=gps_ok)
    route = self.route
    try:
      self.recompute_route(gps_ok=gps_ok)
      self.send_instruction()
    except Exception:
      cloudlog.exception("navd.failed_to_compute")
    # mapsd dedupes repeats, so a periodic resend is how a restarted mapsd gets the route
    if self.route is not route or self.sm.frame % ROUTE_RESEND_PERIOD == 0:
      self.send_route()

  def maybe_pop_passed_waypoints(self, gps_ok: bool = False) -> int:
    """Auto-pop head NavDestinationWaypoints within WAYPOINT_ARRIVAL_M of ego.

    Requires a fresh GPS fix this tick (`gps_ok=True`). A stale/saved
    `last_position` alone must never delete a via. Remaining vias stay in
    Params across off-route reroutes. When the list is empty the key is
    removed. Invalid head entries are dropped so a bad via cannot block later
    stops. Returns the number of entries removed.
    """
    if not gps_ok or self.last_position is None:
      return 0
    via = self.params.get("NavDestinationWaypoints")
    if not isinstance(via, list) or not via:
      return 0

    ego_lon, ego_lat = float(self.last_position[0]), float(self.last_position[1])
    remaining = list(via)
    popped = 0
    while remaining:
      parsed = validate_via_waypoint(remaining[0])
      if parsed is None:
        remaining.pop(0)
        popped += 1
        continue
      lon, lat = parsed
      if haversine_m(ego_lon, ego_lat, lon, lat) <= WAYPOINT_ARRIVAL_M:
        remaining.pop(0)
        popped += 1
        continue
      break

    if popped == 0:
      return 0
    if remaining:
      self.params.put("NavDestinationWaypoints", remaining)
    else:
      self.params.remove("NavDestinationWaypoints")
    cloudlog.event("navd.waypoint_auto_pop", popped=popped, remaining=len(remaining))
    return popped

  def _rivian_handoff(self, destination):
    """Fresh Rivian Google Maps handoff matching this destination, or None."""
    raw = read_nav_route_handoff(self.rivian_route_file)
    return validate_handoff(raw, destination, now=time.time())  # noqa: TID251 - compare to wall stamp from rivian_bridge

  def _matched_route_lonlat(self) -> list[tuple[float, float]] | None:
    """Active Mapbox-matched navRoute as [(lon, lat), ...], or None."""
    if self.route_geometry is None or not len(self.route_geometry):
      return None
    try:
      coords = np.concatenate(self.route_geometry)
    except ValueError:
      return None
    if coords.size < 4:
      return None
    return [(float(lon), float(lat)) for lon, lat in coords.tolist()]

  def _google_maps_deviation(self, handoff) -> tuple[bool, float, int | None]:
    """Cross-track of Mapbox-matched route vs Rivian Google Maps polyline."""
    if handoff is None or self.route_source != ROUTE_SOURCE_RIVIAN:
      return False, 0.0, None
    stalled = (
      self._rematch_stalled_hash is not None
      and handoff.get("hash") == self._rematch_stalled_hash
    )
    return route_deviation_needs_rematch(
      matched_lonlat=self._matched_route_lonlat(),
      rivian_points_latlon=handoff.get("points"),
      ego_lonlat=self.last_position,
      v_ego_ms=self._v_ego_ms,
      previously_deviated=self.previously_deviated,
      rematch_stalled=stalled,
    )

  def _clear_rematch_stall(self) -> None:
    self._rematch_stalled_hash = None
    self._pending_rematch_xt = None
    self._dense_rematch_done = False
    self._dense_rematch_xt = None

  def _store_rivian_points(self, handoff) -> None:
    pts = handoff.get("points") if isinstance(handoff, dict) else None
    if isinstance(pts, list) and len(pts) >= 2:
      self._last_rivian_points_latlon = [(float(lat), float(lon)) for lat, lon in pts]

  def _same_corridor_polyline_refresh(self, handoff) -> bool:
    """True when a new Rivian polyline hash is a same-corridor progress refresh.

    Prefix-trims / ETA updates change the Google-encoded string (and hash) but
    leave ahead-of-ego geometry within SAME_CORRIDOR_XT_M of the previously
    matched Rivian corridor — do not clear PR #23's stall latch or force_polyline.
    """
    if handoff is None or self._last_rivian_points_latlon is None or self.last_position is None:
      return False
    new_pts = handoff.get("points")
    if not isinstance(new_pts, list) or len(new_pts) < 2:
      return False
    new_lonlat = [(float(lon), float(lat)) for lat, lon in new_pts]
    xt = max_cross_track_m(
      new_lonlat, self._last_rivian_points_latlon, ego_lonlat=self.last_position,
    )
    return xt <= SAME_CORRIDOR_XT_M

  def _evaluate_rematch_stall(self, handoff, *, was_dense: bool) -> None:
    """After a Directions apply, latch rematch stall if dense rematch did not help."""
    if not was_dense or handoff is None or self.route_source != ROUTE_SOURCE_RIVIAN:
      return
    needs, xt_after, _ = route_deviation_needs_rematch(
      matched_lonlat=self._matched_route_lonlat(),
      rivian_points_latlon=handoff.get("points"),
      ego_lonlat=self.last_position,
      v_ego_ms=self._v_ego_ms,
      previously_deviated=False,
      rematch_stalled=False,
    )
    xt_before = self._pending_rematch_xt
    self._pending_rematch_xt = None
    self._dense_rematch_done = True
    self._dense_rematch_xt = xt_before
    # One dense attempt: any remaining divergence latches immediately.
    if needs:
      self._rematch_stalled_hash = handoff.get("hash")
      cloudlog.event(
        "navd.rivian_rematch_stalled",
        cross_track_m=round(xt_after, 1),
        cross_track_before_m=round(xt_before, 1) if xt_before is not None else None,
        polyline_hash=self._rematch_stalled_hash,
      )

  def recompute_route(self, gps_ok: bool):
    if self.last_position is None:
      return

    destination = self.params.get("NavDestination")
    if destination is None:
      self.clear_route()
      # Destination cleared → drop remaining vias (arrival / user clear)
      self.params.remove("NavDestinationWaypoints")
      self.recompute_hold = 0
      self.polyline_recompute_hold = 0
      self.deviation_recompute_hold = 0
      self.deviation_counter = 0
      self.previously_deviated = False
      self.requested_destination = None
      self.requested_polyline_hash = None
      self.requested_stop_index = None
      self._pending_dense_divergence = None
      self._last_rivian_points_latlon = None
      self._clear_rematch_stall()
      return
    new_destination = (destination['longitude'], destination['latitude'])

    # Don't recompute when GPS drifts in tunnels, but still route a destination the user just set
    if not gps_ok and self.step_idx is not None and new_destination == self.requested_destination:
      return

    handoff = self._rivian_handoff(new_destination)
    polyline_hash = handoff.get("hash") if handoff else None
    stop_index = handoff.get("stopIndex") if handoff else None
    polyline_changed = (
      polyline_hash is not None and polyline_hash != self.requested_polyline_hash
    )
    # Multi-stop / charger handoff: stop index advanced with a fresh polyline
    stop_changed = (
      stop_index is not None
      and self.requested_stop_index is not None
      and stop_index != self.requested_stop_index
    )
    # Same-corridor Rivian progress refresh (prefix-trim / ETA): advance hash, keep stall.
    if (
      polyline_changed
      and not stop_changed
      and new_destination == self.requested_destination
      and self._same_corridor_polyline_refresh(handoff)
    ):
      if (
        self._rematch_stalled_hash is not None
        and self._rematch_stalled_hash == self.requested_polyline_hash
      ):
        self._rematch_stalled_hash = polyline_hash
      self.requested_polyline_hash = polyline_hash
      self._store_rivian_points(handoff)
      cloudlog.event(
        "navd.rivian_same_corridor_refresh",
        polyline_hash=polyline_hash,
        rematch_stalled=self._rematch_stalled_hash is not None,
      )
      polyline_changed = False

    # Fresh Rivian geometry / stop → allow rematch again (route line genuinely changed)
    if polyline_changed or stop_changed or new_destination != self.requested_destination:
      self._clear_rematch_stall()

    self.recompute_hold -= 1
    self.polyline_recompute_hold -= 1
    self.deviation_recompute_hold -= 1

    # Google Maps off-route: Mapbox-matched geometry drifted, or ego recovered onto Rivian
    needs_dev, xt_m, div_idx = self._google_maps_deviation(handoff)
    # The immediate post-rematch sample may miss a divergence that reappears on a
    # later tick. Suppress another dense request while ego remains on Rivian's route.
    if (needs_dev and self._dense_rematch_done and self._rematch_stalled_hash is None
        and handoff is not None and self.last_position is not None and handoff.get("points")
        and ego_distance_to_rivian_m(self.last_position, handoff["points"]) <= EGO_OFF_RIVIAN_M):
      self._rematch_stalled_hash = handoff.get("hash")
      cloudlog.event(
        "navd.rivian_rematch_stalled",
        cross_track_m=round(xt_m, 1),
        cross_track_before_m=(round(self._dense_rematch_xt, 1)
                              if self._dense_rematch_xt is not None else None),
        polyline_hash=self._rematch_stalled_hash,
        reason="divergence_after_dense_rematch",
      )
      needs_dev = False
    if needs_dev:
      self.deviation_counter += 1
      self.previously_deviated = True
    else:
      self.deviation_counter = 0
    force_deviation = (
      needs_dev
      and self.deviation_counter > DEVIATION_COUNTER_MIN
      and self.deviation_recompute_hold <= 0
    )

    recompute = self.should_recompute() or new_destination != self.nav_destination
    # A destination the user just set routes right away; Rivian Google Maps reroutes
    # (polyline hash / stop advance) use a shorter debounce; off-route retries wait out the hold
    force_dest = new_destination != self.requested_destination or stop_changed
    force_polyline = (polyline_changed or stop_changed) and self.polyline_recompute_hold <= 0
    if force_dest or force_polyline or force_deviation or (recompute and self.recompute_hold <= 0):
      # Drop stale maneuvers immediately on stop advance / destination change so
      # HUD + nav_guided never keep the finished leg's banner while rematching.
      if force_dest or stop_changed:
        self.clear_route(keep_destination=True)
      self.recompute_hold = RECOMPUTE_HOLD
      if force_polyline or stop_changed:
        self.polyline_recompute_hold = POLYLINE_REROUTE_HOLD
      if force_deviation:
        self.deviation_recompute_hold = DEVIATION_REROUTE_HOLD
        self._pending_dense_divergence = div_idx
        self._pending_rematch_xt = xt_m
        cloudlog.event(
          "navd.rivian_route_deviation",
          cross_track_m=round(xt_m, 1),
          divergence_index=div_idx,
          stop_index=stop_index,
        )
      else:
        self._pending_dense_divergence = None
        self._pending_rematch_xt = None
      self.calculate_route(new_destination, stop_index=stop_index)
      self.reroute_counter = 0
      self.deviation_counter = 0

  def _directions_params(self, token, lang, n_coords: int) -> dict:
    params = {
      'access_token': token,
      'geometries': 'geojson',
      'overview': 'full',
      'steps': 'true',
      'banner_instructions': 'true',
      'alternatives': 'false',
      'language': lang,
    }
    bearings = bearings_param(self.last_bearing, n_coords)
    if bearings is not None:
      params['bearings'] = bearings
    waypoints = waypoints_param(n_coords)
    if waypoints is not None:
      params['waypoints'] = waypoints
    return params

  def _apply_route_response(self, r, route_source: str, polyline_hash: str | None,
                            stop_index: int | None = None) -> bool:
    if not len(r.get('routes') or []):
      cloudlog.warning("Got empty route response")
      return False
    # With waypoints=0;last there is a single leg (no spurious arrive-at-via maneuvers)
    legs = r['routes'][0].get('legs') or []
    if not legs:
      cloudlog.warning("Got route with no legs")
      return False
    self.route = legs[0]['steps']
    self.route_geometry = [np.array(step['geometry']['coordinates'], dtype=np.float64).reshape((-1, 2)) for step in self.route]
    self.step_idx = 0
    self.route_source = route_source
    self.requested_polyline_hash = polyline_hash
    if stop_index is not None:
      self.requested_stop_index = stop_index
    # A successful Rivian-constrained match clears the recovery latch
    if route_source == ROUTE_SOURCE_RIVIAN:
      self.previously_deviated = False
    update_route_source(self.rivian_route_file, route_source)
    cloudlog.event("navd.route_source", source=route_source, stop_index=stop_index)
    return True

  def _request_directions(self, coords: list[tuple[float, float]], token, lang):
    params = self._directions_params(token, lang, len(coords))
    coords_str = ';'.join(f'{lon},{lat}' for lon, lat in coords)
    url = self.mapbox_host + '/directions/v5/mapbox/driving-traffic/' + coords_str
    resp = requests.get(url, params=params, timeout=10)
    if resp.status_code != 200:
      cloudlog.event("API request failed", status_code=resp.status_code, text=resp.text, error=True)
    resp.raise_for_status()
    return resp.json(), params

  def calculate_route(self, destination, stop_index: int | None = None):
    assert self.last_position is not None
    cloudlog.warning(f"Calculating route {self.last_position} -> {destination}")
    self.nav_destination = destination
    self.requested_destination = destination
    dense_div = self._pending_dense_divergence
    self._pending_dense_divergence = None

    lang = self.params.get('LanguageSetting')
    if lang is not None:
      lang = lang.replace('main_', '')

    token = self.mapbox_token
    if self.api is not None:
      token = self.api.get_token()

    handoff = self._rivian_handoff(destination)
    constrained_coords = None
    polyline_hash = None
    if stop_index is None and handoff is not None:
      stop_index = handoff.get("stopIndex")
    if handoff is not None:
      try:
        if dense_div is not None:
          constrained_coords = sample_dense_rematch_coordinates(
            handoff["points"], self.last_position, destination,
            divergence_index=dense_div,
          )
          cloudlog.event("navd.rivian_dense_rematch", divergence_index=dense_div,
                         n_coords=len(constrained_coords))
        else:
          constrained_coords = sample_constrained_coordinates(
            handoff["points"], self.last_position, destination,
          )
        polyline_hash = handoff.get("hash")
      except Exception:
        cloudlog.exception("navd.rivian_polyline_sample_failed")
        constrained_coords = None

    # Prefer Rivian Google Maps–constrained Directions; fall back to plain Mapbox on any failure
    try:
      if constrained_coords is not None and len(constrained_coords) >= 2:
        try:
          r, _ = self._request_directions(constrained_coords, token, lang)
          if self._apply_route_response(r, ROUTE_SOURCE_RIVIAN, polyline_hash, stop_index=stop_index):
            self._store_rivian_points(handoff)
            self._evaluate_rematch_stall(handoff, was_dense=dense_div is not None)
            return
          cloudlog.event("navd.rivian_constrained_empty", error=True)
        except requests.exceptions.RequestException:
          cloudlog.exception("navd.rivian_constrained_failed")
          # Dense rematch failed: try a normal constrained sample before Mapbox fallback
          if dense_div is not None and handoff is not None:
            try:
              fallback_coords = sample_constrained_coordinates(
                handoff["points"], self.last_position, destination,
              )
              r, _ = self._request_directions(fallback_coords, token, lang)
              if self._apply_route_response(r, ROUTE_SOURCE_RIVIAN, polyline_hash, stop_index=stop_index):
                self._store_rivian_points(handoff)
                self._evaluate_rematch_stall(handoff, was_dense=True)
                return
            except requests.exceptions.RequestException:
              cloudlog.exception("navd.rivian_constrained_retry_failed")

      # Fail-safe: Mapbox Directions with optional opview via waypoints (Level 2 — never stall nav)
      # Classic openpilot schema: NavDestinationWaypoints = [[lon, lat], ...]
      # Keep vias across off-route reroutes until arrival / destination clear / overwrite.
      coords = [self.last_position]
      via = self.params.get("NavDestinationWaypoints")
      if isinstance(via, list):
        for wp in via:
          parsed = validate_via_waypoint(wp)
          if parsed is not None:
            coords.append(parsed)
      coords.append(destination)
      r, _ = self._request_directions(coords, token, lang)
      if self._apply_route_response(r, ROUTE_SOURCE_FALLBACK, polyline_hash if constrained_coords else None,
                                    stop_index=stop_index):
        # Fallback route: if this was a dense rematch attempt that still disagrees, stall
        if dense_div is not None and handoff is not None:
          self._rematch_stalled_hash = handoff.get("hash")
          cloudlog.event(
            "navd.rivian_rematch_stalled",
            cross_track_m=None,
            reason="mapbox_fallback",
            polyline_hash=self._rematch_stalled_hash,
          )
        return
      self.clear_route()

    except requests.exceptions.RequestException:
      cloudlog.exception("failed to get route")
      self.clear_route()

  def send_instruction(self):
    msg = messaging.new_message('navInstruction', valid=True)

    if self.step_idx is None:
      msg.valid = False
      self.pm.send('navInstruction', msg)
      return

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    step = self.route[self.step_idx]
    along_geometry, _ = along_path(self.route_geometry[self.step_idx], self.last_position)
    distance_to_maneuver_along_geometry = step['distance'] - along_geometry

    # Current instruction. The final arrive step often has empty bannerInstructions —
    # do NOT replay the previous turn's banner (that left stale maneuverType/modifier
    # all the way to the destination and made navGuided slow for a nonexistent turn).
    msg.navInstruction.maneuverDistance = distance_to_maneuver_along_geometry
    set_banner(msg.navInstruction, step['bannerInstructions'], distance_to_maneuver_along_geometry, step=step)

    # Upcoming maneuvers (incl. current) for chained off-ramp → turn/roundabout
    msg.navInstruction.allManeuvers = upcoming_maneuvers(
      self.route, self.step_idx, along_geometry, distance_to_maneuver_along_geometry,
    )

    # Total remaining distance and time: the rest of this step, then every step after it
    remaining = 1.0 - along_geometry / max(step['distance'], 1)
    future = self.route[self.step_idx + 1:]
    msg.navInstruction.distanceRemaining = step['distance'] * remaining + sum(s['distance'] for s in future)
    msg.navInstruction.timeRemaining = step['duration'] * remaining + sum(s['duration'] for s in future)

    self.pm.send('navInstruction', msg)

    # Transition to next route segment
    if distance_to_maneuver_along_geometry < -MANEUVER_TRANSITION_THRESHOLD:
      if self.step_idx + 1 < len(self.route):
        self.step_idx += 1
        self.recompute_hold = 0
      else:
        cloudlog.warning("Destination reached")

        # Clear route if driving away from destination
        if np.linalg.norm(local_meters(self.last_position, self.nav_destination)) > REROUTE_DISTANCE:
          self.params.remove("NavDestination")
          self.params.remove("NavDestinationWaypoints")
          self.clear_route()

  def send_route(self):
    coords = np.concatenate(self.route_geometry) if self.route_geometry is not None else np.empty((0, 2))
    msg = messaging.new_message('navRoute', valid=True)
    msg.navRoute.coordinates = [{'longitude': lon, 'latitude': lat} for lon, lat in coords.tolist()]
    self.pm.send('navRoute', msg)

  def load_last_position(self):
    try:
      position = json.loads(self.params.get(LAST_POSITION_PARAM) or '')
      return float(position['longitude']), float(position['latitude'])
    except (TypeError, ValueError, KeyError):
      return None

  def save_last_position(self, speed):
    now = time.monotonic()
    stopped = speed is not None and speed < STOPPED_SPEED
    if not stopped and now - self.saved_at < LAST_POSITION_PERIOD:
      return
    if self.saved_position is not None and np.linalg.norm(local_meters(self.saved_position, self.last_position)) < LAST_POSITION_MIN_MOVE:
      return
    lon, lat = self.last_position
    self.params.put(LAST_POSITION_PARAM, json.dumps({'latitude': lat, 'longitude': lon}))
    self.saved_position, self.saved_at = self.last_position, now

  def clear_route(self, keep_destination: bool = False):
    """Drop the active Mapbox route (and its maneuvers).

    `keep_destination=True` is used on multi-stop advances so we clear stale
    banners immediately while calculate_route fills the next leg.
    """
    self.route = None
    self.route_geometry = None
    self.step_idx = None
    if not keep_destination:
      self.nav_destination = None
    self.route_source = ROUTE_SOURCE_FALLBACK

  def should_recompute(self):
    if self.step_idx is None:
      return True

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    # Don't recompute in last segment, assume destination is reached
    if self.step_idx == len(self.route) - 1:
      return False

    # TODO: Check for going wrong way in segment
    if along_path(self.route_geometry[self.step_idx], self.last_position)[1] > REROUTE_DISTANCE:
      self.reroute_counter += 1
    else:
      self.reroute_counter = 0
    return self.reroute_counter > REROUTE_COUNTER_MIN


def main():
  pm = messaging.PubMaster(['navInstruction', 'navRoute'])
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal'])

  rk = Ratekeeper(1.0)
  route_engine = RouteEngine(sm, pm)
  while True:
    route_engine.update()
    rk.keep_time()


if __name__ == "__main__":
  main()
