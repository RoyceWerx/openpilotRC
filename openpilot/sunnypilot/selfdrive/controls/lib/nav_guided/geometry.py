"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Derive turn angle and local curvature from a navRoute polyline around the
upcoming maneuver. Falls back cleanly when the route is sparse or missing so
callers can use navInstruction modifier heuristics instead.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openpilot.common.constants import CV
from openpilot.selfdrive.navigation.route import along_path, cumulative_distance, local_meters
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.helpers import NavManeuverKind

# Minimum samples around the maneuver for a usable geometry fit
MIN_ROUTE_POINTS = 4
MIN_LOOK_SAMPLES = 3

# Chord lengths (m) for heading-in / heading-out around the maneuver
LOOK_BEHIND_M = 25.0
LOOK_AHEAD_M = 25.0
# Window used for local curvature (Menger) samples around the maneuver
CURVATURE_HALF_WINDOW_M = 40.0

# Comfortable lateral accel for geometry-based entry speed (matches SCC-Vision scale)
A_LAT_COMFORT = 2.0  # m/s^2

# Clamp bands for geometry-derived target speeds
TURN_SPEED_MIN = 8.0 * CV.MPH_TO_MS
TURN_SPEED_MAX = 25.0 * CV.MPH_TO_MS
EXIT_SPEED_MIN = 25.0 * CV.MPH_TO_MS
EXIT_SPEED_MAX = 55.0 * CV.MPH_TO_MS

# Instruction-modifier fallbacks when geometry is unavailable
FALLBACK_TURN_SPEED = {
  "sharp left": 12.0 * CV.MPH_TO_MS,
  "sharp right": 12.0 * CV.MPH_TO_MS,
  "uturn": 8.0 * CV.MPH_TO_MS,
  "slight left": 20.0 * CV.MPH_TO_MS,
  "slight right": 20.0 * CV.MPH_TO_MS,
}
FALLBACK_TURN_DEFAULT = 15.0 * CV.MPH_TO_MS
FALLBACK_EXIT_SPEED = {
  "slight left": 50.0 * CV.MPH_TO_MS,
  "slight right": 50.0 * CV.MPH_TO_MS,
}
FALLBACK_EXIT_DEFAULT = 40.0 * CV.MPH_TO_MS

# Heuristic turn angles (deg) when only the modifier is known
FALLBACK_TURN_ANGLE_DEG = {
  "sharp left": 100.0,
  "sharp right": 100.0,
  "uturn": 170.0,
  "slight left": 35.0,
  "slight right": 35.0,
  "left": 90.0,
  "right": 90.0,
}


@dataclass(frozen=True)
class RouteGeometry:
  """Geometry of the upcoming maneuver from navRoute, or a soft fallback."""
  valid: bool
  turn_angle_deg: float      # signed: + = left, - = right (nav/math convention for heading change)
  abs_turn_angle_deg: float
  curvature: float           # 1/m, unsigned peak near the maneuver
  exit_bearing_delta_rad: float  # expected heading change through the turn (unsigned rad)
  from_route: bool           # False when filled from instruction heuristics only

  @property
  def is_sharp(self) -> bool:
    return self.abs_turn_angle_deg >= 70.0

  @property
  def is_gentle(self) -> bool:
    return self.abs_turn_angle_deg <= 45.0


def _bearing_deg(p0: np.ndarray, p1: np.ndarray) -> float:
  """Bearing degrees from local-meter point p0 → p1 (east, north)."""
  return float(np.degrees(np.arctan2(p1[0] - p0[0], p1[1] - p0[1])) % 360.0)


def _angle_diff_deg(a: float, b: float) -> float:
  """Smallest signed difference a - b in (-180, 180]."""
  d = (a - b + 180.0) % 360.0 - 180.0
  return d if d != -180.0 else 180.0


def _point_at_distance(route: np.ndarray, distances: np.ndarray, target_m: float) -> np.ndarray:
  target_m = float(np.clip(target_m, 0.0, distances[-1]))
  lon = float(np.interp(target_m, distances, route[:, 0]))
  lat = float(np.interp(target_m, distances, route[:, 1]))
  return np.array([lon, lat], dtype=np.float64)


def _menger_curvature(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
  """Unsigned curvature (1/m) of the circle through three local-meter points."""
  ab = np.linalg.norm(b - a)
  bc = np.linalg.norm(c - b)
  ca = np.linalg.norm(a - c)
  if ab < 0.5 or bc < 0.5 or ca < 0.5:
    return 0.0
  area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
  denom = ab * bc * ca
  if denom < 1e-6:
    return 0.0
  return float(2.0 * area2 / denom)


def analyze_route_geometry(route_coords: np.ndarray | None,
                           ego_lon: float | None,
                           ego_lat: float | None,
                           maneuver_distance: float,
                           *,
                           maneuver_modifier: str | None = None) -> RouteGeometry:
  """Compute turn angle / curvature at the maneuver point along navRoute.

  `route_coords` is (N, 2) of (longitude, latitude) as published by navd.
  When the polyline is missing or sparse, returns an invalid geometry so the
  caller can fall back to instruction heuristics (see `fallback_geometry`).
  """
  empty = RouteGeometry(False, 0.0, 0.0, 0.0, 0.0, False)
  if route_coords is None or ego_lon is None or ego_lat is None:
    return empty
  route = np.asarray(route_coords, dtype=np.float64).reshape((-1, 2))
  if route.shape[0] < MIN_ROUTE_POINTS or not math.isfinite(maneuver_distance) or maneuver_distance < 0:
    return empty

  try:
    along_m, lateral_m = along_path(route, (ego_lon, ego_lat))
  except Exception:
    return empty
  # Far off the route → don't trust geometry
  if lateral_m > 40.0:
    return empty

  distances = cumulative_distance(route)
  if distances[-1] < 10.0:
    return empty

  maneuver_along = along_m + max(maneuver_distance, 0.0)
  if maneuver_along > distances[-1] + 5.0:
    # Maneuver past end of polyline
    return empty

  behind = _point_at_distance(route, distances, maneuver_along - LOOK_BEHIND_M)
  at = _point_at_distance(route, distances, maneuver_along)
  ahead = _point_at_distance(route, distances, maneuver_along + LOOK_AHEAD_M)

  origin = at
  # local_meters returns shape (2,) for a single lon/lat point — do not index [0]
  local_behind = np.asarray(local_meters(behind, origin), dtype=np.float64).reshape(2)
  local_at = np.zeros(2)
  local_ahead = np.asarray(local_meters(ahead, origin), dtype=np.float64).reshape(2)

  bearing_in = _bearing_deg(local_behind, local_at)
  bearing_out = _bearing_deg(local_at, local_ahead)
  turn_angle = _angle_diff_deg(bearing_out, bearing_in)  # + left, - right

  # Peak Menger curvature in a window around the maneuver
  samples = np.linspace(
    max(0.0, maneuver_along - CURVATURE_HALF_WINDOW_M),
    min(distances[-1], maneuver_along + CURVATURE_HALF_WINDOW_M),
    max(MIN_LOOK_SAMPLES * 2, 9),
  )
  pts = np.array([_point_at_distance(route, distances, s) for s in samples])
  local = local_meters(pts, origin)
  kappa = 0.0
  for i in range(1, len(local) - 1):
    kappa = max(kappa, _menger_curvature(local[i - 1], local[i], local[i + 1]))

  # If angle is tiny and curvature is negligible, treat as unusable
  if abs(turn_angle) < 8.0 and kappa < 0.005:
    return empty

  return RouteGeometry(
    valid=True,
    turn_angle_deg=float(turn_angle),
    abs_turn_angle_deg=float(abs(turn_angle)),
    curvature=float(kappa),
    exit_bearing_delta_rad=float(math.radians(abs(turn_angle))),
    from_route=True,
  )


def fallback_geometry(kind: NavManeuverKind, maneuver_modifier: str | None) -> RouteGeometry:
  """Instruction-only geometry when navRoute is sparse or unavailable."""
  mod = (maneuver_modifier or "").strip().lower()
  angle = FALLBACK_TURN_ANGLE_DEG.get(mod, 90.0 if kind == NavManeuverKind.TURN else 35.0)
  # Approximate curvature from angle over a nominal chord
  chord = 30.0 if kind == NavManeuverKind.TURN else 60.0
  kappa = abs(math.radians(angle)) / max(chord, 1.0)
  return RouteGeometry(
    valid=True,
    turn_angle_deg=angle,  # unsigned heuristic; side comes from the maneuver
    abs_turn_angle_deg=angle,
    curvature=kappa,
    exit_bearing_delta_rad=math.radians(angle),
    from_route=False,
  )


def target_speed_from_geometry(kind: NavManeuverKind, geometry: RouteGeometry,
                               maneuver_modifier: str | None = None) -> float:
  """Lateral-accel-bounded entry speed from curvature, with kind-specific clamps.

  Tight 90°+ intersection turns → slow so the R1S doesn't swing wide.
  Gentle highway forks → stay closer to cruise instead of dumping to 40 mph.
  """
  mod = (maneuver_modifier or "").strip().lower()

  if geometry.valid and geometry.curvature > 1e-4:
    v = math.sqrt(A_LAT_COMFORT / geometry.curvature)
  else:
    # Pure instruction fallback
    if kind == NavManeuverKind.TURN:
      return FALLBACK_TURN_SPEED.get(mod, FALLBACK_TURN_DEFAULT)
    if kind == NavManeuverKind.EXIT:
      return FALLBACK_EXIT_SPEED.get(mod, FALLBACK_EXIT_DEFAULT)
    return FALLBACK_TURN_DEFAULT

  if kind == NavManeuverKind.TURN:
    # Extra slowdown for sharp geometry so a heavy R1S doesn't exit wide
    if geometry.abs_turn_angle_deg >= 90.0:
      v *= 0.85
    return float(np.clip(v, TURN_SPEED_MIN, TURN_SPEED_MAX))

  if kind == NavManeuverKind.EXIT:
    # Gentle forks keep more speed; sharp exit ramps still slow
    if geometry.is_gentle:
      v = max(v, 45.0 * CV.MPH_TO_MS)
    return float(np.clip(v, EXIT_SPEED_MIN, EXIT_SPEED_MAX))

  return float(np.clip(v, TURN_SPEED_MIN, TURN_SPEED_MAX))


def desire_distance_window(kind: NavManeuverKind, geometry: RouteGeometry,
                           default_min: float, default_max: float) -> tuple[float, float]:
  """Widen the desire activation window for sharp turns so recognition isn't late."""
  if kind != NavManeuverKind.TURN or not geometry.valid:
    return default_min, default_max
  if geometry.is_sharp:
    # Start asking for the turn earlier on tight geometry
    return default_min, max(default_max, 120.0)
  if geometry.is_gentle:
    return default_min, min(default_max, 70.0)
  return default_min, default_max


def route_coords_from_msg(nav_route) -> np.ndarray | None:
  """Extract (N, 2) lon/lat array from a cereal NavRoute reader, or None."""
  try:
    coords = nav_route.coordinates
    if coords is None or len(coords) < MIN_ROUTE_POINTS:
      return None
    return np.array([(c.longitude, c.latitude) for c in coords], dtype=np.float64)
  except Exception:
    return None
