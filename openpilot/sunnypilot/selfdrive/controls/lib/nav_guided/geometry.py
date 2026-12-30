"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Derive turn angle and local curvature from a navRoute polyline around the
upcoming maneuver. Pre-projects the route into a local ENU cache so the 20 Hz
hot path does O(1) / local-window lookups instead of re-projecting lat/lon.

Falls back cleanly when the route is sparse or missing so callers can use
navInstruction modifier heuristics instead.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openpilot.common.constants import CV
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.route import cumulative_distance, local_meters, nearest_segment
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.helpers import (
  NavManeuverKind,
  NavManeuverSide,
  _side_from_modifier,
)

# Compass turn_angle from analyze_route_geometry is +right / -left. Reject a
# TURN sample whose signed angle clearly disagrees with the banner side.
GEOMETRY_SIDE_MISMATCH_DEG = 25.0

# Minimum samples around the maneuver for a usable geometry fit
MIN_ROUTE_POINTS = 4
MIN_LOOK_SAMPLES = 3

# Chord lengths (m) for heading-in / heading-out around the maneuver
LOOK_BEHIND_M = 25.0
LOOK_AHEAD_M = 25.0
# Tight roundabouts (~30–40 m diameter): ±25 m chords span the island and
# under-read curvature — use shorter chords for ROUNDABOUT kind only.
ROUNDABOUT_LOOK_BEHIND_M = 12.0
ROUNDABOUT_LOOK_AHEAD_M = 12.0
# Window used for local curvature (Menger) samples around the maneuver
CURVATURE_HALF_WINDOW_M = 40.0

# R1S Gen 1 (3.45 m wheelbase): shift the speed sample toward the curvature
# apex so entry isn't too hot and the long wheelbase doesn't swing wide.
APEX_LOOKAHEAD_MAX_M = 10.0
APEX_LOOKAHEAD_SHARP_DEG = 70.0
# Mild bearing smoothing kernel half-width (segments) when building the cache
BEARING_SMOOTH_HALF = 1

# Comfortable lateral accel for geometry-based entry speed (matches SCC-Vision scale)
A_LAT_COMFORT = 2.0  # m/s^2

# Rack-headroom (dκ/ds) speed shaping — physics-exact companion to v_lat.
# ω_wheel = steer_ratio · wheelbase · |dκ/ds| · v; keep under ~74% of Rivian
# R1 EPS 250°/s ceiling (MAX_ANGLE_RATE=2.5°/10ms). Never raises speed above
# v_lat / kind caps; never drops below TURN_SPEED_MIN (or kind floor).
DEFAULT_WHEELBASE_M = 3.45
DEFAULT_STEER_RATIO = 15.2
OMEGA_SAFE_RAD = math.radians(185.0)  # ≈ 74% of 250°/s
# Resample κ(s) at ≥8 m chords so single-vertex GPS/Mapbox kinks can't
# inflate |dκ/ds| into a false slowdown on ordinary intersection corners.
CURVATURE_RATE_MIN_DS_M = 8.0
# Reject absurd κ jumps between adjacent smoothed samples (1/m).
CURVATURE_RATE_MAX_JUMP = 0.12
# Below this |dκ/ds| (1/m²) treat as zero. Safe to sit near real S-curve rates
# (~0.004–0.02) because the opposite-sign gate rejects ordinary corners.
CURVATURE_RATE_NOISE = 0.003
# Opposite-sign reversal gate: both lobes must exceed this |κ| (1/m) so a
# single-direction corner (even with a −0.14 vertex kink) never arms v_rack.
# Real S-curves / roundabout entry→exit unwind clear this easily.
CURVATURE_REVERSAL_MIN_KAPPA = 0.01
# Live modelV2 path window for real-time rack-headroom (ignore near-zero noise).
MODEL_PATH_X_MIN_M = 4.0
MODEL_PATH_X_MAX_M = 30.0
MODEL_PATH_MIN_POINTS = 8

# Clamp bands for geometry-derived target speeds
TURN_SPEED_MIN = 8.0 * CV.MPH_TO_MS
TURN_SPEED_MAX = 25.0 * CV.MPH_TO_MS
EXIT_SPEED_MIN = 25.0 * CV.MPH_TO_MS
EXIT_SPEED_MAX = 55.0 * CV.MPH_TO_MS
ROUNDABOUT_SPEED_MIN = 8.0 * CV.MPH_TO_MS
# Cap at 12 mph so a tight (~30–35 m) roundabout exit's required rack unwind
# (dθ/dt ∝ v · dκ/ds) stays inside Rivian ACM/EPS real capability. At 15 mph
# the model commanded 27–45° ahead of the rack on Fortville Pike (rlog 00000061).
# 12 vs 15 mph cuts required unwind ~20% and lateral accel ~36% with zero EPS-
# fault risk — do NOT raise ANGLE_LIMITS / EPAS rate caps to chase this lag.
ROUNDABOUT_SPEED_MAX = 12.0 * CV.MPH_TO_MS

# Ego projection against cached ENU: local window around last match, full scan on jump
EGO_SEARCH_HALF_M = 80.0
EGO_JUMP_RESET_M = 150.0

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
# Sparse geometry: conservative roundabout entry (~11–12 mph band)
FALLBACK_ROUNDABOUT_DEFAULT = 11.0 * CV.MPH_TO_MS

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
FALLBACK_ROUNDABOUT_ANGLE_DEG = 90.0

# Lookahead beyond the current apex for chained off-ramp → turn envelopes
CHAIN_CURVATURE_LOOKAHEAD_M = 120.0


@dataclass(frozen=True)
class RouteGeometry:
  """Geometry of the upcoming maneuver from navRoute, or a soft fallback."""
  valid: bool
  turn_angle_deg: float      # signed compass delta: + = right, - = left (atan2 east/north)
  abs_turn_angle_deg: float
  curvature: float           # 1/m, unsigned peak near the maneuver
  exit_bearing_delta_rad: float  # expected heading change through the turn (unsigned rad)
  from_route: bool           # False when filled from instruction heuristics only
  apex_offset_m: float = 0.0  # along-path shift from nominal maneuver to curvature apex
  # Peak |dκ/ds| (1/m²) over the maneuver window from signed curvature samples.
  # 0.0 → rack-headroom is a no-op (straight / sparse / instruction fallback).
  peak_curvature_rate: float = 0.0

  @property
  def is_sharp(self) -> bool:
    return self.abs_turn_angle_deg >= 70.0

  @property
  def is_gentle(self) -> bool:
    return self.abs_turn_angle_deg <= 45.0


# Shared gate: Mapbox "slight *" with live route geometry confirming a shallow curve.
# Used by slowdown (skip brake) and desire (skip spurious turn) so they stay in lockstep.
GENTLE_CURVE_MAX_DEG = 30.0


def is_slight_gentle_curve(geometry: RouteGeometry | None, maneuver_modifier: str | None) -> bool:
  """True for a slight-* maneuver whose live route angle is ≤ GENTLE_CURVE_MAX_DEG.

  Fail-safe: missing / invalid / non-route geometry → False (do not suppress).
  """
  if geometry is None or not geometry.valid or not geometry.from_route:
    return False
  if not geometry.is_gentle or geometry.abs_turn_angle_deg > GENTLE_CURVE_MAX_DEG:
    return False
  return (maneuver_modifier or "").strip().lower().startswith("slight")


@dataclass
class CachedRoutePolyline:
  """Pre-projected navRoute: ENU, arc-lengths, bearings, curvatures."""
  fingerprint: tuple
  coords_ll: np.ndarray       # (N, 2) lon/lat
  local_enu: np.ndarray       # (N, 2) east/north relative to coords[0]
  distances: np.ndarray       # (N,) cumulative arc length (m)
  bearings_deg: np.ndarray    # (N-1,) segment bearings, lightly smoothed
  curvatures: np.ndarray      # (N,) Menger curvature at each vertex (ends 0)
  recv_time: float


def _bearing_deg(p0: np.ndarray, p1: np.ndarray) -> float:
  """Bearing degrees from local-meter point p0 → p1 (east, north)."""
  return float(np.degrees(np.arctan2(p1[0] - p0[0], p1[1] - p0[1])) % 360.0)


def _angle_diff_deg(a: float, b: float) -> float:
  """Smallest signed difference a - b in (-180, 180]."""
  d = (a - b + 180.0) % 360.0 - 180.0
  return d if d != -180.0 else 180.0


def _menger_curvature(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
  """Unsigned curvature (1/m) of the circle through three local-meter points."""
  ab = float(np.linalg.norm(b - a))
  bc = float(np.linalg.norm(c - b))
  ca = float(np.linalg.norm(a - c))
  if ab < 0.5 or bc < 0.5 or ca < 0.5:
    return 0.0
  area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
  denom = ab * bc * ca
  if denom < 1e-6:
    return 0.0
  return float(2.0 * area2 / denom)


def _signed_menger_curvature(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
  """Signed curvature (1/m): + = left (CCW) in east/north or x-forward/y-left frames."""
  ab = float(np.linalg.norm(b - a))
  bc = float(np.linalg.norm(c - b))
  ca = float(np.linalg.norm(a - c))
  if ab < 0.5 or bc < 0.5 or ca < 0.5:
    return 0.0
  cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
  denom = ab * bc * ca
  if denom < 1e-6:
    return 0.0
  return float(2.0 * cross / denom)


def _signed_curvature_at(cached: "CachedRoutePolyline", s: float,
                         chord_m: float = CURVATURE_RATE_MIN_DS_M) -> float:
  """Signed path curvature at along-path distance s via heading change over ±chord.

  Compass bearings are CW-from-north (+right). Negate so +κ matches left-positive
  vehicle/IMU convention used by rack-headroom and turn_heading.
  """
  behind = _local_at_distance(cached, s - chord_m)
  at = _local_at_distance(cached, s)
  ahead = _local_at_distance(cached, s + chord_m)
  dpsi_compass = math.radians(_angle_diff_deg(_bearing_deg(at, ahead), _bearing_deg(behind, at)))
  # Heading change over ~2·chord of path; +left after sign flip.
  return float(-dpsi_compass / max(2.0 * chord_m, 1e-3))


def _median3(values: np.ndarray) -> np.ndarray:
  """3-point median filter; ends keep their neighbor-median with themselves."""
  n = len(values)
  if n < 3:
    return values.copy()
  out = np.empty_like(values)
  out[0] = np.median(values[:2])
  out[-1] = np.median(values[-2:])
  for i in range(1, n - 1):
    out[i] = np.median(values[i - 1:i + 2])
  return out


def _peak_reversal_curvature_rate(samples_s: np.ndarray, kappas: np.ndarray,
                                  *, min_ds: float) -> float:
  """Peak |dκ/ds| only across opposite-sign smoothed κ lobes (true reversals).

  Ordinary single-direction corners (even with a sharp Mapbox vertex) never
  arm v_rack — v_lat already handles those. Finds the strongest opposite-sign
  lobe pair with both |κ| ≥ CURVATURE_REVERSAL_MIN_KAPPA and span ≥ min_ds,
  then returns |Δκ|/Δs. Adjacent-only checks miss 8–12 m reversals after
  median smoothing.
  """
  if len(samples_s) < 2 or len(kappas) != len(samples_s):
    return 0.0
  smoothed = _median3(np.asarray(kappas, dtype=np.float64))
  s = np.asarray(samples_s, dtype=np.float64)

  # Collect local extrema that clear the reversal floor (sign-preserving peaks)
  peaks: list[tuple[float, float]] = []  # (s, kappa)
  n = len(smoothed)
  for i in range(n):
    k = float(smoothed[i])
    if abs(k) < CURVATURE_REVERSAL_MIN_KAPPA:
      continue
    if i == 0 or i == n - 1:
      peaks.append((float(s[i]), k))
      continue
    # Local extremum in magnitude with consistent neighborhood sign
    if abs(k) >= abs(float(smoothed[i - 1])) and abs(k) >= abs(float(smoothed[i + 1])):
      peaks.append((float(s[i]), k))

  # Also consider the global max+ and max− in the window (roundabout lobes)
  pos_i = int(np.argmax(smoothed)) if n else -1
  neg_i = int(np.argmin(smoothed)) if n else -1
  if pos_i >= 0 and float(smoothed[pos_i]) >= CURVATURE_REVERSAL_MIN_KAPPA:
    peaks.append((float(s[pos_i]), float(smoothed[pos_i])))
  if neg_i >= 0 and float(smoothed[neg_i]) <= -CURVATURE_REVERSAL_MIN_KAPPA:
    peaks.append((float(s[neg_i]), float(smoothed[neg_i])))

  peak = 0.0
  for i in range(len(peaks)):
    for j in range(i + 1, len(peaks)):
      s0, k0 = peaks[i]
      s1, k1 = peaks[j]
      if k0 * k1 >= 0.0:
        continue
      ds = abs(s1 - s0)
      if ds < min_ds * 0.85:
        continue
      dk = abs(k1 - k0)
      if dk > CURVATURE_RATE_MAX_JUMP * 2.0:  # lobe-to-lobe can exceed adjacent jump cap
        # Still physical for a full reversal; clamp contribution via ds floor
        pass
      peak = max(peak, dk / ds)
  return float(peak) if peak > CURVATURE_RATE_NOISE else 0.0


def peak_curvature_rate_near(cached: "CachedRoutePolyline | None", center_m: float,
                             half_window_m: float = CURVATURE_HALF_WINDOW_M,
                             *, min_ds: float = CURVATURE_RATE_MIN_DS_M) -> float:
  """Peak |dκ/ds| (1/m²) from signed κ(s) over a smoothed arc-length window.

  Samples at ≥`min_ds` (≥8 m) spacing, 3-point median-filters κ, and only
  returns a rate across opposite-sign curvature lobes. A single GPS/Mapbox
  vertex kink on an ordinary turn cannot fabricate a rack-headroom slowdown
  or chatter as the ego window slides. Returns 0.0 when sparse/noisy/straight
  or when there is no true reversal.
  """
  if cached is None or half_window_m <= 0.0 or min_ds < 1.0:
    return 0.0
  lo = max(0.0, float(center_m) - float(half_window_m))
  hi = min(float(cached.distances[-1]), float(center_m) + float(half_window_m))
  if hi - lo < 2.0 * min_ds:
    return 0.0

  # Uniform arc-length grid (≥ min_ds) — never denser than the noise floor.
  n = max(3, int((hi - lo) / min_ds) + 1)
  samples_s = np.linspace(lo, hi, n)
  kappas = np.array([_signed_curvature_at(cached, float(s), chord_m=min_ds) for s in samples_s],
                    dtype=np.float64)
  return _peak_reversal_curvature_rate(samples_s, kappas, min_ds=min_ds)


def peak_curvature_rate_from_xy(x, y, *,
                                x_min: float = MODEL_PATH_X_MIN_M,
                                x_max: float = MODEL_PATH_X_MAX_M,
                                min_ds: float = CURVATURE_RATE_MIN_DS_M) -> float:
  """Peak |dκ/ds| along a modelV2 (or any) path in vehicle frame (x fwd, y left).

  Uses points with x ∈ [x_min, x_max], requires ≥ MODEL_PATH_MIN_POINTS raw
  samples, smooths at ≥`min_ds` chords, median-filters κ, and only arms on
  opposite-sign reversals. Returns 0.0 on invalid/empty/straight paths.
  """
  try:
    xs = np.asarray(list(x), dtype=np.float64).reshape(-1)
    ys = np.asarray(list(y), dtype=np.float64).reshape(-1)
  except Exception:
    return 0.0
  if xs.size < MODEL_PATH_MIN_POINTS or ys.size != xs.size:
    return 0.0
  if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
    return 0.0

  mask = (xs >= x_min) & (xs <= x_max)
  if int(np.count_nonzero(mask)) < 4:
    return 0.0
  pts = np.column_stack([xs[mask], ys[mask]])

  # Arc length along the filtered polyline
  deltas = np.diff(pts, axis=0)
  seg = np.linalg.norm(deltas, axis=1)
  if float(np.sum(seg)) < 2.0 * min_ds:
    return 0.0
  s = np.concatenate([[0.0], np.cumsum(seg)])

  # Resample at ≥ min_ds; evaluate signed Menger on a 3-point window
  samples_s: list[float] = [float(s[0])]
  samples_xy: list[np.ndarray] = [pts[0]]
  last_s = float(s[0])
  for i in range(1, len(s)):
    if float(s[i]) - last_s >= min_ds:
      samples_s.append(float(s[i]))
      samples_xy.append(pts[i])
      last_s = float(s[i])
  if len(samples_xy) < 3:
    return 0.0

  kappas: list[float] = []
  kappa_s: list[float] = []
  for i in range(1, len(samples_xy) - 1):
    k = _signed_menger_curvature(samples_xy[i - 1], samples_xy[i], samples_xy[i + 1])
    kappas.append(k)
    kappa_s.append(samples_s[i])
  if len(kappas) < 2:
    return 0.0

  return _peak_reversal_curvature_rate(
    np.asarray(kappa_s, dtype=np.float64),
    np.asarray(kappas, dtype=np.float64),
    min_ds=min_ds,
  )


def rack_headroom_speed(dkappa_ds: float, *,
                        wheelbase: float = DEFAULT_WHEELBASE_M,
                        steer_ratio: float = DEFAULT_STEER_RATIO,
                        omega_safe: float = OMEGA_SAFE_RAD) -> float:
  """Max v (m/s) so |ω_wheel| = steer_ratio·wheelbase·|dκ/ds|·v ≤ omega_safe.

  Returns +inf when |dκ/ds| is negligible (straight / gentle → no rack trim).
  """
  try:
    denom = abs(float(steer_ratio) * float(wheelbase) * float(dkappa_ds))
  except (TypeError, ValueError):
    return float("inf")
  if not math.isfinite(denom) or denom < 1e-12:
    return float("inf")
  return float(omega_safe / denom)


def apply_rack_headroom(v_lat: float, dkappa_ds: float, *,
                        v_floor: float,
                        wheelbase: float = DEFAULT_WHEELBASE_M,
                        steer_ratio: float = DEFAULT_STEER_RATIO) -> float:
  """Combine lateral-accel and rack-headroom caps: max(v_floor, min(v_lat, v_rack)).

  Only ever trims speed further when a rapid curvature reversal would saturate
  the rack. Never raises above v_lat; never drops below v_floor.
  """
  if not math.isfinite(v_lat):
    return float(v_floor)
  if v_lat <= v_floor:
    return float(v_floor)
  if not math.isfinite(dkappa_ds) or abs(dkappa_ds) <= CURVATURE_RATE_NOISE:
    return float(v_lat)
  v_rack = rack_headroom_speed(dkappa_ds, wheelbase=wheelbase, steer_ratio=steer_ratio)
  if not math.isfinite(v_rack):
    return float(v_lat)
  return float(max(v_floor, min(v_lat, v_rack)))


def _smooth_bearings(bearings: np.ndarray, half: int = BEARING_SMOOTH_HALF) -> np.ndarray:
  """Circular mean over a small window to kill single-segment GPS noise."""
  if half <= 0 or len(bearings) < 3:
    return bearings
  n = len(bearings)
  out = np.empty_like(bearings)
  rad = np.radians(bearings)
  for i in range(n):
    lo = max(0, i - half)
    hi = min(n, i + half + 1)
    window = rad[lo:hi]
    out[i] = float(np.degrees(np.arctan2(np.mean(np.sin(window)), np.mean(np.cos(window)))) % 360.0)
  return out


def route_fingerprint(coords: np.ndarray, recv_time: float) -> tuple:
  """Cheap identity for cache hit detection (geometry + publish time)."""
  n = int(coords.shape[0])
  if n == 0:
    return (0, float(recv_time))
  # Sample ends + midpoint so a mid-route edit still invalidates
  mid = n // 2
  return (
    n,
    float(coords[0, 0]), float(coords[0, 1]),
    float(coords[mid, 0]), float(coords[mid, 1]),
    float(coords[-1, 0]), float(coords[-1, 1]),
    float(recv_time),
  )


def build_route_cache(coords: np.ndarray, recv_time: float = 0.0) -> CachedRoutePolyline | None:
  """Project lon/lat → ENU once; precompute arc-lengths, bearings, curvatures."""
  route = np.asarray(coords, dtype=np.float64).reshape((-1, 2))
  if route.shape[0] < MIN_ROUTE_POINTS:
    return None

  distances = cumulative_distance(route)
  if distances[-1] < 10.0:
    return None

  local = local_meters(route, route[0]).reshape((-1, 2))
  bearings = np.empty(len(local) - 1, dtype=np.float64)
  for i in range(len(local) - 1):
    bearings[i] = _bearing_deg(local[i], local[i + 1])
  bearings = _smooth_bearings(bearings)

  curvatures = np.zeros(len(local), dtype=np.float64)
  for i in range(1, len(local) - 1):
    curvatures[i] = _menger_curvature(local[i - 1], local[i], local[i + 1])

  return CachedRoutePolyline(
    fingerprint=route_fingerprint(route, recv_time),
    coords_ll=route,
    local_enu=local,
    distances=distances,
    bearings_deg=bearings,
    curvatures=curvatures,
    recv_time=float(recv_time),
  )


class RoutePolylineCache:
  """Invalidate-on-fingerprint cache of a pre-projected navRoute."""

  def __init__(self):
    self._cached: CachedRoutePolyline | None = None
    self._last_segment: int = 0
    # Cumulative arc length (m) of the latest ego projection on this cache.
    # None until analyze_route_geometry projects ego onto the current fingerprint.
    self._last_along_m: float | None = None
    self.hits = 0
    self.misses = 0
    self.builds = 0

  def reset(self) -> None:
    self._cached = None
    self._last_segment = 0
    self._last_along_m = None
    self.hits = 0
    self.misses = 0
    self.builds = 0

  @property
  def cached(self) -> CachedRoutePolyline | None:
    return self._cached

  @property
  def last_segment(self) -> int:
    return self._last_segment

  @property
  def last_along_m(self) -> float | None:
    return self._last_along_m

  def set_last_segment(self, segment: int) -> None:
    self._last_segment = max(0, int(segment))

  def set_last_along_m(self, along_m: float) -> None:
    self._last_along_m = float(along_m)

  def set_ego_projection(self, segment: int, along_m: float) -> None:
    """Record the latest ego segment index + cumulative along-path meters."""
    self.set_last_segment(segment)
    self.set_last_along_m(along_m)

  def get_or_build(self, coords: np.ndarray | None,
                   recv_time: float = 0.0) -> CachedRoutePolyline | None:
    if coords is None:
      self.misses += 1
      return None
    route = np.asarray(coords, dtype=np.float64).reshape((-1, 2))
    if route.shape[0] < MIN_ROUTE_POINTS:
      self.misses += 1
      return None

    fp = route_fingerprint(route, recv_time)
    if self._cached is not None and self._cached.fingerprint == fp:
      self.hits += 1
      return self._cached

    self.misses += 1
    built = build_route_cache(route, recv_time)
    if built is None:
      return None
    self._cached = built
    self._last_segment = 0
    self._last_along_m = None
    self.builds += 1
    return self._cached


def _local_at_distance(cached: CachedRoutePolyline, target_m: float) -> np.ndarray:
  """Interpolate precomputed ENU at an along-path distance — no lat/lon trig."""
  target_m = float(np.clip(target_m, 0.0, cached.distances[-1]))
  east = float(np.interp(target_m, cached.distances, cached.local_enu[:, 0]))
  north = float(np.interp(target_m, cached.distances, cached.local_enu[:, 1]))
  return np.array([east, north], dtype=np.float64)


def _along_path_enu(local_enu: np.ndarray, distances: np.ndarray, point_enu: np.ndarray,
                    *, seg_lo: int = 0, seg_hi: int | None = None) -> tuple[float, float, int]:
  """Project a local-ENU ego point onto the polyline — parity with along_path().

  Returns (along_m, lateral_m, segment_index). `seg_lo`/`seg_hi` limit the
  segment search (hi exclusive); None hi → end of polyline.
  """
  n_seg = int(local_enu.shape[0]) - 1
  if n_seg < 1:
    return 0.0, float("inf"), 0
  lo = int(np.clip(seg_lo, 0, n_seg - 1))
  hi = n_seg if seg_hi is None else int(np.clip(seg_hi, lo + 1, n_seg))
  starts = local_enu[lo:hi]
  ends = local_enu[lo + 1:hi + 1]
  seg_local, _, lateral = nearest_segment(starts, ends, point_enu)
  segment = lo + int(seg_local)
  # Match along_path: arc to segment start + planar distance to the ego point
  along = float(distances[segment] + np.linalg.norm(point_enu - local_enu[segment]))
  return along, float(lateral), segment


def project_ego_along_cached(cached: CachedRoutePolyline, ego_lon: float, ego_lat: float,
                             last_segment: int = 0,
                             *, force_full: bool = False) -> tuple[float, float, int]:
  """Project ego (lon, lat) into cached ENU and find along/lateral distance.

  Uses a local-window search around `last_segment` (falling back to a
  vectorized full-ENU scan on cache build/reset or a large jump).
  """
  ego_enu = local_meters(np.array([ego_lon, ego_lat], dtype=np.float64),
                         cached.coords_ll[0]).reshape(2)
  n_seg = int(cached.local_enu.shape[0]) - 1
  if n_seg < 1:
    return 0.0, float("inf"), 0

  def full_scan() -> tuple[float, float, int]:
    return _along_path_enu(cached.local_enu, cached.distances, ego_enu)

  if force_full or last_segment < 0:
    return full_scan()

  last = int(np.clip(last_segment, 0, n_seg - 1))
  center_m = float(cached.distances[last])
  # Segments whose start distance falls inside the local window
  starts_m = cached.distances[:-1]
  near = np.flatnonzero(
    (starts_m >= center_m - EGO_SEARCH_HALF_M) & (starts_m <= center_m + EGO_SEARCH_HALF_M)
  )
  if len(near) < 1:
    return full_scan()

  lo, hi = int(near[0]), int(near[-1]) + 1
  along, lateral, segment = _along_path_enu(
    cached.local_enu, cached.distances, ego_enu, seg_lo=lo, seg_hi=hi,
  )
  # Large along-path jump vs last match → re-scan the full polyline
  if abs(along - center_m) > EGO_JUMP_RESET_M:
    return full_scan()
  return along, lateral, segment


def _peak_curvature_near(cached: CachedRoutePolyline, center_m: float,
                         half_window_m: float = CURVATURE_HALF_WINDOW_M) -> tuple[float, float]:
  """Return (peak_kappa, along_m_of_peak) in a window around center_m."""
  lo = center_m - half_window_m
  hi = center_m + half_window_m
  mask = (cached.distances >= lo) & (cached.distances <= hi)
  if not np.any(mask):
    return 0.0, center_m
  idxs = np.flatnonzero(mask)
  peak_i = int(idxs[np.argmax(cached.curvatures[idxs])])
  return float(cached.curvatures[peak_i]), float(cached.distances[peak_i])


def _apex_offset(turn_angle_abs_deg: float, maneuver_along: float,
                 peak_along: float) -> float:
  """Shift sample toward curvature apex for sharp turns (R1S wide-exit fix)."""
  if turn_angle_abs_deg < APEX_LOOKAHEAD_SHARP_DEG:
    return 0.0
  raw = peak_along - maneuver_along
  return float(np.clip(raw, -APEX_LOOKAHEAD_MAX_M, APEX_LOOKAHEAD_MAX_M))


def analyze_route_geometry(route_coords: np.ndarray | None,
                           ego_lon: float | None,
                           ego_lat: float | None,
                           maneuver_distance: float,
                           *,
                           maneuver_modifier: str | None = None,
                           kind: NavManeuverKind | None = None,
                           cache: RoutePolylineCache | None = None,
                           recv_time: float = 0.0) -> RouteGeometry:
  """Compute turn angle / curvature at the maneuver point along navRoute.

  `route_coords` is (N, 2) of (longitude, latitude) as published by navd.
  When `cache` is provided, the polyline is projected once per fingerprint and
  subsequent 20 Hz calls reuse ENU / bearings / curvatures. Ego is projected
  into the cached ENU frame with a local-window segment search (full scan on
  cache build / reset / large jump) — no per-frame lat/lon re-projection.

  For TURN maneuvers, a clear LEFT/RIGHT banner that disagrees with the signed
  polyline angle beyond GEOMETRY_SIDE_MISMATCH_DEG returns empty so callers
  fall back instead of braking for the wrong curve.
  """
  empty = RouteGeometry(False, 0.0, 0.0, 0.0, 0.0, False, 0.0, 0.0)
  if route_coords is None or ego_lon is None or ego_lat is None:
    return empty
  if not math.isfinite(maneuver_distance) or maneuver_distance < 0:
    return empty

  cached: CachedRoutePolyline | None = None
  force_full = False
  if cache is not None:
    prev = cache.cached
    cached = cache.get_or_build(route_coords, recv_time)
    # Full ENU scan on first build or fingerprint change
    force_full = prev is None or (cached is not None and prev is not cached)
  else:
    cached = build_route_cache(route_coords, recv_time)
    force_full = True

  if cached is None:
    return empty

  try:
    last_seg = cache.last_segment if cache is not None else 0
    along_m, lateral_m, seg_idx = project_ego_along_cached(
      cached, ego_lon, ego_lat, last_seg, force_full=force_full,
    )
    if cache is not None:
      cache.set_ego_projection(seg_idx, along_m)
  except Exception:
    return empty
  if lateral_m > 40.0:
    return empty

  distances = cached.distances
  maneuver_along = along_m + max(maneuver_distance, 0.0)
  if maneuver_along > distances[-1] + 5.0:
    return empty

  # Shorter chords for roundabouts so ±25 m arms don't span the island
  look_behind = ROUNDABOUT_LOOK_BEHIND_M if kind == NavManeuverKind.ROUNDABOUT else LOOK_BEHIND_M
  look_ahead = ROUNDABOUT_LOOK_AHEAD_M if kind == NavManeuverKind.ROUNDABOUT else LOOK_AHEAD_M

  # Peak curvature + apex offset (R1S: sample slightly toward the apex)
  kappa, peak_along = _peak_curvature_near(cached, maneuver_along)
  # Provisional angle from behind/ahead of the nominal maneuver for apex decision
  behind0 = _local_at_distance(cached, maneuver_along - look_behind)
  at0 = _local_at_distance(cached, maneuver_along)
  ahead0 = _local_at_distance(cached, maneuver_along + look_ahead)
  provisional_angle = abs(_angle_diff_deg(_bearing_deg(at0, ahead0), _bearing_deg(behind0, at0)))
  apex = _apex_offset(provisional_angle, maneuver_along, peak_along)
  sample_along = maneuver_along + apex

  behind = _local_at_distance(cached, sample_along - look_behind)
  at = _local_at_distance(cached, sample_along)
  ahead = _local_at_distance(cached, sample_along + look_ahead)

  bearing_in = _bearing_deg(behind, at)
  bearing_out = _bearing_deg(at, ahead)
  # Compass bearings (CW from north): positive turn_angle = right, negative = left
  turn_angle = _angle_diff_deg(bearing_out, bearing_in)

  if kappa < 1e-6:
    # Fallback: evaluate a few Menger samples from cached ENU if vertex peak was flat
    samples = np.linspace(
      max(0.0, sample_along - CURVATURE_HALF_WINDOW_M),
      min(distances[-1], sample_along + CURVATURE_HALF_WINDOW_M),
      max(MIN_LOOK_SAMPLES * 2, 9),
    )
    pts = np.array([_local_at_distance(cached, s) for s in samples])
    for i in range(1, len(pts) - 1):
      kappa = max(kappa, _menger_curvature(pts[i - 1], pts[i], pts[i + 1]))

  if abs(turn_angle) < 8.0 and kappa < 0.005:
    return empty

  # Direction-mismatched polyline: LEFT banner on a clear right bend (or vice
  # versa) → empty so slowdown falls back instead of using the wrong curve.
  if kind == NavManeuverKind.TURN:
    side = _side_from_modifier(maneuver_modifier or "")
    if side == NavManeuverSide.LEFT and turn_angle > GEOMETRY_SIDE_MISMATCH_DEG:
      return empty
    if side == NavManeuverSide.RIGHT and turn_angle < -GEOMETRY_SIDE_MISMATCH_DEG:
      return empty

  # Peak |dκ/ds| for rack-headroom — smoothed ≥5.5 m chords, fail-safe 0 on noise
  dkappa = peak_curvature_rate_near(cached, sample_along)

  return RouteGeometry(
    valid=True,
    turn_angle_deg=float(turn_angle),
    abs_turn_angle_deg=float(abs(turn_angle)),
    curvature=float(kappa),
    exit_bearing_delta_rad=float(math.radians(abs(turn_angle))),
    from_route=True,
    apex_offset_m=float(apex),
    peak_curvature_rate=float(dkappa),
  )


def fallback_geometry(kind: NavManeuverKind, maneuver_modifier: str | None) -> RouteGeometry:
  """Instruction-only geometry when navRoute is sparse or unavailable."""
  mod = (maneuver_modifier or "").strip().lower()
  if kind == NavManeuverKind.ROUNDABOUT:
    angle = FALLBACK_ROUNDABOUT_ANGLE_DEG
    chord = 25.0
  elif kind == NavManeuverKind.TURN:
    angle = FALLBACK_TURN_ANGLE_DEG.get(mod, 90.0)
    chord = 30.0
  else:
    angle = FALLBACK_TURN_ANGLE_DEG.get(mod, 35.0)
    chord = 60.0
  kappa = abs(math.radians(angle)) / max(chord, 1.0)
  return RouteGeometry(
    valid=True,
    turn_angle_deg=angle,
    abs_turn_angle_deg=angle,
    curvature=kappa,
    exit_bearing_delta_rad=math.radians(angle),
    from_route=False,
    apex_offset_m=0.0,
    peak_curvature_rate=0.0,
  )


def target_speed_from_geometry(kind: NavManeuverKind, geometry: RouteGeometry,
                               maneuver_modifier: str | None = None, *,
                               wheelbase: float = DEFAULT_WHEELBASE_M,
                               steer_ratio: float = DEFAULT_STEER_RATIO,
                               dkappa_ds: float | None = None) -> float:
  """Lateral-accel-bounded entry speed from curvature, with kind-specific clamps.

  Tight 90°+ intersection turns → slow so the R1S doesn't swing wide.
  Gentle highway forks → stay closer to cruise instead of dumping to 40 mph.
  Roundabouts → conservative entry (~12–15 mph) when geometry is sparse.

  Optional `dkappa_ds` (else `geometry.peak_curvature_rate`) applies a physics-
  exact rack-headroom cap alongside v_lat: v = max(v_floor, min(v_lat, v_rack)).
  Only trims further on rapid steering reversals; never raises speed.
  """
  mod = (maneuver_modifier or "").strip().lower()
  rate = float(geometry.peak_curvature_rate if dkappa_ds is None else dkappa_ds)

  # Sparse / instruction-only roundabout geometry → fixed conservative entry
  if kind == NavManeuverKind.ROUNDABOUT and (not geometry.from_route or geometry.curvature <= 1e-4):
    return FALLBACK_ROUNDABOUT_DEFAULT

  if geometry.valid and geometry.curvature > 1e-4:
    v = math.sqrt(A_LAT_COMFORT / geometry.curvature)
  else:
    if kind == NavManeuverKind.TURN:
      return FALLBACK_TURN_SPEED.get(mod, FALLBACK_TURN_DEFAULT)
    if kind == NavManeuverKind.EXIT:
      return FALLBACK_EXIT_SPEED.get(mod, FALLBACK_EXIT_DEFAULT)
    if kind == NavManeuverKind.ROUNDABOUT:
      return FALLBACK_ROUNDABOUT_DEFAULT
    return FALLBACK_TURN_DEFAULT

  # Gentle forks / shallow curves: lateral-accel already keeps speed high and a
  # sparse Mapbox kink must never dump via false |dκ/ds|. Skip rack trim.
  apply_rack = not geometry.is_gentle

  if kind == NavManeuverKind.TURN:
    # Extra slowdown for sharp geometry so a heavy R1S doesn't exit wide.
    # Apex offset already biased the sample; still clip sharp turns harder.
    if geometry.abs_turn_angle_deg >= 90.0:
      v *= 0.85
    elif geometry.abs_turn_angle_deg >= 70.0:
      v *= 0.92
    if apply_rack:
      v = apply_rack_headroom(v, rate, v_floor=TURN_SPEED_MIN,
                              wheelbase=wheelbase, steer_ratio=steer_ratio)
    return float(np.clip(v, TURN_SPEED_MIN, TURN_SPEED_MAX))

  if kind == NavManeuverKind.EXIT:
    if geometry.is_gentle:
      v = max(v, 45.0 * CV.MPH_TO_MS)
    elif apply_rack:
      v = apply_rack_headroom(v, rate, v_floor=EXIT_SPEED_MIN,
                              wheelbase=wheelbase, steer_ratio=steer_ratio)
    return float(np.clip(v, EXIT_SPEED_MIN, EXIT_SPEED_MAX))

  if kind == NavManeuverKind.ROUNDABOUT:
    # Roundabout geometry often underestimates curvature at the island — bias slow.
    v *= 0.9
    # Roundabouts always see entry→exit κ reversal — apply rack even if angle
    # classification looks "gentle" from short chords.
    v = apply_rack_headroom(v, rate, v_floor=ROUNDABOUT_SPEED_MIN,
                            wheelbase=wheelbase, steer_ratio=steer_ratio)
    return float(np.clip(v, ROUNDABOUT_SPEED_MIN, ROUNDABOUT_SPEED_MAX))

  if apply_rack:
    v = apply_rack_headroom(v, rate, v_floor=TURN_SPEED_MIN,
                            wheelbase=wheelbase, steer_ratio=steer_ratio)
  return float(np.clip(v, TURN_SPEED_MIN, TURN_SPEED_MAX))


def peak_curvature_lookahead(cached: CachedRoutePolyline | None,
                              center_m: float,
                              ahead_m: float = CHAIN_CURVATURE_LOOKAHEAD_M) -> float:
  """Peak Menger curvature from center_m out to center_m+ahead_m (chained envelope)."""
  if cached is None or ahead_m <= 0.0:
    return 0.0
  kappa, _ = _peak_curvature_near(cached, center_m + ahead_m * 0.5, half_window_m=ahead_m * 0.5)
  return float(kappa)


def desire_distance_window(kind: NavManeuverKind, geometry: RouteGeometry,
                           default_min: float, default_max: float) -> tuple[float, float]:
  """Widen/narrow the desire activation window by kind + geometry."""
  if kind == NavManeuverKind.ROUNDABOUT:
    # Fire late so the R1S doesn't cut across the center island
    return default_min, min(default_max, 55.0)
  if kind != NavManeuverKind.TURN or not geometry.valid:
    return default_min, default_max
  if geometry.is_sharp:
    # Start asking for the turn earlier on tight geometry; apex_offset stretches entry
    stretch = 120.0 + min(abs(geometry.apex_offset_m), APEX_LOOKAHEAD_MAX_M)
    return default_min, max(default_max, stretch)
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


def resolve_geometry_from_sm(sm, distance: float, kind: NavManeuverKind,
                             maneuver_modifier: str | None,
                             cache: RoutePolylineCache | None = None) -> RouteGeometry:
  """Shared hot-path geometry resolve for DesireHelper / NavGuidedSlowdown.

  Returns fallback_geometry when navRoute/GPS are missing so callers always
  get a usable RouteGeometry without allocating on the failure path beyond
  the fallback dataclass.
  """
  route = None
  ego_lon = ego_lat = None
  route_recv = 0.0
  try:
    if sm is not None and sm.seen.get("navRoute", False) and sm.valid.get("navRoute", False):
      route = route_coords_from_msg(sm["navRoute"])
      route_recv = float(sm.recv_time.get("navRoute", 0.0) or 0.0)
    gps_svc = latest_gps_source(sm) if sm is not None else None
    if gps_svc is not None:
      gps = sm[gps_svc]
      ego_lon, ego_lat = float(gps.longitude), float(gps.latitude)
  except Exception:
    route = None

  geom = analyze_route_geometry(
    route, ego_lon, ego_lat, distance,
    maneuver_modifier=maneuver_modifier,
    kind=kind,
    cache=cache,
    recv_time=route_recv,
  )
  if not geom.valid:
    return fallback_geometry(kind, maneuver_modifier)
  return geom
