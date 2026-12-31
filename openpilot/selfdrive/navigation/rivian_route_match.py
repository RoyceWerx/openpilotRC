"""Rivian Google Maps route matching helpers for navd.

Takes the Google-encoded polyline that rivian_bridge hands off (see
`RIVIAN_NAV_ROUTE_FILE`), validates it against the active NavDestination, and
samples silent via-waypoints for Mapbox Directions so openpilot follows the same
roads as the Rivian screen — with a clean fall-back to unconstrained Directions.

No cereal / Params imports: pure stdlib + the shared polyline decoder.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any

from openpilot.selfdrive.navigation.rivian_feed import carry_forward_route_source
from openpilot.selfdrive.navigation.rivian_vehicle import decode_polyline

# Written by DestinationWriter (rivian_bridge); read by navd. RAM-only, like rivian_live.json.
NAV_ROUTE_FILE = os.environ.get("RIVIAN_NAV_ROUTE_FILE", "/dev/shm/rivian_nav_route.json")

DIRECTIONS_MAX_COORDS = 25  # Mapbox Directions limit (driving-traffic)
HANDOFF_MAX_AGE_S = 300.0   # without a fresh trip_info write, treat the handoff as stale
DEST_MATCH_M = 75.0         # NavDestination must land near the handoff stop
MIN_POLYLINE_POINTS = 2

ROUTE_SOURCE_RIVIAN = "rivian_google_maps"
ROUTE_SOURCE_FALLBACK = "mapbox_fallback"

# Cross-track drift of the Mapbox-matched navRoute vs Rivian Google Maps polyline.
# Urban/arterial is tighter; highway allows more Mapbox snap noise before rematch.
XT_URBAN_M = 60.0
XT_HIGHWAY_M = 100.0
HIGHWAY_SPEED_MS = 22.0  # ~50 mph — above this, use the highway threshold
# Ego is "back on" the Rivian polyline when closer than this (recovery rematch).
EGO_ON_RIVIAN_M = 25.0
# Ego left the Rivian corridor — clear a stalled rematch latch so we can try again.
EGO_OFF_RIVIAN_M = 60.0
# Debounce consecutive frames of significant drift before forcing a dense rematch.
DEVIATION_COUNTER_MIN = 3
# Dense rematch packs more vias near the divergence; still capped by Directions limit.
DENSE_REMATCH_RADIUS_M = 800.0
DENSE_REMATCH_FRACTION = 0.55  # share of via budget spent inside the radius
# After a dense rematch, require this much XT improvement (or under-threshold) to retry.
# Otherwise Mapbox/Rivian persistent disagreement would rematch every DEVIATION_REROUTE_HOLD.
REMATCH_IMPROVE_M = 15.0


def polyline_hash(encoded: str) -> str:
  return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def _metres(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
  dlat = (b_lat - a_lat) * 111320.0
  dlon = (b_lon - a_lon) * 111320.0 * math.cos(math.radians((a_lat + b_lat) / 2))
  return math.hypot(dlat, dlon)


def destination_matches(handoff_dest: dict[str, Any] | None, nav_dest: tuple[float, float],
                        tolerance_m: float = DEST_MATCH_M) -> bool:
  """nav_dest is (longitude, latitude), matching navd's internal convention."""
  if not isinstance(handoff_dest, dict):
    return False
  try:
    lat = float(handoff_dest["latitude"])
    lon = float(handoff_dest["longitude"])
  except (KeyError, TypeError, ValueError):
    return False
  if not (math.isfinite(lat) and math.isfinite(lon)):
    return False
  return _metres(lat, lon, nav_dest[1], nav_dest[0]) <= tolerance_m


def write_nav_route_handoff(path: str, *, polyline: str, destination: dict[str, float],
                            trip_id: str | None = None, updated_at: float | None = None,
                            route_source: str | None = None,
                            stop_index: int | None = None,
                            stop_count: int | None = None) -> dict[str, Any]:
  """Atomic write of the Rivian → navd handoff. Never logs coordinates.

  When `route_source` is None, any existing non-empty routeSource for the same
  destination (within DEST_MATCH_M) and tripId is carried forward so rivian_bridge
  refreshes do not flicker HUD routeSource until navd restamps.
  """
  dest = {"latitude": float(destination["latitude"]), "longitude": float(destination["longitude"])}
  payload: dict[str, Any] = {
    "v": 1,
    "polyline": polyline,
    "hash": polyline_hash(polyline),
    "destination": dest,
    "tripId": trip_id,
    "updated_at": float(updated_at) if updated_at is not None else 0.0,
    "source": "rivian_bridge",
  }
  if route_source is not None:
    payload["routeSource"] = route_source
  else:
    carried = carry_forward_route_source(
      read_nav_route_handoff(path), destination=dest, trip_id=trip_id, match_m=DEST_MATCH_M,
    )
    if carried is not None:
      payload["routeSource"] = carried
  if stop_index is not None:
    payload["stopIndex"] = int(stop_index)
  if stop_count is not None:
    payload["stopCount"] = int(stop_count)
  parent = os.path.dirname(path)
  if parent:
    os.makedirs(parent, exist_ok=True)
  tmp = path + ".tmp"
  with open(tmp, "w") as f:
    json.dump(payload, f, separators=(",", ":"))
  os.replace(tmp, path)
  return payload


def clear_nav_route_handoff(path: str) -> None:
  try:
    os.remove(path)
  except OSError:
    pass


def read_nav_route_handoff(path: str = NAV_ROUTE_FILE) -> dict[str, Any] | None:
  try:
    with open(path) as f:
      data = json.load(f)
  except (OSError, ValueError):
    return None
  return data if isinstance(data, dict) else None


def update_route_source(path: str, route_source: str) -> None:
  """Stamp the active route source onto the handoff file for RiView / opview (best-effort)."""
  data = read_nav_route_handoff(path)
  if data is None:
    return
  data["routeSource"] = route_source
  try:
    parent = os.path.dirname(path)
    if parent:
      os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
      json.dump(data, f, separators=(",", ":"))
    os.replace(tmp, path)
  except OSError:
    pass


def validate_handoff(data: dict[str, Any] | None, nav_dest: tuple[float, float],
                     now: float, max_age_s: float = HANDOFF_MAX_AGE_S) -> dict[str, Any] | None:
  """Return the handoff if it is fresh, well-formed, and matches nav_dest; else None."""
  if not data:
    return None
  polyline = data.get("polyline")
  if not isinstance(polyline, str) or len(polyline) < 2:
    return None
  try:
    updated_at = float(data.get("updated_at") or 0.0)
  except (TypeError, ValueError):
    return None
  if updated_at > 0 and now >= 1_700_000_000 and now - updated_at > max_age_s:
    return None
  if not destination_matches(data.get("destination"), nav_dest):
    return None
  points = decode_polyline(polyline)
  if len(points) < MIN_POLYLINE_POINTS:
    return None
  out = dict(data)
  out["points"] = points  # [(lat, lon), ...]
  out["hash"] = data.get("hash") or polyline_hash(polyline)
  return out


def _path_distances(points_lonlat: list[tuple[float, float]]) -> list[float]:
  """Cumulative meters along [(lon, lat), ...]."""
  along = [0.0]
  for i in range(1, len(points_lonlat)):
    lon0, lat0 = points_lonlat[i - 1]
    lon1, lat1 = points_lonlat[i]
    along.append(along[-1] + _metres(lat0, lon0, lat1, lon1))
  return along


def _nearest_index(points_lonlat: list[tuple[float, float]], lon: float, lat: float) -> int:
  return min(range(len(points_lonlat)), key=lambda i: _metres(points_lonlat[i][1], points_lonlat[i][0], lat, lon))


def _sample_along(points_lonlat: list[tuple[float, float]], count: int) -> list[tuple[float, float]]:
  """Evenly spaced samples along the path, keeping both ends. count >= 2."""
  if count <= 2 or len(points_lonlat) <= 2:
    return [points_lonlat[0], points_lonlat[-1]] if len(points_lonlat) >= 2 else list(points_lonlat)
  if len(points_lonlat) <= count:
    return list(points_lonlat)
  along = _path_distances(points_lonlat)
  total = along[-1]
  if total <= 0:
    step = (len(points_lonlat) - 1) / (count - 1)
    return [points_lonlat[round(i * step)] for i in range(count)]
  targets = [i * total / (count - 1) for i in range(count)]
  out: list[tuple[float, float]] = []
  j = 0
  for t in targets:
    while j + 1 < len(along) and along[j + 1] < t:
      j += 1
    if j + 1 >= len(along) or along[j + 1] == along[j]:
      out.append(points_lonlat[j])
      continue
    frac = (t - along[j]) / (along[j + 1] - along[j])
    lon = points_lonlat[j][0] + frac * (points_lonlat[j + 1][0] - points_lonlat[j][0])
    lat = points_lonlat[j][1] + frac * (points_lonlat[j + 1][1] - points_lonlat[j][1])
    out.append((lon, lat))
  out[0], out[-1] = points_lonlat[0], points_lonlat[-1]
  return out


def sample_constrained_coordinates(
  points_latlon: list[tuple[float, float]],
  ego_lonlat: tuple[float, float],
  dest_lonlat: tuple[float, float],
  max_coords: int = DIRECTIONS_MAX_COORDS,
) -> list[tuple[float, float]]:
  """Build Mapbox coordinate list [(lon, lat), ...] constrained to the Rivian polyline.

  Origin is the ego position, destination is dest_lonlat, and up to max_coords-2 silent
  via points are sampled along the polyline from nearest-to-ego through nearest-to-dest.
  """
  max_coords = max(2, min(max_coords, DIRECTIONS_MAX_COORDS))
  if len(points_latlon) < MIN_POLYLINE_POINTS:
    return [ego_lonlat, dest_lonlat]

  points = [(lon, lat) for lat, lon in points_latlon]  # → (lon, lat)
  # Trim behind ego; keep through the point nearest the active stop
  start = _nearest_index(points, ego_lonlat[0], ego_lonlat[1])
  end = max(start, _nearest_index(points, dest_lonlat[0], dest_lonlat[1]))
  ahead = points[start:end + 1]
  if len(ahead) < 2:
    ahead = points[start:] if start < len(points) - 1 else list(points[-2:])

  interior_budget = max_coords - 2  # ego + destination reserved
  if interior_budget <= 0:
    return [ego_lonlat, dest_lonlat]

  # Sample the ahead stretch; drop points that sit on ego/dest so we don't waste slots
  sampled = _sample_along(ahead, min(len(ahead), max(2, interior_budget + 2)))
  vias: list[tuple[float, float]] = []
  for lon, lat in sampled:
    if _metres(lat, lon, ego_lonlat[1], ego_lonlat[0]) < 15.0:
      continue
    if _metres(lat, lon, dest_lonlat[1], dest_lonlat[0]) < 15.0:
      continue
    vias.append((lon, lat))
  if len(vias) > interior_budget:
    # re-space the vias themselves
    vias = _sample_along(vias, interior_budget) if len(vias) >= 2 else vias[:interior_budget]
    if len(vias) > interior_budget:
      vias = vias[:interior_budget]

  return [ego_lonlat, *vias, dest_lonlat]


def waypoints_param(n_coords: int) -> str | None:
  """Silent via-waypoints: only the first and last coordinates create legs / arrive steps."""
  if n_coords < 2:
    return None
  if n_coords == 2:
    return None  # unconstrained two-point request; no waypoints param needed
  return f"0;{n_coords - 1}"


def bearings_param(bearing_deg: float | None, n_coords: int) -> str | None:
  """Bearing only on the origin; skip the rest (Mapbox `;` placeholders)."""
  if bearing_deg is None or n_coords < 1:
    return None
  head = f"{(bearing_deg + 360) % 360:.0f},90"
  return head + (";" * (n_coords - 1))


def xt_threshold_m(v_ego_ms: float | None = None, *, highway: bool | None = None) -> float:
  """Cross-track threshold: highway corridor is looser than urban/arterial."""
  if highway is True:
    return XT_HIGHWAY_M
  if highway is False:
    return XT_URBAN_M
  if v_ego_ms is not None and v_ego_ms >= HIGHWAY_SPEED_MS:
    return XT_HIGHWAY_M
  return XT_URBAN_M


def _point_to_polyline_m(lon: float, lat: float, poly_lonlat: list[tuple[float, float]]) -> float:
  """Minimum equirectangular distance from a point to a polyline [(lon, lat), ...]."""
  if not poly_lonlat:
    return float("inf")
  if len(poly_lonlat) == 1:
    return _metres(lat, lon, poly_lonlat[0][1], poly_lonlat[0][0])
  best = float("inf")
  for i in range(len(poly_lonlat) - 1):
    lon0, lat0 = poly_lonlat[i]
    lon1, lat1 = poly_lonlat[i + 1]
    # Project onto the segment in local meters around the segment start
    scale_e = 111320.0 * math.cos(math.radians((lat0 + lat1) / 2))
    scale_n = 111320.0
    ax = (lon - lon0) * scale_e
    ay = (lat - lat0) * scale_n
    bx = (lon1 - lon0) * scale_e
    by = (lat1 - lat0) * scale_n
    denom = bx * bx + by * by
    t = 0.0 if denom < 1e-6 else max(0.0, min(1.0, (ax * bx + ay * by) / denom))
    dx = ax - t * bx
    dy = ay - t * by
    best = min(best, math.hypot(dx, dy))
  return best


def trim_lonlat_ahead(points_lonlat: list[tuple[float, float]],
                      ego_lonlat: tuple[float, float]) -> list[tuple[float, float]]:
  """Keep matched/route points from nearest-to-ego through the end (drop already-driven)."""
  if not points_lonlat:
    return []
  if len(points_lonlat) == 1:
    return list(points_lonlat)
  start = _nearest_index(points_lonlat, ego_lonlat[0], ego_lonlat[1])
  ahead = points_lonlat[start:]
  # Need ≥2 points for segment distance; if ego is on the last vertex, keep a short tail
  return ahead if len(ahead) >= 2 else points_lonlat[max(0, len(points_lonlat) - 2):]


def max_cross_track_m(matched_lonlat: list[tuple[float, float]],
                     rivian_points_latlon: list[tuple[float, float]],
                     *, sample_stride: int = 1,
                     ego_lonlat: tuple[float, float] | None = None) -> float:
  """Worst-case meters of Mapbox-matched coords off the Rivian Google Maps polyline.

  `matched_lonlat` is [(lon, lat), ...] (navRoute / Directions geometry).
  `rivian_points_latlon` is [(lat, lon), ...] from decode_polyline.

  When `ego_lonlat` is set, only the ahead-of-ego portion of the matched route is
  scored — already-driven Mapbox divergence must not keep forcing rematches.
  """
  if not matched_lonlat or len(rivian_points_latlon) < MIN_POLYLINE_POINTS:
    return 0.0
  scored = trim_lonlat_ahead(matched_lonlat, ego_lonlat) if ego_lonlat is not None else matched_lonlat
  if not scored:
    return 0.0
  rivian = [(lon, lat) for lat, lon in rivian_points_latlon]
  stride = max(1, int(sample_stride))
  worst = 0.0
  for i in range(0, len(scored), stride):
    lon, lat = scored[i]
    worst = max(worst, _point_to_polyline_m(lon, lat, rivian))
  # Always include the last matched point
  lon, lat = scored[-1]
  worst = max(worst, _point_to_polyline_m(lon, lat, rivian))
  return worst


def ego_distance_to_rivian_m(ego_lonlat: tuple[float, float],
                             rivian_points_latlon: list[tuple[float, float]]) -> float:
  """Meters from ego (lon, lat) to the Rivian Google Maps polyline."""
  if len(rivian_points_latlon) < MIN_POLYLINE_POINTS:
    return float("inf")
  rivian = [(lon, lat) for lat, lon in rivian_points_latlon]
  return _point_to_polyline_m(ego_lonlat[0], ego_lonlat[1], rivian)


def find_divergence_index(matched_lonlat: list[tuple[float, float]],
                          rivian_points_latlon: list[tuple[float, float]],
                          threshold_m: float,
                          *, ego_lonlat: tuple[float, float] | None = None) -> int | None:
  """Index along the Rivian polyline nearest the first matched point past threshold_m."""
  if not matched_lonlat or len(rivian_points_latlon) < MIN_POLYLINE_POINTS:
    return None
  scored = trim_lonlat_ahead(matched_lonlat, ego_lonlat) if ego_lonlat is not None else matched_lonlat
  rivian = [(lon, lat) for lat, lon in rivian_points_latlon]
  for lon, lat in scored:
    if _point_to_polyline_m(lon, lat, rivian) > threshold_m:
      return _nearest_index(rivian, lon, lat)
  return None


def rematch_failed_to_improve(*, xt_after_m: float, xt_before_m: float | None,
                              v_ego_ms: float | None = None) -> bool:
  """True when a dense rematch still exceeds threshold and did not improve enough.

  Used to latch rematch suppression so Mapbox/Rivian persistent disagreement cannot
  thrash Directions every few seconds.
  """
  thresh = xt_threshold_m(v_ego_ms)
  if xt_after_m <= thresh:
    return False
  if xt_before_m is None:
    return True
  return (xt_before_m - xt_after_m) < REMATCH_IMPROVE_M


def route_deviation_needs_rematch(
  *,
  matched_lonlat: list[tuple[float, float]] | None,
  rivian_points_latlon: list[tuple[float, float]] | None,
  ego_lonlat: tuple[float, float] | None,
  v_ego_ms: float | None = None,
  previously_deviated: bool = False,
  rematch_stalled: bool = False,
) -> tuple[bool, float, int | None]:
  """Decide whether Mapbox-matched geometry has drifted off Rivian Google Maps.

  Returns (needs_rematch, cross_track_m, divergence_index).

  Cross-track is measured on the ahead-of-ego matched geometry only.

  Triggers when:
    - ahead matched route cross-track vs Rivian exceeds urban/highway threshold, or
    - we previously drifted and ego has returned onto the Rivian polyline
      (recovery rematch so Mapbox snaps back to Google Maps).

  When `rematch_stalled` is True (prior dense rematch did not improve), XT-based and
  recovery rematches are suppressed unless ego has left the Rivian corridor
  (`EGO_OFF_RIVIAN_M`) — then rematch is allowed again.

  Fail-safe: missing inputs → no rematch (caller keeps the current route).
  """
  if not matched_lonlat or not rivian_points_latlon or ego_lonlat is None:
    return False, 0.0, None
  if len(rivian_points_latlon) < MIN_POLYLINE_POINTS or len(matched_lonlat) < 2:
    return False, 0.0, None

  # Subsample long geometries so hot-path cost stays bounded (ahead portion only)
  ahead = trim_lonlat_ahead(matched_lonlat, ego_lonlat)
  stride = max(1, len(ahead) // 40)
  xt = max_cross_track_m(matched_lonlat, rivian_points_latlon, sample_stride=stride,
                         ego_lonlat=ego_lonlat)
  thresh = xt_threshold_m(v_ego_ms)
  div_idx = (
    find_divergence_index(matched_lonlat, rivian_points_latlon, thresh, ego_lonlat=ego_lonlat)
    if xt > thresh else None
  )

  ego_xt = ego_distance_to_rivian_m(ego_lonlat, rivian_points_latlon)

  if rematch_stalled:
    # Persistent Mapbox/Rivian disagreement: only rematch once ego actually leaves
    if ego_xt > EGO_OFF_RIVIAN_M:
      return True, xt, div_idx if div_idx is not None else _nearest_index(
        [(lon, lat) for lat, lon in rivian_points_latlon], ego_lonlat[0], ego_lonlat[1],
      )
    return False, xt, None

  if xt > thresh:
    return True, xt, div_idx

  if previously_deviated:
    if ego_xt <= EGO_ON_RIVIAN_M:
      # Ego back on Rivian corridor — rematch even if Mapbox still hugs the wrong road
      return True, xt, _nearest_index(
        [(lon, lat) for lat, lon in rivian_points_latlon], ego_lonlat[0], ego_lonlat[1],
      )
  return False, xt, None


def sample_dense_rematch_coordinates(
  points_latlon: list[tuple[float, float]],
  ego_lonlat: tuple[float, float],
  dest_lonlat: tuple[float, float],
  divergence_index: int | None = None,
  max_coords: int = DIRECTIONS_MAX_COORDS,
  dense_radius_m: float = DENSE_REMATCH_RADIUS_M,
) -> list[tuple[float, float]]:
  """Like sample_constrained_coordinates, but packs more vias near a divergence.

  Still respects Mapbox's coordinate cap. When divergence_index is unknown,
  falls back to even sampling (same as the normal constrained match).
  """
  max_coords = max(2, min(max_coords, DIRECTIONS_MAX_COORDS))
  if divergence_index is None or len(points_latlon) < MIN_POLYLINE_POINTS:
    return sample_constrained_coordinates(points_latlon, ego_lonlat, dest_lonlat, max_coords=max_coords)

  points = [(lon, lat) for lat, lon in points_latlon]
  start = _nearest_index(points, ego_lonlat[0], ego_lonlat[1])
  end = max(start, _nearest_index(points, dest_lonlat[0], dest_lonlat[1]))
  ahead = points[start:end + 1]
  if len(ahead) < 2:
    return sample_constrained_coordinates(points_latlon, ego_lonlat, dest_lonlat, max_coords=max_coords)

  # Map divergence into the trimmed ahead window
  div_global = max(start, min(end, divergence_index))
  div_local = div_global - start
  along = _path_distances(ahead)
  total = along[-1]
  div_along = along[min(div_local, len(along) - 1)]

  interior_budget = max_coords - 2
  if interior_budget <= 0 or total <= 0:
    return [ego_lonlat, dest_lonlat]

  dense_budget = max(2, int(round(interior_budget * DENSE_REMATCH_FRACTION)))
  sparse_budget = max(0, interior_budget - dense_budget)

  # Dense window centered on the divergence along-path position
  lo = max(0.0, div_along - dense_radius_m)
  hi = min(total, div_along + dense_radius_m)
  dense_pts = [ahead[i] for i in range(len(ahead)) if lo <= along[i] <= hi]
  if len(dense_pts) < 2:
    dense_pts = ahead[max(0, div_local - 2):min(len(ahead), div_local + 3)]

  dense_vias = _sample_along(dense_pts, min(len(dense_pts), max(2, dense_budget))) if dense_pts else []
  # Sparse samples on the rest of the ahead stretch so the whole leg still constrains
  sparse_pts = [ahead[i] for i in range(len(ahead)) if along[i] < lo - 1.0 or along[i] > hi + 1.0]
  sparse_vias = _sample_along(sparse_pts, min(len(sparse_pts), max(2, sparse_budget))) if sparse_pts and sparse_budget >= 2 else sparse_pts[:sparse_budget]

  # Merge in path order, drop near ego/dest
  combined = sorted({*dense_vias, *sparse_vias}, key=lambda p: _nearest_index(ahead, p[0], p[1]))
  vias: list[tuple[float, float]] = []
  for lon, lat in combined:
    if _metres(lat, lon, ego_lonlat[1], ego_lonlat[0]) < 15.0:
      continue
    if _metres(lat, lon, dest_lonlat[1], dest_lonlat[0]) < 15.0:
      continue
    vias.append((lon, lat))
  if len(vias) > interior_budget:
    vias = _sample_along(vias, interior_budget) if len(vias) >= 2 else vias[:interior_budget]

  return [ego_lonlat, *vias, dest_lonlat]
