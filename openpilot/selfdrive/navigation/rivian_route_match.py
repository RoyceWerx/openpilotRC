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

from openpilot.selfdrive.navigation.rivian_vehicle import decode_polyline

# Written by DestinationWriter (rivian_bridge); read by navd. RAM-only, like rivian_live.json.
NAV_ROUTE_FILE = os.environ.get("RIVIAN_NAV_ROUTE_FILE", "/dev/shm/rivian_nav_route.json")

DIRECTIONS_MAX_COORDS = 25  # Mapbox Directions limit (driving-traffic)
HANDOFF_MAX_AGE_S = 300.0   # without a fresh trip_info write, treat the handoff as stale
DEST_MATCH_M = 75.0         # NavDestination must land near the handoff stop
MIN_POLYLINE_POINTS = 2

ROUTE_SOURCE_RIVIAN = "rivian_google_maps"
ROUTE_SOURCE_FALLBACK = "mapbox_fallback"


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
                            route_source: str | None = None) -> dict[str, Any]:
  """Atomic write of the Rivian → navd handoff. Never logs coordinates."""
  payload: dict[str, Any] = {
    "v": 1,
    "polyline": polyline,
    "hash": polyline_hash(polyline),
    "destination": {"latitude": float(destination["latitude"]), "longitude": float(destination["longitude"])},
    "tripId": trip_id,
    "updated_at": float(updated_at) if updated_at is not None else 0.0,
    "source": "rivian_bridge",
  }
  if route_source is not None:
    payload["routeSource"] = route_source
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
