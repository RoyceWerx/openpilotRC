"""Navigate in the opview app: destinations written to Params for navd, and read back for the app.

This is the only thing the app may change on the comma, so it is checked here and nothing else
from the app is written.

Contracts:
  Legacy channel:  {"type":"navDestination","data":{"latitude","longitude"} | null}
  RiViewRC intake: {"type":"setNavDestination","lat","lon","name","address"?,"waypoints"?}
                   or clear with null / missing lat+lon

Params schemas (what navd / openpilot expect):
  NavDestination: {"latitude": float, "longitude": float, "place_name"?: str}
  NavDestinationWaypoints: [[lon, lat], ...]  # Mapbox via coords; empty / absent = none
"""
from __future__ import annotations

import math
from typing import Any

# Hard bounds for destination / waypoint lists from the app
MAX_NAME_LEN = 200
MAX_ADDRESS_LEN = 400
MAX_WAYPOINTS = 20
_MISSING = object()


def _finite_number(v: Any) -> float | None:
  if isinstance(v, bool) or not isinstance(v, (int, float)):
    return None
  f = float(v)
  return f if math.isfinite(f) else None


def _valid_lat_lon(lat: float, lon: float) -> bool:
  return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def _safe_str(v: Any, *, max_len: int) -> str | None:
  """Return a trimmed non-empty string, or None. Rejects non-strings / oversized."""
  if v is None:
    return None
  if not isinstance(v, str):
    return None
  s = v.strip()
  if not s:
    return None
  if len(s) > max_len:
    return s[:max_len]
  return s


def nav_destination(params: Any) -> dict[str, float] | None:
  dest = params.get("NavDestination")
  if not isinstance(dest, dict):
    return None
  try:
    return {"latitude": float(dest["latitude"]), "longitude": float(dest["longitude"])}
  except (KeyError, TypeError, ValueError):
    return None


def nav_destination_waypoints(params: Any) -> list[list[float]] | None:
  """Return [[lon, lat], ...] or None when absent / empty / malformed."""
  raw = params.get("NavDestinationWaypoints")
  if raw is None:
    return None
  if isinstance(raw, str):
    # Older forks sometimes stored a JSON string; Params JSON type returns a list.
    return None
  if not isinstance(raw, list) or not raw:
    return None
  out: list[list[float]] = []
  for item in raw:
    if not isinstance(item, (list, tuple)) or len(item) < 2:
      return None
    lon, lat = _finite_number(item[0]), _finite_number(item[1])
    if lon is None or lat is None or not _valid_lat_lon(lat, lon):
      return None
    out.append([float(lon), float(lat)])
  return out


def set_nav_destination(params: Any, data: Any) -> str | None:
  # Legacy opview path: data is {latitude, longitude}, or None to clear.
  # Returns None when done, else why not.
  if data is None:
    params.remove("NavDestination")
    params.remove("NavDestinationWaypoints")
    return None
  if not isinstance(data, dict):
    return "not a destination"
  lat, lon = data.get("latitude"), data.get("longitude")
  if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (lat, lon)):
    return "latitude and longitude must be numbers"
  if not (-90 <= lat <= 90 and -180 <= lon <= 180):
    return "latitude or longitude out of range"
  params.put("NavDestination", {"latitude": float(lat), "longitude": float(lon)}, block=True)
  # Legacy path never sets vias; drop any leftover so Mapbox doesn't reuse them.
  params.remove("NavDestinationWaypoints")
  return None


def _parse_waypoint(item: Any) -> list[float] | str:
  """Return [lon, lat] for Params, or an error string."""
  if not isinstance(item, dict):
    return "waypoint must be an object"
  lat = _finite_number(item.get("lat"))
  lon = _finite_number(item.get("lon"))
  if lat is None or lon is None:
    return "waypoint lat and lon must be finite numbers"
  if not _valid_lat_lon(lat, lon):
    return "waypoint latitude or longitude out of range"
  # name is accepted but not stored in the classic [[lon, lat]] Params schema
  if "name" in item and item["name"] is not None and not isinstance(item["name"], str):
    return "waypoint name must be a string"
  return [float(lon), float(lat)]


def set_nav_destination_message(params: Any, payload: Any) -> str | None:
  """Handle RiViewRC `setNavDestination` JSON.

  Accepts the full message dict (with `type`) or a body without `type`.
  Clear when payload is None, or lat/lon are both absent/null.

  Writes:
    NavDestination = {latitude, longitude, place_name?}
    NavDestinationWaypoints = [[lon, lat], ...]  (removed when empty)
  """
  if payload is None:
    params.remove("NavDestination")
    params.remove("NavDestinationWaypoints")
    return None
  if not isinstance(payload, dict):
    return "not a destination"

  # Allow nested `data` (legacy shape) or flat RiViewRC fields
  body = payload.get("data") if isinstance(payload.get("data"), dict) else payload

  # Explicit clear: null payload fields, clear=true, or both coords explicitly null
  if body.get("clear") is True:
    params.remove("NavDestination")
    params.remove("NavDestinationWaypoints")
    return None
  lat_raw = body["lat"] if "lat" in body else body.get("latitude", _MISSING)
  lon_raw = body["lon"] if "lon" in body else body.get("longitude", _MISSING)
  if lat_raw is None and lon_raw is None:
    params.remove("NavDestination")
    params.remove("NavDestinationWaypoints")
    return None
  if lat_raw is _MISSING or lon_raw is _MISSING:
    return "lat and lon are required"

  # Prefer RiViewRC lat/lon; fall back to latitude/longitude
  lat = _finite_number(lat_raw)
  lon = _finite_number(lon_raw)
  if lat is None or lon is None:
    return "lat and lon must be finite numbers"
  if not _valid_lat_lon(lat, lon):
    return "latitude or longitude out of range"

  name = _safe_str(body.get("name"), max_len=MAX_NAME_LEN)
  if body.get("name") is not None and not isinstance(body.get("name"), str):
    return "name must be a string"
  if name is None:
    return "name is required"

  if "address" in body and body["address"] is not None and not isinstance(body["address"], str):
    return "address must be a string"
  address = _safe_str(body.get("address"), max_len=MAX_ADDRESS_LEN)

  waypoints_raw = body.get("waypoints")
  waypoints: list[list[float]] = []
  if waypoints_raw is not None:
    if not isinstance(waypoints_raw, list):
      return "waypoints must be a list"
    if len(waypoints_raw) > MAX_WAYPOINTS:
      return f"too many waypoints (max {MAX_WAYPOINTS})"
    for item in waypoints_raw:
      parsed = _parse_waypoint(item)
      if isinstance(parsed, str):
        return parsed
      waypoints.append(parsed)

  dest: dict[str, Any] = {"latitude": float(lat), "longitude": float(lon)}
  # place_name is the classic openpilot HUD label; prefer name, append address when useful
  place = name
  if address and address != name:
    place = f"{name}, {address}" if name else address
  if place:
    dest["place_name"] = place

  params.put("NavDestination", dest, block=True)
  if waypoints:
    params.put("NavDestinationWaypoints", waypoints, block=True)
  else:
    params.remove("NavDestinationWaypoints")
  return None
