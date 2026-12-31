import gzip
import json
import re
import struct
import tempfile
import threading
import time
import unittest
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.navigation import navd
from openpilot.selfdrive.navigation.mapsd import MapsD
from openpilot.selfdrive.navigation import rivian_route_match as rivian_rm
from openpilot.selfdrive.navigation.navd import (
  POLYLINE_REROUTE_HOLD, REROUTE_COUNTER_MIN, ROUTE_RESEND_PERIOD, RouteEngine,
  WAYPOINT_ARRIVAL_M, banner_lanes, haversine_m, intersection_lanes, lane_direction,
  set_banner, upcoming_maneuvers, validate_via_waypoint,
)
from openpilot.selfdrive.navigation.pmtiles import PMTiles, decode_directory, tile_id
from openpilot.selfdrive.navigation.renderer import MAJOR, MEDIUM, MINOR, SIZE, STREET, TRACK, MapRenderer, draw_segments, mercator, project, stroke_widths
from openpilot.selfdrive.navigation.route import RouteTracker
from openpilot.selfdrive.navigation.tiles import RemoteTiles
from openpilot.selfdrive.navigation.vector_tile import decode_lines, decode_roads

METER = 1 / 111319.49079327358  # degrees of latitude


def draw_line(image, points, intensity, width, **kwargs):
  draw_segments(image, points[:-1], points[1:], width / 2, intensity, **kwargs)


def varint(value):
  output = bytearray()
  while value > 127:
    output.append((value & 127) | 128)
    value >>= 7
  output.append(value)
  return bytes(output)


def field(number, value):
  if isinstance(value, bytes):
    return varint(number << 3 | 2) + varint(len(value)) + value
  return varint(number << 3) + varint(value)


def road_tile(crossing=None):
  # One vertical line, from (2048, 0) to (2048, 4096), and one non-road layer. With crossing='bridge' or 'tunnel',
  # a horizontal line from (1024, 2048) to (3072, 2048) at that level.
  geometry = b''.join(varint(v) for v in [9, 4096, 0, 10, 0, 8192])
  feature = field(2, b'\x00\x00') + field(3, 2) + field(4, geometry)
  roads = field(15, 2) + field(1, b'roads') + field(2, feature)
  if crossing is not None:
    geometry = b''.join(varint(v) for v in [9, 2048, 4096, 10, 4096, 0])
    roads += field(2, field(2, b'\x00\x00\x01\x01') + field(3, 2) + field(4, geometry))
  roads += field(3, b'kind') + field(3, f'is_{crossing}'.encode()) + field(4, field(1, b'minor_road')) + field(4, field(7, 1)) + field(5, 4096)
  return field(3, field(1, b'buildings')) + field(3, roads)


def make_archive(payload=None, leaf=False, run=1, max_zoom=0):
  """A PMTiles archive with one zoom-zero tile, in the root directory or in a leaf directory."""
  tile = gzip.compress(road_tile() if payload is None else payload)
  directory = gzip.compress(varint(1) + varint(0) + varint(run) + varint(len(tile)) + varint(1))
  child = directory if leaf else b''
  root = gzip.compress(varint(1) + varint(0) + varint(0) + varint(len(child)) + varint(1)) if leaf else directory
  metadata = gzip.compress(b'{"vector_layers":[{"id":"roads"}]}')
  header = bytearray(127)
  header[:8] = b'PMTiles\x03'
  offsets = [127, 127 + len(root), 127 + len(root) + len(metadata), 127 + len(root) + len(metadata) + len(child)]
  struct.pack_into('<11Q', header, 8, offsets[0], len(root), offsets[1], len(metadata), offsets[2], len(child), offsets[3], len(tile), 1, 1, 1)
  header[96:102] = bytes([1, 2, 2, 1, 0, max_zoom])
  return bytes(header + root + metadata + child + tile)


@contextmanager
def local_archive(data):
  """A PMTiles reader over in-memory bytes, bypassing the tile server."""
  source = MagicMock(size=len(data))
  source.read.side_effect = lambda offset, length: data[offset:offset + length]
  with closing(PMTiles(source)) as archive:
    yield archive


def mapbox_response(steps):
  response = MagicMock(status_code=200)
  response.json.return_value = {'routes': [{'legs': [{'steps': steps}]}]}
  return response


def route_engine(sm, pm, values, rivian_route_file=''):
  params = MagicMock()
  params.get.side_effect = values.get
  params.remove.side_effect = lambda key: values.pop(key, None)
  params.put.side_effect = lambda key, value, block=True: values.__setitem__(key, value)
  with patch('openpilot.selfdrive.navigation.navd.Api') as api:
    api.return_value.get_token.return_value = 'test-token'
    # Empty rivian_route_file disables handoff reads (no leftover /dev/shm file)
    return RouteEngine(sm, pm, params=params, rivian_route_file=rivian_route_file)


class RangeServer(ThreadingHTTPServer):
  archive: bytes
  etag: str
  ignore_range: bool
  requests: list[dict[str, str]]


class RangeHandler(BaseHTTPRequestHandler):
  def do_GET(self):
    assert isinstance(self.server, RangeServer)
    self.server.requests.append(dict(self.headers))
    if self.headers.get('If-Match', self.server.etag) != self.server.etag:
      self.send_error(412)
      return
    if self.server.ignore_range:
      self.send_response(200)
      self.end_headers()
      return
    m = re.fullmatch(r'bytes=(\d+)-(\d+)', self.headers['Range'])
    assert m is not None
    offset, end = map(int, m.groups())
    data = self.server.archive[offset:end + 1]
    self.send_response(206)
    self.send_header('Content-Range', f'bytes {offset}-{end}/{len(self.server.archive)}')
    self.send_header('Content-Length', str(len(data)))
    self.send_header('ETag', self.server.etag)
    self.end_headers()
    self.wfile.write(data)

  def log_message(self, format: str, *args: object) -> None:  # noqa: A002  # stdlib override
    pass


class TileServerCase(unittest.TestCase):
  """Serves a leaf-directory archive over HTTP range requests, with the comma API and tile cache stubbed."""

  def setUp(self):
    self.directory = tempfile.TemporaryDirectory()
    self.addCleanup(self.directory.cleanup)
    self.cache = Path(self.directory.name) / 'navigation' / 'tiles'
    self.server = RangeServer(('127.0.0.1', 0), RangeHandler)
    self.server.archive = make_archive(leaf=True)
    self.server.etag = '"test-version"'
    self.server.ignore_range = False
    self.server.requests = []
    threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True).start()
    self.addCleanup(self.server.server_close)
    self.addCleanup(self.server.shutdown)
    self.api = MagicMock(dongle_id='test-dongle')
    self.api.get_token.return_value = 'device-token'
    self.url = f'http://127.0.0.1:{self.server.server_port}/planet.pmtiles?sig=secret'
    self.api.get.return_value.json.return_value = {'url': self.url, 'expires': time.time() + 86400}  # noqa: TID251
    for name, value in [('Api', MagicMock(return_value=self.api)), ('Params', MagicMock()), ('PC', True)]:
      self.enterContext(patch(f'openpilot.selfdrive.navigation.tiles.{name}', value))
    self.enterContext(patch('openpilot.selfdrive.navigation.tiles.Paths.comma_home', return_value=self.directory.name))


class TestEndToEnd(TileServerCase):
  def test_navd_to_map_frames(self):
    """navd routes a destination over messaging; mapsd fetches tiles over HTTP and renders map frames."""
    destination = {'latitude': 0.01, 'longitude': 0}
    self.enterContext(patch('requests.get', return_value=mapbox_response([
      {'geometry': {'coordinates': [[0, -0.01], [0, 0.01]]}, 'distance': 2224, 'duration': 100, 'bannerInstructions': []}])))
    with OpenpilotPrefix():
      pm = messaging.PubMaster(['navInstruction', 'navRoute', 'gpsLocationExternal'])
      sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'navRoute'])
      values = {'NavDestination': dict(destination)}
      navd = route_engine(messaging.SubMaster(['gpsLocation', 'gpsLocationExternal']), pm, values)
      mapsd = MapsD()
      self.addCleanup(mapsd.close)

      def frame(fix=True):
        gps = messaging.new_message('gpsLocationExternal', valid=True)
        gps.gpsLocationExternal.hasFix = fix
        pm.send('gpsLocationExternal', gps)
        navd.update()
        sm.update(0)
        return mapsd.update(sm)

      image, timestamp = frame()
      # The route is centered over the white road, with the ego arrow three quarters down.
      self.assertEqual((image[128, 128], image[128, 131], image[188, 128], image[195, 128]), (128, 255, 255, 0))
      self.assertEqual(timestamp, sm.logMonoTime['gpsLocationExternal'])
      fetched = len(self.server.requests)
      tracker = mapsd.tracker
      navd.send_route()  # the same route again, as a restarted mapsd would get it
      frame()
      self.assertIs(mapsd.tracker, tracker)  # progress along it is kept
      values.pop('NavDestination')
      self.assertFalse(frame()[0].any())  # black without a route
      values['NavDestination'] = dict(destination)
      self.assertEqual(frame()[0][128, 128], 128)
      self.assertEqual(len(self.server.requests), fetched)  # the second route is served from the cache
      image, timestamp = frame(fix=False)
      self.assertFalse(image.any() or timestamp)  # black, not stale, without a fix
      self.api.get.assert_called_once()
      self.assertTrue(all('Range' in headers for headers in self.server.requests))
      self.assertTrue(all(headers['If-Match'] == self.server.etag for headers in self.server.requests[1:]))
      self.assertTrue(all(b'secret' not in p.read_bytes() for p in self.cache.iterdir()))
      # The archive is replaced on the server and the cache evicted: the next fetch fails, the map goes black,
      # and after a delay a fresh reader starts over on the new version.
      self.server.etag = '"new-version"'
      for cached in self.cache.iterdir():
        cached.unlink()
      values.pop('NavDestination')
      frame()
      values['NavDestination'] = dict(destination)
      image, timestamp = frame()
      self.assertFalse(image.any() or timestamp)
      fetched = len(self.server.requests)
      self.assertFalse(frame()[1])  # not retried yet
      self.assertEqual(len(self.server.requests), fetched)
      mapsd.retry_at = 0
      self.assertEqual(frame()[0][128, 128], 128)
      self.assertEqual((self.cache / 'version').read_text().split()[0], '"new-version"')


class TestRemoteTiles(TileServerCase):
  def test_shared_cache_and_refresh(self):
    with closing(PMTiles(RemoteTiles())) as archive:
      archive.source.expires = 0  # the signed URL is refreshed before the next fetch
      self.assertEqual(archive.get(0, 0, 0), road_tile())
      self.assertEqual(archive.get(0, 0, 0), road_tile())
      self.assertEqual(self.api.get.call_count, 2)
    count = len(self.server.requests)
    with closing(PMTiles(RemoteTiles())) as archive:
      self.assertEqual(archive.get(0, 0, 0), road_tile())
    # A second reader revalidates only the header; directories and tiles are shared on disk.
    self.assertEqual(len(self.server.requests), count + 1)
    with patch('openpilot.selfdrive.navigation.tiles.CACHE_LIMIT', 1), closing(RemoteTiles()) as source:
      source.read(1, 2)  # an uncached range is downloaded, then the cache is trimmed to the limit
    self.assertEqual([p.name for p in self.cache.iterdir()], ['version'])

  def test_prefetch_merges_nearby_ranges(self):
    with patch('openpilot.selfdrive.navigation.tiles.MERGE_GAP', 16), closing(RemoteTiles()) as source:
      count = len(self.server.requests)
      source.prefetch([(20, 10), (0, 10), (60, 10), (20, 10)])
      self.assertEqual(len(self.server.requests), count + 2)  # 0-29 in one request, 60-69 in another
      self.assertEqual(self.server.requests[-2]['Range'], 'bytes=0-29')
      for offset in (0, 20, 60):
        self.assertEqual(source.read(offset, 10), self.server.archive[offset:offset + 10])
      self.assertEqual(len(self.server.requests), count + 2)

  def test_failures(self):
    with closing(PMTiles(RemoteTiles())) as archive:
      self.server.etag = '"new-version"'
      with self.assertRaisesRegex(OSError, '412'):  # the archive changed under an open reader
        archive.get(0, 0, 0)
    with closing(PMTiles(RemoteTiles())) as archive:  # a new reader starts over on the new version
      self.assertEqual(archive.get(0, 0, 0), road_tile())
    self.server.ignore_range = True
    with self.assertRaisesRegex(OSError, '200'):
      RemoteTiles()
    self.api.get.return_value.raise_for_status.side_effect = requests.HTTPError(self.url)
    with self.assertRaisesRegex(OSError, '^Unable to fetch map tiles$'):  # the signed URL stays out of the error
      RemoteTiles()


class TestRouteEngine(unittest.TestCase):
  def setUp(self):
    self.pm = MagicMock()
    self.values = {'NavDestination': {'latitude': 0, 'longitude': 0.002}, 'LanguageSetting': 'main_en'}
    self.sm = MagicMock()
    self.sm.valid = dict.fromkeys(('gpsLocation', 'gpsLocationExternal'), True)
    self.sm.logMonoTime = dict.fromkeys(self.sm.valid, time.monotonic_ns())
    self.sm.recv_time = dict.fromkeys(self.sm.valid, time.monotonic())
    self.sm.__getitem__.return_value = SimpleNamespace(hasFix=True, latitude=0, longitude=0, bearingDeg=90)
    self.engine = route_engine(self.sm, self.pm, self.values)
    self.engine.last_position, self.engine.last_bearing = (0, 0), 90
    distance = 111.195  # Mapbox's length of 0.001 degrees at the equator
    self.response = mapbox_response([
      {'geometry': {'coordinates': [[0, 0], [0.0005, 0], [0.001, 0]]}, 'distance': distance, 'duration': 10,
       'bannerInstructions': [{'distanceAlongGeometry': 100, 'primary': {'text': 'Turn right', 'type': 'turn', 'modifier': 'right'}}]},
      {'geometry': {'coordinates': [[0.001, 0], [0.002, 0]]}, 'distance': distance, 'duration': 10, 'bannerInstructions': []},
    ])

  def last_message(self, service):
    return next(call.args[1] for call in reversed(self.pm.send.call_args_list) if call.args[0] == service)

  def load_route(self):
    with patch('requests.get', return_value=self.response) as get:
      self.engine.calculate_route((0.002, 0))
    self.engine.send_route()
    return get

  def test_request_and_instruction(self):
    get = self.load_route()
    self.assertEqual(get.call_args.args[0], 'https://api.commadotai.com/v1/nav/directions/v5/mapbox/driving-traffic/0,0;0.002,0')
    options = get.call_args.kwargs['params']
    self.assertEqual((options['access_token'], options['bearings'], options['language']), ('test-token', '90,90;', 'en'))
    self.assertEqual(len(self.last_message('navRoute').navRoute.coordinates), 5)
    self.engine.send_instruction()
    message = self.last_message('navInstruction')
    self.assertTrue(message.valid)
    instruction = message.navInstruction.to_dict()
    self.assertEqual((instruction['maneuverPrimaryText'], instruction['maneuverModifier'], instruction['timeRemaining']), ('Turn right', 'right', 20))
    # allManeuvers populated from route step banners (current turn ahead)
    self.assertGreaterEqual(len(instruction.get('allManeuvers') or []), 1)
    self.assertEqual(instruction['allManeuvers'][0]['type'], 'turn')
    self.assertEqual(instruction['allManeuvers'][0]['modifier'], 'right')
    self.engine.last_position = (0.0007, 0)  # on the step's second segment
    self.engine.send_instruction()
    self.assertAlmostEqual(self.last_message('navInstruction').navInstruction.timeRemaining, 13, delta=0.05)
    self.engine.last_position = (0.001, 0)  # at the maneuver
    self.engine.send_instruction()
    self.assertAlmostEqual(self.last_message('navInstruction').navInstruction.maneuverDistance, 0, delta=0.01)

  def test_all_maneuvers_chained_exit_then_turn(self):
    """Upcoming steps with banners fill allManeuvers for chained off-ramp → turn."""
    distance = 111.195
    self.response = mapbox_response([
      {'geometry': {'coordinates': [[0, 0], [0.001, 0]]}, 'distance': distance, 'duration': 10,
       'bannerInstructions': [{'distanceAlongGeometry': 100, 'primary': {'text': 'Exit', 'type': 'off ramp', 'modifier': 'right'}}]},
      {'geometry': {'coordinates': [[0.001, 0], [0.0015, 0]]}, 'distance': 70.0, 'duration': 8,
       'bannerInstructions': [{'distanceAlongGeometry': 70, 'primary': {'text': 'Turn right', 'type': 'turn', 'modifier': 'right'}}]},
      {'geometry': {'coordinates': [[0.0015, 0], [0.002, 0]]}, 'distance': distance, 'duration': 10,
       'bannerInstructions': []},
    ])
    self.load_route()
    self.engine.send_instruction()
    maneuvers = list(self.last_message('navInstruction').navInstruction.allManeuvers)
    self.assertEqual(len(maneuvers), 2)
    self.assertEqual((maneuvers[0].type, maneuvers[0].modifier), ('off ramp', 'right'))
    self.assertEqual((maneuvers[1].type, maneuvers[1].modifier), ('turn', 'right'))
    # Follow-up turn absolute distance ≈ current + next step length
    self.assertAlmostEqual(maneuvers[1].distance - maneuvers[0].distance, 70.0, delta=0.5)
    # Helper unit: same shape as navd output
    built = upcoming_maneuvers(self.engine.route, 0, 0.0, distance)
    self.assertEqual(len(built), 2)
    self.assertEqual(built[0]['type'], 'off ramp')

  def test_banner_selection(self):
    banners = [{'distanceAlongGeometry': 100, 'primary': {'text': 'Turn right', 'type': 'turn', 'modifier': 'right'}},
               {'distanceAlongGeometry': 50, 'primary': {'text': 'Turn right'}, 'secondary': {'text': 'onto Main St'}}]
    # The last banner still ahead of the ego, else the first: 120 m, 70 m and 30 m from the maneuver.
    for distance, expected in [(120, ('Turn right', '', False)), (70, ('Turn right', '', True)), (30, ('Turn right', 'onto Main St', True))]:
      instruction = messaging.new_message('navInstruction').navInstruction
      set_banner(instruction, banners, distance)
      self.assertEqual((instruction.maneuverPrimaryText, instruction.maneuverSecondaryText, instruction.showFull), expected)

  def test_final_arrive_step_does_not_replay_previous_turn(self):
    """Empty last-step bannerInstructions must leave maneuverType/modifier empty."""
    self.load_route()
    # Advance past the first maneuver onto the final arrive step (empty banners)
    self.engine.last_position = (0.0012, 0)
    self.engine.send_instruction()
    self.assertEqual(self.engine.step_idx, 1)
    self.engine.send_instruction()
    instruction = self.last_message('navInstruction').navInstruction.to_dict()
    self.assertEqual(instruction.get('maneuverType') or '', '')
    self.assertEqual(instruction.get('maneuverModifier') or '', '')
    self.assertEqual(instruction.get('maneuverPrimaryText') or '', '')

  def test_lanes(self):
    # Mapbox's lane guidance, as a sub-banner: four lanes, the right two take the exit
    sub = {'text': '', 'components': [
      {'type': 'lane', 'text': '', 'active': False, 'directions': ['straight']},
      {'type': 'lane', 'text': '', 'active': False, 'directions': ['straight']},
      {'type': 'lane', 'text': '', 'active': True, 'directions': ['straight', 'slight right'], 'active_direction': 'slight right'},
      {'type': 'lane', 'text': '', 'active': True, 'directions': ['slight right'], 'active_direction': 'slight right'},
      {'type': 'delimiter', 'text': '/'},
    ]}
    banners = [{'distanceAlongGeometry': 800, 'primary': {'text': 'Exit 412', 'type': 'off ramp', 'modifier': 'slight right'}},
               {'distanceAlongGeometry': 400, 'primary': {'text': 'Exit 412', 'type': 'off ramp', 'modifier': 'slight right'}, 'sub': sub}]
    instruction = messaging.new_message('navInstruction').navInstruction
    set_banner(instruction, banners, 600)  # the first banner has no lanes
    self.assertEqual(len(instruction.lanes), 0)
    instruction = messaging.new_message('navInstruction').navInstruction
    set_banner(instruction, banners, 300)
    lanes = [(lane.active, [str(d) for d in lane.directions], str(lane.activeDirection)) for lane in instruction.lanes]
    self.assertEqual(lanes, [(False, ['straight'], 'none'), (False, ['straight'], 'none'),
                             (True, ['straight', 'slightRight'], 'slightRight'), (True, ['slightRight'], 'slightRight')])
    self.assertEqual([lane_direction(d) for d in ['sharp left', 'left', 'slight left', 'uturn', 'right', 'sharp right', 'none']],
                     ['left', 'left', 'slightLeft', 'none', 'right', 'right', 'none'])
    self.assertEqual(banner_lanes({'primary': {}}), [])

  def test_intersection_lanes_fallback(self):
    """When banner has no sub-lanes, populate from Mapbox step.intersections[].lanes."""
    step = {
      'bannerInstructions': [
        {'distanceAlongGeometry': 300, 'primary': {'text': 'Turn left', 'type': 'turn', 'modifier': 'left'}},
      ],
      'intersections': [
        {'location': [0, 0]},  # no lanes
        {'location': [0.001, 0], 'lanes': [
          {'indications': ['left'], 'valid': True, 'valid_indication': 'left'},
          {'indications': ['straight'], 'valid': False},
          {'indications': ['straight', 'right'], 'valid': False},
        ]},
      ],
    }
    self.assertEqual(len(intersection_lanes(step)), 3)
    instruction = messaging.new_message('navInstruction').navInstruction
    set_banner(instruction, step['bannerInstructions'], 200, step=step)
    lanes = [(lane.active, [str(d) for d in lane.directions], str(lane.activeDirection)) for lane in instruction.lanes]
    self.assertEqual(lanes[0], (True, ['left'], 'left'))
    self.assertEqual(lanes[1], (False, ['straight'], 'none'))
    self.assertEqual(len(lanes), 3)
    # Banner sub-lanes still win when present
    sub = {'text': '', 'components': [
      {'type': 'lane', 'text': '', 'active': True, 'directions': ['right'], 'active_direction': 'right'},
      {'type': 'lane', 'text': '', 'active': False, 'directions': ['straight']},
    ]}
    banners = [{'distanceAlongGeometry': 300, 'primary': {'text': 'Turn right', 'type': 'turn', 'modifier': 'right'}, 'sub': sub}]
    instruction = messaging.new_message('navInstruction').navInstruction
    set_banner(instruction, banners, 200, step=step)
    self.assertEqual(len(instruction.lanes), 2)
    self.assertTrue(instruction.lanes[0].active)

  def test_route_sent_on_change_and_periodically(self):
    sent = lambda: sum(call.args[0] == 'navRoute' for call in self.pm.send.call_args_list)  # noqa: E731
    self.sm.frame = 1
    with patch('requests.get', return_value=self.response):
      self.engine.update()  # the route to a new destination is sent once
      self.engine.update()
    self.assertEqual(sent(), 1)
    self.sm.frame = ROUTE_RESEND_PERIOD  # and again periodically, for a mapsd that started after it
    self.engine.update()
    self.assertEqual(sent(), 2)

  def test_maneuvers_and_rerouting(self):
    self.load_route()
    self.engine.last_position = (0, 0.001)  # 111 m off route: reroute after a few consecutive misses
    for _ in range(REROUTE_COUNTER_MIN):
      self.assertFalse(self.engine.should_recompute())
    self.assertTrue(self.engine.should_recompute())
    with patch('requests.get') as get:
      self.engine.recompute_route(gps_ok=False)  # but not while the GPS drifts in a tunnel
      get.assert_not_called()
    with patch('requests.get', return_value=self.response) as get:
      self.engine.recompute_route(gps_ok=True)
      self.engine.reroute_counter = REROUTE_COUNTER_MIN  # still off route, but an immediate second recompute is held back
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 1)
    self.engine.last_position = (0.0012, 0)  # past the first maneuver
    self.engine.send_instruction()
    self.assertEqual(self.engine.step_idx, 1)
    self.engine.last_position = (0.00215, 0)  # 17 m past the destination: arrived, but the route is kept nearby
    self.engine.send_instruction()
    self.assertIsNotNone(self.engine.route)
    self.engine.last_position = (0.0024, 0)  # driving away from the destination
    self.engine.send_instruction()
    self.assertIsNone(self.engine.route)
    self.assertNotIn('NavDestination', self.values)

  def test_failed_request_clears_route(self):
    self.load_route()
    self.response.raise_for_status.side_effect = requests.HTTPError('test failure')
    self.load_route()
    self.assertIsNone(self.engine.route)
    self.assertEqual(len(self.last_message('navRoute').navRoute.coordinates), 0)
    self.engine.send_instruction()
    self.assertFalse(self.last_message('navInstruction').valid)

  def test_gps_source(self):
    # Start near the first fix so the teleport gate does not hold a continent-scale jump
    self.engine.last_position, self.engine.last_bearing = (1.0, 1.0), 180
    fixes = {
      'gpsLocation': SimpleNamespace(
        hasFix=True, latitude=1.0001, longitude=1.0001, bearingDeg=180,
        horizontalAccuracy=5.0, speed=10.0,
      ),
      'gpsLocationExternal': SimpleNamespace(
        hasFix=True, latitude=1.0002, longitude=1.0002, bearingDeg=0,
        horizontalAccuracy=5.0, speed=10.0,
      ),
    }
    self.sm.__getitem__.side_effect = fixes.get
    self.sm.logMonoTime = {'gpsLocation': 2, 'gpsLocationExternal': 1}  # replayed logs are judged by receipt time
    with patch('requests.get', return_value=self.response):
      self.engine.update()
      self.assertEqual((self.engine.last_position, self.engine.last_bearing), ((1.0001, 1.0001), 180))
      self.sm.valid['gpsLocation'] = False
      self.engine.update()
      self.assertEqual(self.engine.last_position, (1.0002, 1.0002))  # unless it is invalid
      fixes['gpsLocationExternal'] = SimpleNamespace(
        hasFix=True, latitude=1.0003, longitude=1.0003, bearingDeg=0,
        horizontalAccuracy=5.0, speed=10.0,
      )
      self.sm.recv_time = dict.fromkeys(self.sm.valid, time.monotonic() - 3)  # or stale
      self.engine.update()
      self.assertEqual(self.engine.last_position, (1.0002, 1.0002))

  def test_new_destination_skips_hold(self):
    with patch('requests.get', return_value=self.response) as get:
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 1)
      self.values['NavDestination'] = {'latitude': 0.001, 'longitude': 0.002}  # changed right after the first route
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 2)
      self.assertEqual(self.engine.nav_destination, (0.002, 0.001))
      self.engine.last_position = (0.0005, 0.005)  # far off the route: a reroute still waits out the hold
      for _ in range(navd.RECOMPUTE_HOLD - 1):
        self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 2)

  def test_failed_request_retries_after_hold(self):
    self.response.raise_for_status.side_effect = requests.HTTPError('test failure')
    with patch('requests.get', return_value=self.response) as get:
      for _ in range(navd.RECOMPUTE_HOLD):
        self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 1)  # not once a second
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 2)

  def test_routes_from_saved_position_before_fix(self):
    self.values[navd.LAST_POSITION_PARAM] = json.dumps({'latitude': 0, 'longitude': 0.0001})
    engine = route_engine(self.sm, self.pm, self.values)
    self.assertEqual(engine.last_position, (0.0001, 0))
    with patch('requests.get', return_value=self.response) as get:
      engine.recompute_route(gps_ok=False)
    self.assertEqual(get.call_count, 1)
    self.assertIn('/0.0001,0.0;', get.call_args.args[0])
    for saved in ('', 'not json', '{"latitude": 1}'):
      self.values[navd.LAST_POSITION_PARAM] = saved
      self.assertIsNone(route_engine(self.sm, self.pm, self.values).last_position)

  def test_saves_position_when_stopped(self):
    saved = []
    self.engine.params.put.side_effect = lambda key, value: saved.append(json.loads(value))
    with patch('time.monotonic', return_value=1000.0):
      self.engine.save_last_position(speed=0.2)  # first stop is saved
      self.engine.save_last_position(speed=0.2)  # same place, not saved again
      self.engine.last_position = (0.001, 0)  # 111 m away
      self.engine.save_last_position(speed=20)  # moving, and the last save was just now
      self.engine.save_last_position(speed=0.0)
    with patch('time.monotonic', return_value=1000.0 + navd.LAST_POSITION_PERIOD):
      self.engine.last_position = (0.002, 0)
      self.engine.save_last_position(speed=20)  # moving, but a while since the last save
    self.assertEqual(saved, [{'latitude': 0, 'longitude': 0}, {'latitude': 0, 'longitude': 0.001}, {'latitude': 0, 'longitude': 0.002}])


class TestRivianGoogleMapsMatch(unittest.TestCase):
  """navd constrains Mapbox Directions to the Rivian Google Maps polyline handoff."""

  GOOGLE_POLY = "_p~iF~ps|U_ulLnnqC_mqNvxq`@"
  NOW = 1_800_000_000.0

  def setUp(self):
    self.directory = tempfile.TemporaryDirectory()
    self.addCleanup(self.directory.cleanup)
    self.route_file = str(Path(self.directory.name) / "rivian_nav_route.json")
    self.pm = MagicMock()
    self.values = {
      "NavDestination": {"latitude": 43.252, "longitude": -126.453},
      "LanguageSetting": "main_en",
    }
    self.sm = MagicMock()
    self.sm.valid = dict.fromkeys(("gpsLocation", "gpsLocationExternal"), True)
    self.sm.logMonoTime = dict.fromkeys(self.sm.valid, 0)
    self.sm.recv_time = dict.fromkeys(self.sm.valid, 0.0)
    rivian_rm.write_nav_route_handoff(
      self.route_file, polyline=self.GOOGLE_POLY,
      destination={"latitude": 43.252, "longitude": -126.453},
      updated_at=self.NOW,
    )
    self.engine = route_engine(self.sm, self.pm, self.values, rivian_route_file=self.route_file)
    self.engine.last_position, self.engine.last_bearing = (-126.44, 43.0), 0.0

  def test_constrained_request_uses_silent_waypoints(self):
    response = mapbox_response([
      {"geometry": {"coordinates": [[-126.4, 43.2], [-126.453, 43.252]]}, "distance": 1000, "duration": 60,
       "bannerInstructions": [{"distanceAlongGeometry": 100, "primary": {
         "text": "Arrive", "type": "arrive", "modifier": ""}}]},
    ])
    with patch("requests.get", return_value=response) as get, \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW):
      self.engine.calculate_route((-126.453, 43.252))
    self.assertEqual(get.call_count, 1)
    self.assertGreaterEqual(get.call_args.args[0].count(";"), 2)
    params = get.call_args.kwargs["params"]
    self.assertIn("waypoints", params)
    self.assertTrue(params["waypoints"].startswith("0;"))
    self.assertEqual((params["steps"], params["banner_instructions"]), ("true", "true"))
    self.assertEqual(self.engine.route_source, rivian_rm.ROUTE_SOURCE_RIVIAN)
    self.assertIsNotNone(self.engine.route)

  def test_failsafe_fallback_on_constrained_error(self):
    fail = MagicMock(status_code=500, text="boom")
    fail.raise_for_status.side_effect = requests.HTTPError("boom")
    ok = mapbox_response([
      {"geometry": {"coordinates": [[-126.4, 43.2], [-126.453, 43.252]]}, "distance": 100, "duration": 10,
       "bannerInstructions": []},
    ])
    with patch("requests.get", side_effect=[fail, ok]) as get, \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW):
      self.engine.calculate_route((-126.453, 43.252))
    self.assertEqual(get.call_count, 2)
    self.assertNotIn("waypoints", get.call_args_list[1].kwargs["params"])
    self.assertEqual(self.engine.route_source, rivian_rm.ROUTE_SOURCE_FALLBACK)
    self.assertIsNotNone(self.engine.route)

  def test_opview_via_waypoints_included_without_rivian_handoff(self):
    """NavDestinationWaypoints [[lon, lat], ...] become Mapbox vias when no Rivian polyline."""
    engine = route_engine(self.sm, self.pm, self.values, rivian_route_file=str(Path(self.directory.name) / "missing.json"))
    engine.last_position, engine.last_bearing = (0.0, 0.0), 90
    self.values["NavDestinationWaypoints"] = [[0.001, 0.001], [0.0015, 0.0]]
    response = mapbox_response([
      {"geometry": {"coordinates": [[0, 0], [0.001, 0.001], [0.002, 0]]}, "distance": 200, "duration": 20,
       "bannerInstructions": []},
    ])
    with patch("requests.get", return_value=response) as get:
      engine.calculate_route((0.002, 0.0))
    self.assertEqual(get.call_count, 1)
    # origin + 2 vias + destination → silent waypoints param 0;last
    url = get.call_args.args[0]
    self.assertGreaterEqual(url.count(";"), 3)
    self.assertIn("waypoints", get.call_args.kwargs["params"])
    self.assertEqual(engine.route_source, rivian_rm.ROUTE_SOURCE_FALLBACK)
    # Persist vias across the first route / off-route reroute (cleared on arrival only)
    self.assertEqual(self.values["NavDestinationWaypoints"], [[0.001, 0.001], [0.0015, 0.0]])

  def test_via_waypoints_persist_across_reroute_and_validate_bounds(self):
    self.assertEqual(validate_via_waypoint([ -96.8, 32.7 ]), (-96.8, 32.7))
    self.assertIsNone(validate_via_waypoint([200.0, 32.7]))   # lon OOB
    self.assertIsNone(validate_via_waypoint([-96.8, 99.0]))   # lat OOB
    self.assertIsNone(validate_via_waypoint("nope"))

    engine = route_engine(self.sm, self.pm, self.values, rivian_route_file=str(Path(self.directory.name) / "missing.json"))
    engine.last_position, engine.last_bearing = (0.0, 0.0), 90
    # One valid via + one out-of-range via (dropped)
    self.values["NavDestinationWaypoints"] = [[0.001, 0.001], [999.0, 0.0]]
    response = mapbox_response([
      {"geometry": {"coordinates": [[0, 0], [0.001, 0.001], [0.002, 0]]}, "distance": 200, "duration": 20,
       "bannerInstructions": []},
    ])
    with patch("requests.get", return_value=response) as get:
      engine.calculate_route((0.002, 0.0))
    url = get.call_args.args[0]
    # origin + 1 valid via + dest (invalid via skipped)
    self.assertEqual(url.count(";"), 2)
    # Params list unchanged (persistence); only validated copies go to Mapbox
    self.assertEqual(self.values["NavDestinationWaypoints"], [[0.001, 0.001], [999.0, 0.0]])

    # Destination clear removes vias
    self.values.pop("NavDestination", None)
    engine.nav_destination = (0.002, 0.0)
    engine.recompute_route(gps_ok=True)
    self.assertNotIn("NavDestinationWaypoints", self.values)

  def test_passed_waypoint_auto_pop_within_arrival_radius(self):
    """Head via within ~50 m is popped; remaining vias persist across reroute."""
    engine = route_engine(self.sm, self.pm, self.values, rivian_route_file=str(Path(self.directory.name) / "missing.json"))
    # Place ego ~30 m east of first via (well inside 50 m), second via ~200 m ahead
    via1 = [0.0003, 0.0]   # ~33 m east of origin
    via2 = [0.0020, 0.0]   # ~222 m east
    self.values["NavDestinationWaypoints"] = [via1, via2]
    engine.last_position, engine.last_bearing = (0.0, 0.0), 90

    d_via1 = haversine_m(0.0, 0.0, via1[0], via1[1])
    d_via2 = haversine_m(0.0, 0.0, via2[0], via2[1])
    self.assertLess(d_via1, WAYPOINT_ARRIVAL_M)
    self.assertGreater(d_via2, WAYPOINT_ARRIVAL_M)

    n = engine.maybe_pop_passed_waypoints(gps_ok=True)
    self.assertEqual(n, 1)
    self.assertEqual(self.values["NavDestinationWaypoints"], [via2])

    # Far from remaining via → no further pop; list persists for reroute
    n = engine.maybe_pop_passed_waypoints(gps_ok=True)
    self.assertEqual(n, 0)
    self.assertEqual(self.values["NavDestinationWaypoints"], [via2])

    # Reroute still includes the remaining via
    response = mapbox_response([
      {"geometry": {"coordinates": [[0, 0], [0.002, 0], [0.003, 0]]}, "distance": 300, "duration": 30,
       "bannerInstructions": []},
    ])
    with patch("requests.get", return_value=response) as get:
      engine.calculate_route((0.003, 0.0))
    url = get.call_args.args[0]
    self.assertEqual(url.count(";"), 2)  # origin + remaining via + dest
    self.assertEqual(self.values["NavDestinationWaypoints"], [via2])

    # Arrive at last via → list empties and Params key is removed
    engine.last_position = (via2[0], via2[1])
    n = engine.maybe_pop_passed_waypoints(gps_ok=True)
    self.assertEqual(n, 1)
    self.assertNotIn("NavDestinationWaypoints", self.values)

  def test_waypoint_outside_arrival_radius_not_popped(self):
    engine = route_engine(self.sm, self.pm, self.values, rivian_route_file=str(Path(self.directory.name) / "missing.json"))
    # ~111 m east — outside 50 m arrival radius
    via = [0.001, 0.0]
    self.values["NavDestinationWaypoints"] = [via]
    engine.last_position = (0.0, 0.0)
    self.assertGreater(haversine_m(0.0, 0.0, via[0], via[1]), WAYPOINT_ARRIVAL_M)
    self.assertEqual(engine.maybe_pop_passed_waypoints(gps_ok=True), 0)
    self.assertEqual(self.values["NavDestinationWaypoints"], [via])

  def test_stale_gps_never_pops_waypoint(self):
    engine = route_engine(self.sm, self.pm, self.values, rivian_route_file=str(Path(self.directory.name) / "missing.json"))
    via = [0.0002, 0.0]
    self.values["NavDestinationWaypoints"] = [via]
    engine.last_position = (0.0, 0.0)
    self.assertEqual(engine.maybe_pop_passed_waypoints(gps_ok=False), 0)
    self.assertEqual(self.values["NavDestinationWaypoints"], [via])

  def test_missing_or_mismatched_handoff_uses_mapbox(self):
    engine = route_engine(self.sm, self.pm, self.values, rivian_route_file=str(Path(self.directory.name) / "missing.json"))
    engine.last_position, engine.last_bearing = (0, 0), 90
    response = mapbox_response([
      {"geometry": {"coordinates": [[0, 0], [0.002, 0]]}, "distance": 200, "duration": 20, "bannerInstructions": []},
    ])
    with patch("requests.get", return_value=response) as get:
      engine.calculate_route((0.002, 0))
    self.assertEqual(get.call_count, 1)
    self.assertNotIn("waypoints", get.call_args.kwargs["params"])
    self.assertEqual(engine.route_source, rivian_rm.ROUTE_SOURCE_FALLBACK)

    # Handoff for a different destination than NavDestination
    self.values["NavDestination"] = {"latitude": 10.0, "longitude": 10.0}
    self.engine.last_position = (10.0, 10.0)
    with patch("requests.get", return_value=response) as get, \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW):
      self.engine.calculate_route((10.0, 10.0))
    self.assertEqual(get.call_count, 1)
    self.assertNotIn("waypoints", get.call_args.kwargs["params"])
    self.assertEqual(self.engine.route_source, rivian_rm.ROUTE_SOURCE_FALLBACK)

  def test_polyline_hash_change_triggers_recalculate(self):
    response = mapbox_response([
      {"geometry": {"coordinates": [[-126.4, 43.2], [-126.453, 43.252]]}, "distance": 100, "duration": 10,
       "bannerInstructions": []},
    ])
    with patch("requests.get", return_value=response) as get, \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW):
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 1)
      first_hash = self.engine.requested_polyline_hash
      alt = "_p~iF~ps|U_ulLnnqC"
      rivian_rm.write_nav_route_handoff(
        self.route_file, polyline=alt,
        destination={"latitude": 43.252, "longitude": -126.453}, updated_at=self.NOW,
      )
      self.engine.polyline_recompute_hold = 0
      self.engine.recompute_hold = 99
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 2)
      self.assertNotEqual(self.engine.requested_polyline_hash, first_hash)
      rivian_rm.write_nav_route_handoff(
        self.route_file, polyline=self.GOOGLE_POLY,
        destination={"latitude": 43.252, "longitude": -126.453}, updated_at=self.NOW,
      )
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 2)  # debounced
      for _ in range(POLYLINE_REROUTE_HOLD):
        self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 3)

  def test_all_maneuvers_from_constrained_route(self):
    """Banner steps from a Rivian-matched response fill allManeuvers for nav_guided."""
    distance = 111.195
    response = mapbox_response([
      {"geometry": {"coordinates": [[0, 0], [0, 0.001]]}, "distance": distance, "duration": 10,
       "bannerInstructions": [{"distanceAlongGeometry": 100, "primary": {
         "text": "Exit", "type": "off ramp", "modifier": "right"}}]},
      {"geometry": {"coordinates": [[0, 0.001], [0, 0.0015]]}, "distance": 70.0, "duration": 8,
       "bannerInstructions": [{"distanceAlongGeometry": 70, "primary": {
         "text": "Turn right", "type": "turn", "modifier": "right"}}]},
      {"geometry": {"coordinates": [[0, 0.0015], [0, 0.002]]}, "distance": distance, "duration": 10,
       "bannerInstructions": []},
    ])
    # Point handoff destination at the short equatorial route used by the response
    self.values["NavDestination"] = {"latitude": 0.002, "longitude": 0.0}
    rivian_rm.write_nav_route_handoff(
      self.route_file, polyline=self.GOOGLE_POLY,
      destination={"latitude": 0.002, "longitude": 0.0}, updated_at=self.NOW,
    )
    self.engine.last_position = (0.0, 0.0)
    with patch("requests.get", return_value=response), \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW):
      self.engine.calculate_route((0.0, 0.002))
    self.assertEqual(self.engine.route_source, rivian_rm.ROUTE_SOURCE_RIVIAN)
    maneuvers = upcoming_maneuvers(self.engine.route, 0, 0.0, distance)
    self.assertEqual([(m["type"], m["modifier"]) for m in maneuvers], [
      ("off ramp", "right"), ("turn", "right"),
    ])

  def test_google_maps_deviation_triggers_dense_rematch(self):
    """Debounced cross-track drift vs Rivian polyline forces a dense rematch."""
    # Build a northbound Rivian corridor and a parallel Mapbox-matched route ~90 m east
    pts = [(i * 50.0 / 111320.0, 0.0) for i in range(40)]  # (lat, lon)
    encoded = self._encode_latlon(pts)
    dest = {"latitude": pts[-1][0], "longitude": 0.0}
    self.values["NavDestination"] = dest
    rivian_rm.write_nav_route_handoff(
      self.route_file, polyline=encoded, destination=dest, updated_at=self.NOW, stop_index=0,
    )
    self.engine.last_position = (0.0, pts[5][0])
    self.engine._v_ego_ms = 12.0
    ok = mapbox_response([
      {"geometry": {"coordinates": [[0.0, lat] for lat, _ in pts]}, "distance": 2000, "duration": 120,
       "bannerInstructions": [{"distanceAlongGeometry": 100, "primary": {
         "text": "Continue", "type": "turn", "modifier": "right"}}]},
    ])
    with patch("requests.get", return_value=ok), \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW):
      self.engine.calculate_route((0.0, pts[-1][0]), stop_index=0)
    self.assertEqual(self.engine.route_source, rivian_rm.ROUTE_SOURCE_RIVIAN)

    # Inject drifted matched geometry (~90 m east)
    drifted = [np.array([[0.00085, lat], [0.00085, lat + 0.0004]], dtype=np.float64)
               for lat, _ in pts[::4]]
    self.engine.route_geometry = drifted
    self.engine.step_idx = 0
    self.engine.route = [{"distance": 100, "duration": 10, "bannerInstructions": []}] * len(drifted)
    self.engine.deviation_recompute_hold = 0
    self.engine.recompute_hold = 99
    self.engine.polyline_recompute_hold = 99

    rematch = mapbox_response([
      {"geometry": {"coordinates": [[0.0, lat] for lat, _ in pts]}, "distance": 2000, "duration": 120,
       "bannerInstructions": []},
    ])
    with patch("requests.get", return_value=rematch) as get, \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW), \
         patch("openpilot.selfdrive.navigation.navd.sample_dense_rematch_coordinates",
               wraps=rivian_rm.sample_dense_rematch_coordinates) as dense:
      # Debounce: need DEVIATION_COUNTER_MIN+1 consecutive detections
      for _ in range(rivian_rm.DEVIATION_COUNTER_MIN):
        self.engine.recompute_route(gps_ok=True)
        self.assertEqual(get.call_count, 0)
      self.engine.recompute_route(gps_ok=True)
      self.assertGreaterEqual(get.call_count, 1)
      self.assertTrue(dense.called)

  def test_dense_rematch_stalls_when_cross_track_does_not_improve(self):
    """Unimproved dense rematch must latch and stop thrashing every hold window."""
    pts = [(i * 50.0 / 111320.0, 0.0) for i in range(40)]
    encoded = self._encode_latlon(pts)
    dest = {"latitude": pts[-1][0], "longitude": 0.0}
    self.values["NavDestination"] = dest
    rivian_rm.write_nav_route_handoff(
      self.route_file, polyline=encoded, destination=dest, updated_at=self.NOW, stop_index=0,
    )
    self.engine.last_position = (0.0, pts[5][0])
    self.engine._v_ego_ms = 12.0
    # Mapbox keeps returning a parallel corridor ~90 m east (cannot snap to Rivian)
    drifted_steps = [
      {"geometry": {"coordinates": [[0.00085, lat] for lat, _ in pts]}, "distance": 2000,
       "duration": 120, "bannerInstructions": []},
    ]
    drifted = mapbox_response(drifted_steps)
    with patch("requests.get", return_value=drifted), \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW):
      self.engine.calculate_route((0.0, pts[-1][0]), stop_index=0)
    self.assertEqual(self.engine.route_source, rivian_rm.ROUTE_SOURCE_RIVIAN)
    self.engine.deviation_recompute_hold = 0
    self.engine.recompute_hold = 99
    self.engine.polyline_recompute_hold = 99

    with patch("requests.get", return_value=drifted) as get, \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW):
      for _ in range(rivian_rm.DEVIATION_COUNTER_MIN + 1):
        self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 1)
      self.assertEqual(self.engine._rematch_stalled_hash, rivian_rm.polyline_hash(encoded))

      # Hold expires and counter would fire again — stall must suppress further rematches
      self.engine.deviation_recompute_hold = 0
      for _ in range(20):
        self.engine.recompute_route(gps_ok=True)
        self.engine.deviation_recompute_hold = 0
      self.assertEqual(get.call_count, 1)

      # Genuine Rivian corridor change (>30 m ahead XT) clears the stall and rematches
      alt_pts = [(lat, 0.0005) for lat, _ in pts]  # ~55 m east of Rivian line
      alt = self._encode_latlon(alt_pts)
      rivian_rm.write_nav_route_handoff(
        self.route_file, polyline=alt, destination=dest, updated_at=self.NOW, stop_index=0,
      )
      self.engine.polyline_recompute_hold = 0
      self.engine.recompute_route(gps_ok=True)
      self.assertGreaterEqual(get.call_count, 2)
      self.assertIsNone(self.engine._rematch_stalled_hash)

  def test_already_driven_matched_divergence_does_not_rematch(self):
    """Divergence only on already-driven Mapbox geometry must not force rematch."""
    pts = [(i * 50.0 / 111320.0, 0.0) for i in range(40)]
    encoded = self._encode_latlon(pts)
    dest = {"latitude": pts[-1][0], "longitude": 0.0}
    self.values["NavDestination"] = dest
    rivian_rm.write_nav_route_handoff(
      self.route_file, polyline=encoded, destination=dest, updated_at=self.NOW, stop_index=0,
    )
    self.engine.last_position = (0.0, pts[5][0])
    self.engine._v_ego_ms = 12.0
    ok = mapbox_response([
      {"geometry": {"coordinates": [[0.0, lat] for lat, _ in pts]}, "distance": 2000, "duration": 120,
       "bannerInstructions": []},
    ])
    with patch("requests.get", return_value=ok), \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW):
      self.engine.calculate_route((0.0, pts[-1][0]), stop_index=0)

    # Past half drifted; ahead half on Rivian. Ego mid-ahead on Rivian.
    past = [np.array([[0.00085, lat], [0.00085, lat + 0.0002]], dtype=np.float64)
            for lat, _ in pts[:20:2]]
    ahead = [np.array([[0.0, lat], [0.0, lat + 0.0002]], dtype=np.float64)
             for lat, _ in pts[20::2]]
    self.engine.route_geometry = past + ahead
    self.engine.step_idx = len(past)
    self.engine.route = [{"distance": 100, "duration": 10, "bannerInstructions": []}] * len(self.engine.route_geometry)
    self.engine.last_position = (0.0, pts[25][0])
    self.engine._v_ego_ms = 12.0
    self.engine.deviation_recompute_hold = 0
    self.engine.recompute_hold = 99
    self.engine.polyline_recompute_hold = 99

    with patch("requests.get", return_value=ok) as get, \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW):
      for _ in range(10):
        self.engine.recompute_route(gps_ok=True)
        self.engine.deviation_recompute_hold = 0
      self.assertEqual(get.call_count, 0)
      self.assertIsNone(self.engine._rematch_stalled_hash)

  def test_multi_stop_clears_stale_maneuvers_before_rematch(self):
    """Stop advance clears the finished leg's route before the next Directions call."""
    response = mapbox_response([
      {"geometry": {"coordinates": [[-126.4, 43.2], [-126.45, 43.25]]}, "distance": 500, "duration": 40,
       "bannerInstructions": [{"distanceAlongGeometry": 100, "primary": {
         "text": "Arrive", "type": "arrive", "modifier": ""}}]},
    ])
    with patch("requests.get", return_value=response), \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW):
      self.engine.calculate_route((-126.453, 43.252), stop_index=0)
    self.assertIsNotNone(self.engine.route)
    self.assertEqual(self.engine.requested_stop_index, 0)

    # Advance NavDestination + handoff to the next stop (charger)
    next_dest = {"latitude": 43.30, "longitude": -126.50}
    self.values["NavDestination"] = next_dest
    rivian_rm.write_nav_route_handoff(
      self.route_file, polyline=self.GOOGLE_POLY, destination=next_dest,
      updated_at=self.NOW, stop_index=1, trip_id="t-ms",
    )
    next_response = mapbox_response([
      {"geometry": {"coordinates": [[-126.45, 43.25], [-126.50, 43.30]]}, "distance": 800, "duration": 60,
       "bannerInstructions": [{"distanceAlongGeometry": 200, "primary": {
         "text": "Turn left", "type": "turn", "modifier": "left"}}]},
    ])
    cleared = []

    def _track_clear(*args, **kwargs):
      cleared.append(True)
      return RouteEngine.clear_route(self.engine, *args, **kwargs)

    with patch("requests.get", return_value=next_response) as get, \
         patch("openpilot.selfdrive.navigation.navd.time.time", return_value=self.NOW), \
         patch.object(self.engine, "clear_route", side_effect=_track_clear):
      self.engine.polyline_recompute_hold = 0
      self.engine.recompute_route(gps_ok=True)
    self.assertTrue(cleared)  # stale maneuvers dropped
    self.assertEqual(get.call_count, 1)
    self.assertEqual(self.engine.requested_stop_index, 1)
    self.assertIsNotNone(self.engine.route)

  @staticmethod
  def _encode_latlon(points):
    result = []
    prev_lat = prev_lon = 0

    def _write(value):
      value = ~(value << 1) if value < 0 else (value << 1)
      while value >= 0x20:
        result.append(chr((0x20 | (value & 0x1F)) + 63))
        value >>= 5
      result.append(chr(value + 63))

    for lat, lon in points:
      ilat, ilon = round(lat * 1e5), round(lon * 1e5)
      _write(ilat - prev_lat)
      _write(ilon - prev_lon)
      prev_lat, prev_lon = ilat, ilon
    return "".join(result)


class TestTiles(unittest.TestCase):
  def test_pmtiles_format(self):
    self.assertEqual([tile_id(1, x, y) for x, y in [(0, 0), (0, 1), (1, 1), (1, 0)]], [1, 2, 3, 4])
    self.assertEqual(sorted(tile_id(3, x, y) for x in range(8) for y in range(8)), list(range(21, 85)))
    # IDs 5, 10; runs 3, 1; lengths 4, 6; the second offset follows the first blob.
    data = bytes([2, 5, 5, 3, 1, 4, 6, 1, 0])
    self.assertEqual(decode_directory(data), ([5, 10], [(3, 4, 0), (1, 6, 4)]))
    for invalid in (b'\x80', b'\x01\x00\x01\x01\x00', data + b'\x00'):
      with self.assertRaises(ValueError):
        decode_directory(invalid)
    with local_archive(make_archive(run=3, max_zoom=1)) as archive:  # the zoom-zero tile is also addressed by IDs 1 and 2
      self.assertEqual(archive.get(1, 0, 1), road_tile())
      self.assertIsNone(archive.get(1, 1, 1))
    with self.assertRaises(ValueError), local_archive(make_archive()[:-1]):
      pass

  def test_vector_tiles(self):
    roads = decode_roads(road_tile())
    self.assertEqual((len(roads), roads[0].kind), (1, 'minor_road'))
    np.testing.assert_array_equal(roads[0].points, [[0.5, 0], [0.5, 1]])
    lines = decode_lines([9, 20, 20, 10, 10, 0, 9, 9, 9, 10, 0, 10])
    np.testing.assert_array_equal(lines[0], [[10, 10], [15, 10]])
    np.testing.assert_array_equal(lines[1], [[10, 5], [10, 10]])
    for data in (b'\x1a\xff', b'\x00', b'\x1a\x02\x0a\x04'):
      with self.assertRaises(ValueError):
        decode_roads(data)
    for commands in ([10, 1, 1], [9, 0], [9, 0, 0, 15]):
      with self.assertRaises(ValueError):
        decode_lines(commands)


class TestRendering(unittest.TestCase):
  def test_projection(self):
    # At the equator, 64m ahead is the image center and the car is 64px below it, at 1m per pixel.
    points = mercator(np.array([[0, 0], [0, 64 * METER], [64 * METER, 0]]))
    np.testing.assert_allclose(project(points, 0, 0, 0), [[128, 192], [128, 128], [192, 192]], atol=1e-5)
    np.testing.assert_allclose(project(points, 0, 0, 90), [[128, 192], [64, 192], [128, 128]], atol=1e-5)
    pixels = project(mercator(np.array([[-179.999, 0]])), 179.999, 0, 90)  # across the antimeridian
    self.assertAlmostEqual(pixels[0, 1], 192 - 222.6389816, places=5)

  def test_strokes(self):
    image = np.zeros((SIZE, SIZE), dtype=np.uint8)
    draw_line(image, np.array([[-1000, 128], [1000, 128]]), 255, 8)
    self.assertTrue(np.all(image[128] == 255))
    draw_line(image, np.array([[128, 0], [128, 256]]), 128, 5, overlay=True)  # the grey route replaces the white road
    self.assertEqual((image[128, 128], image[128, 131]), (128, 255))
    before = image.copy()
    draw_line(image, np.array([[-1000, -1000], [-500, -500]]), 255, 5)
    np.testing.assert_array_equal(image, before)
    draw_line(image, np.array([[40, 40], [40, 40]]), 255, 5)  # a zero-length segment is still a dot
    self.assertEqual(image[40, 40], 255)

  def test_crossings(self):
    route = np.array([[0.01, 0], [0.01, 0.01]])  # off to the side, out of the way of the probes
    images = {}
    for crossing in ('bridge', 'tunnel'):
      with local_archive(make_archive(road_tile(crossing))) as archive:
        images[crossing] = MapRenderer(archive).render(0, -40 * METER, 0, route)[0]  # the crossing 40m ahead
    # The horizontal road crosses the vertical one 40px above the ego, at row 152. A bridge severs the road beneath
    # just outside its own stroke; a tunnel passes underneath untouched. The cut has butt caps, so the
    # bridge's own end is not wrapped in black.
    self.assertEqual((images['bridge'][146, 128], images['bridge'][152, 128], images['bridge'][152, 200], images['bridge'][140, 128]), (0, 255, 255, 255))
    self.assertEqual((images['tunnel'][146, 128], images['tunnel'][152, 200]), (255, 255))
    # The ground road cuts over the tunnel beneath it, and the tunnel is drawn without its casing.
    self.assertEqual((images['tunnel'][152, 133], images['tunnel'][147, 200]), (0, 0))

  def test_road_widths(self):
    # Pinned at the style zoom of 1 m per pixel: 16.26 at the equator and 15.26 at 60 degrees. Tunnels have no casing.
    styles, levels = np.array([MAJOR, MEDIUM, STREET, MINOR, TRACK, STREET]), np.array([0, 0, 0, 0, 0, -1])
    np.testing.assert_allclose(stroke_widths(16.256, styles, levels), [19.02, 15.48, 9.86, 6.70, 7.02, 7.89], atol=0.01)
    np.testing.assert_allclose(stroke_widths(15.256, styles, levels), [13.52, 10.78, 6.39, 4.16, 4.58, 4.62], atol=0.01)

  def test_route_tiles(self):
    route = np.array([[0, -0.01], [0, 0.01]])  # 2.2 km north along the prime meridian
    with local_archive(make_archive(max_zoom=15)) as archive:
      renderer = MapRenderer(archive)
      tiles = renderer.route_tiles(route)
      # Both columns beside the meridian, and the rows within the view radius of the route's ends.
      self.assertEqual({x for x, _ in tiles}, {16383, 16384})
      self.assertEqual({y for _, y in tiles}, set(range(16382, 16386)))

  def test_validity_and_display(self):
    route = np.array([[0, -0.01], [0, 0.01]])
    with local_archive(make_archive()) as archive:
      renderer = MapRenderer(archive)
      self.assertTrue(renderer.render(0, 0, 0, route)[1])
      self.assertFalse(renderer.render(0.01, 0, 0, route)[1])  # no road near the ego
      with patch.object(archive, 'get', return_value=None):  # a missing tile
        image, valid = MapRenderer(archive).render(0, 0, 0, route)
        self.assertFalse(valid)
        self.assertEqual(image[128, 128], 128)  # the route is still drawn
    with local_archive(make_archive(field(3, field(1, b'buildings')))) as archive:  # tiles without roads
      self.assertFalse(MapRenderer(archive).render(0, 0, 0, route)[1])


class TestRouteTracking(unittest.TestCase):
  def test_snap_heading_and_window(self):
    m = METER
    tracker = RouteTracker(np.array([[0, 0], [0, 200 * m], [200 * m, 200 * m]]))  # north 200m, then east 200m
    longitude, latitude, bearing = tracker.snap(3 * m, 100 * m)  # 3m right of the first leg
    self.assertAlmostEqual(tracker.progress, 100, delta=0.5)
    self.assertAlmostEqual(longitude, 0)  # lateral error removed
    self.assertAlmostEqual(latitude, 100 * m)
    self.assertAlmostEqual(bearing, 0, places=3)
    self.assertAlmostEqual(tracker.snap(0, 200 * m)[2], 45, places=2)  # at the corner the +-50m chord is mid-turn
    self.assertAlmostEqual(tracker.snap(0, 150 * m)[2], 45, places=2)  # progress never decreases
    tracker.snap(100 * m, 200 * m)  # progress 300: the window ahead no longer includes the first leg
    self.assertAlmostEqual(tracker.snap(150 * m, 200 * m)[0], 150 * m)  # so the window's offset is applied
    self.assertAlmostEqual(tracker.snap(200 * m, 200 * m)[2], 90, places=2)  # the chord clips at the route's end
    # Out and back along the same road: a fix near the far leg stays on the outbound leg within the window,
    # while a fresh tracker searches anywhere and lands on the return leg.
    route = np.array([[0, 0], [0, 1000 * m], [10 * m, 1000 * m], [10 * m, 0]])
    tracker = RouteTracker(route)
    tracker.snap(1 * m, 100 * m)
    self.assertAlmostEqual(tracker.snap(9 * m, 150 * m)[2], 0, places=3)
    self.assertAlmostEqual(tracker.progress, 150, delta=0.5)
    self.assertAlmostEqual(RouteTracker(route).snap(9 * m, 150 * m)[2], 180, places=3)


if __name__ == '__main__':
  unittest.main()
