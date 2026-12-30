"""Unit tests for shared jerk-limited comfort ceiling."""
from __future__ import annotations

from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.comfort_ceiling import (
  COMFORT_JERK_MAX,
  ComfortCeiling,
  DT_DEFAULT,
)

MAX_STEP = COMFORT_JERK_MAX * DT_DEFAULT + 1e-6


def test_seeds_from_planned_no_frame1_step():
  c = ComfortCeiling(dt=DT_DEFAULT)
  planned = 1.0
  target = -0.4
  out = c.update(planned, target)
  assert planned - out <= MAX_STEP + 1e-9
  assert out < planned


def test_hard_brake_bypasses_instantly():
  c = ComfortCeiling(dt=DT_DEFAULT)
  for _ in range(10):
    c.update(0.5, -0.4)
  out = c.update(-3.5, -0.4)
  assert out == -3.5


def test_release_slews_up_without_snap():
  c = ComfortCeiling(dt=DT_DEFAULT)
  planned = 1.0
  for _ in range(40):
    c.update(planned, -0.4)
  prev = c.update(planned, -0.4)
  for _ in range(50):
    out = c.update(planned, None)
    assert out - prev <= MAX_STEP + 1e-9
    prev = out
  assert not c.active
  assert abs(prev - planned) < 1e-4
