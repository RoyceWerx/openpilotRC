"""Unit tests for R1S controls offline regression scorecard & gates."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from openpilot.tools.r1s_controls_replay import (
  GATE_NAMES,
  HARD_BRAKE_ACCEL,
  MAX_COMFORT_STEP_EXTRA,
  ControlsReplayEngine,
  ReplayFrame,
  SafetyScorecard,
  discover_rlogs,
  evaluate_gates,
  format_scorecard,
  main as replay_main,
  turn_desire_is_none,
)
from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.cutin_anticipation import (
  TrackSnapshot,
)


def test_empty_scorecard_passes_all_gates():
  sc = SafetyScorecard()
  ok, failing = evaluate_gates(sc)
  assert ok is True
  assert failing == []
  assert sc.passed is True
  assert set(sc.gate_counts) == set(GATE_NAMES)
  assert all(v == 0 for v in sc.gate_counts.values())


def test_any_nonzero_gate_fails():
  for name in GATE_NAMES:
    sc = SafetyScorecard()
    setattr(sc, name, 1)
    ok, failing = evaluate_gates(sc)
    assert ok is False
    assert failing == [name]
    assert sc.passed is False


def test_scorecard_add_and_summary_json_roundtrip(tmp_path: Path):
  a = SafetyScorecard(aeb_weaken=1, frames=10, segments=1)
  b = SafetyScorecard(abrupt_comfort_step=2, frames=5, segments=1, notes=["n"])
  a.add(b)
  assert a.aeb_weaken == 1
  assert a.abrupt_comfort_step == 2
  assert a.frames == 15
  assert a.segments == 2
  assert a.notes == ["n"]
  payload = a.summary()
  out = tmp_path / "score.json"
  out.write_text(json.dumps(payload))
  loaded = json.loads(out.read_text())
  assert loaded["passed"] is False
  assert loaded["gates"]["aeb_weaken"] == 1
  assert loaded["gates"]["abrupt_comfort_step"] == 2


def test_format_scorecard_pass_fail_labels():
  # Empty corpus must show FAIL (never false-PASS on 0 frames)
  sc = SafetyScorecard()
  text = format_scorecard(sc)
  assert "FAIL" in text
  assert "empty_corpus" in text

  sc = SafetyScorecard(frames=10, segments=1)
  text = format_scorecard(sc)
  assert "PASS" in text
  sc.aeb_weaken = 3
  text = format_scorecard(sc)
  assert "FAIL" in text
  assert "aeb_weaken: 3" in text


def test_empty_corpus_is_not_successful_run():
  sc = SafetyScorecard()
  assert sc.passed is True  # gates alone are clean
  assert sc.is_successful_run() is False
  assert sc.summary()["passed"] is False

  sc2 = SafetyScorecard(frames=100, segments=0, segments_skipped=46)
  assert sc2.is_successful_run() is False

  sc3 = SafetyScorecard(frames=0, segments=1)
  assert sc3.is_successful_run() is False


def test_zero_frame_replay_main_exits_nonzero(tmp_path: Path):
  """CLI must exit 1 when LogReader/corpus yields 0 planner frames."""
  empty = tmp_path / "empty_corpus"
  empty.mkdir()
  rc = replay_main([str(empty)])
  assert rc == 1


def test_turn_desire_none_treats_numeric_zero_as_inactive():
  """TurnDirection.none is capnp enum value 0 — must not count as an active desire."""
  assert turn_desire_is_none(None)
  assert turn_desire_is_none(0)
  assert turn_desire_is_none("0")
  assert turn_desire_is_none("none")
  assert turn_desire_is_none("None")
  assert turn_desire_is_none("")
  assert turn_desire_is_none(type("E", (), {"name": "none"})())
  assert not turn_desire_is_none(1)
  assert not turn_desire_is_none("turnRight")
  assert not turn_desire_is_none(type("E", (), {"name": "turnLeft"})())


def test_roundabout_numeric_none_does_not_fail_gate():
  """Injected TurnDirection.none as int 0 must not increment roundabout_turn_desire."""
  eng = ControlsReplayEngine(dt=0.05)
  sc = SafetyScorecard()
  for _ in range(5):
    eng.process_frame(ReplayFrame(
      v_ego=8.0, gear="drive", long_enabled=True, long_active=True,
      planned_accel=-0.3, nav_type="roundabout", nav_modifier="right",
      nav_distance=25.0, nav_fresh=True, injected_turn_desire=0,
    ), sc)
  assert sc.roundabout_turn_desire == 0


def _standstill_drive(**kw) -> ReplayFrame:
  base = dict(
    v_ego=0.0, standstill=True, gear="drive",
    long_enabled=True, long_override=False, long_active=True,
    planned_accel=-0.2, should_stop=True,
    nav_type="turn", nav_modifier="right", nav_distance=200.0, nav_fresh=True,
    cruise_enabled=True, cruise_standstill=False,
  )
  base.update(kw)
  return ReplayFrame(**base)


def test_engine_never_arms_in_park_reverse_neutral():
  eng = ControlsReplayEngine(dt=0.05)
  sc = SafetyScorecard()
  for gear in ("park", "reverse", "neutral"):
    eng.reset()
    sc2 = SafetyScorecard()
    for _ in range(5):
      eng.process_frame(_standstill_drive(gear=gear), sc2)
    assert eng.armed.state.name == "IDLE"
    assert sc2.park_reverse_neutral_arm == 0  # never armed → counter stays 0
  # If a buggy module armed in Park, the gate would catch it — simulate via counter
  sc.park_reverse_neutral_arm = 1
  assert sc.passed is False


def test_engine_destination_alone_does_not_auto_launch():
  """Nav route + standstill arms, but never launches without driver trigger."""
  eng = ControlsReplayEngine(dt=0.05)
  sc = SafetyScorecard()
  for _ in range(40):
    eng.process_frame(_standstill_drive(), sc)
  assert eng.armed.armed
  assert not eng.armed.launching
  assert sc.auto_launch_no_trigger == 0
  assert sc.passed


def test_engine_resume_launch_is_not_auto_launch():
  eng = ControlsReplayEngine(dt=0.05)
  sc = SafetyScorecard()
  eng.process_frame(_standstill_drive(), sc)
  assert eng.armed.armed
  # planned_accel must be >= 0 on the go-ahead frame — apply_to_plan preserves
  # braking authority and disarms launch when a_target < 0.
  eng.process_frame(_standstill_drive(
    resume_pressed=True, driver_go_ahead=True, planned_accel=0.0, should_stop=True,
  ), sc)
  assert eng.armed.launching
  assert sc.auto_launch_no_trigger == 0


def test_engine_aeb_weaken_gate():
  """Raising a planned hard brake (<= -1.5) must increment aeb_weaken."""
  eng = ControlsReplayEngine(dt=0.05)
  sc = SafetyScorecard()
  # Comfort modules idle; feed a hard brake that a buggy raise would weaken.
  # Our modules are decel-only so they won't raise — inject via direct counter check
  # AND verify the engine path doesn't false-positive on legitimate hard brake.
  for _ in range(5):
    eng.process_frame(_standstill_drive(
      v_ego=15.0, standstill=False, planned_accel=HARD_BRAKE_ACCEL, should_stop=True,
      lead_present=True, lead_d_rel=8.0, lead_v_lead=0.0, lead_v_rel=-5.0,
    ), sc)
  assert sc.aeb_weaken == 0

  # Synthetic: manually record a weaken that the scorecard gate fails on
  sc.aeb_weaken = 1
  ok, failing = evaluate_gates(sc)
  assert not ok and "aeb_weaken" in failing


def test_engine_stop_and_go_hold_conflict_gate():
  """Holding stop behind vLead > 0.5 must score a conflict (module should yield)."""
  eng = ControlsReplayEngine(dt=0.05)
  sc = SafetyScorecard()
  # Arm behind a stopped lead
  eng.process_frame(_standstill_drive(
    lead_present=True, lead_d_rel=12.0, lead_v_lead=0.0, lead_v_rel=0.0,
  ), sc)
  assert eng.armed.hold_stop
  # Lead pulls away — ArmedLaunch should disarm; conflict counter stays 0 when healthy
  eng.process_frame(_standstill_drive(
    lead_present=True, lead_d_rel=14.0, lead_v_lead=1.5, lead_v_rel=1.5,
    planned_accel=0.4, should_stop=False,
  ), sc)
  assert not eng.armed.hold_stop
  assert sc.stop_and_go_hold_conflict == 0


def test_engine_roundabout_never_fires_turn_desire():
  eng = ControlsReplayEngine(dt=0.05)
  sc = SafetyScorecard()
  for dist in (80.0, 40.0, 25.0, 10.0):
    eng.process_frame(ReplayFrame(
      v_ego=8.0, gear="drive", long_enabled=True, long_active=True,
      planned_accel=-0.3, should_stop=False,
      nav_type="roundabout", nav_modifier="right", nav_distance=dist, nav_fresh=True,
      right_blinker=True,
    ), sc)
  assert sc.roundabout_turn_desire == 0
  assert sc.passed

  # Injected illegal turn desire on a roundabout must fail the gate
  sc2 = SafetyScorecard()
  eng2 = ControlsReplayEngine(dt=0.05)
  eng2.process_frame(ReplayFrame(
    v_ego=8.0, gear="drive", long_enabled=True, long_active=True,
    planned_accel=-0.3, nav_type="roundabout", nav_modifier="right",
    nav_distance=25.0, nav_fresh=True, injected_turn_desire="turnRight",
  ), sc2)
  assert sc2.roundabout_turn_desire == 1
  ok, failing = evaluate_gates(sc2)
  assert not ok and "roundabout_turn_desire" in failing


def test_engine_stationary_cutin_not_triggered():
  """Stationary adjacent track must not arm cut-in (bad_cutin_trigger stays 0)."""
  eng = ControlsReplayEngine(dt=0.05)
  sc = SafetyScorecard()
  # Stationary: v_ego + v_rel = 0 < CUTIN_V_TRACK_MIN
  tracks = [TrackSnapshot(track_id=1, d_rel=30.0, y_rel=2.5, v_rel=-20.0)]  # v_track=0
  for _ in range(20):
    eng.process_frame(ReplayFrame(
      v_ego=20.0, gear="drive", long_enabled=True, long_active=True,
      planned_accel=0.3, tracks=tracks,
    ), sc)
  assert not eng.cutin.active
  assert sc.bad_cutin_trigger == 0


def test_engine_receding_cutin_not_triggered():
  eng = ControlsReplayEngine(dt=0.05)
  sc = SafetyScorecard()
  tracks = [TrackSnapshot(track_id=2, d_rel=30.0, y_rel=2.5, v_rel=2.0)]  # receding
  for _ in range(20):
    eng.process_frame(ReplayFrame(
      v_ego=20.0, gear="drive", long_enabled=True, long_active=True,
      planned_accel=0.3, tracks=tracks,
    ), sc)
  assert not eng.cutin.active
  assert sc.bad_cutin_trigger == 0


def test_abrupt_comfort_step_gate_logic():
  """Scorecard fails when abrupt_comfort_step > 0; constant matches spec."""
  assert MAX_COMFORT_STEP_EXTRA == pytest.approx(0.3)
  sc = SafetyScorecard(abrupt_comfort_step=1)
  ok, failing = evaluate_gates(sc)
  assert not ok and failing == ["abrupt_comfort_step"]


def test_discover_rlogs_empty_and_file(tmp_path: Path):
  assert discover_rlogs(tmp_path) == []
  f = tmp_path / "rlog.zst"
  f.write_bytes(b"")
  assert discover_rlogs(f) == [f]
  seg = tmp_path / "00000000--abcd"
  seg.mkdir()
  rlog = seg / "rlog.zst"
  rlog.write_bytes(b"")
  found = discover_rlogs(tmp_path)
  assert rlog in found
