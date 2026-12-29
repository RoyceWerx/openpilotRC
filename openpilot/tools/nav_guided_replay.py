#!/usr/bin/env python3
"""Offline R1S nav-guided replay & calibration harness.

Runs synthetic scenarios (or real rlog/qlog files when provided) through
NavGuidedSlowdown + NavGuidedDesire and prints:

  - pre-turn / exit deceleration ramp & peak jerk (incl. EXIT_HEAVY_DECEL_M)
  - navGuided vs sccVision/sccMap min-blend transitions
  - vec_desire rising-edge timing (Jetlink modelV2.big==true path vs fallback)
  - with real rlogs: estimated R1S steering lag and Jetlink frame-time distribution

Examples:
  python openpilot/tools/nav_guided_replay.py --scenario all
  python openpilot/tools/nav_guided_replay.py --scenario turn90 --json
  python openpilot/tools/nav_guided_replay.py /data/media/0/realdata/.../rlog
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field

import numpy as np

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.desire import (
  EXIT_LC_MAX_M,
  NavGuidedDesire,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.helpers import (
  NavGuidedTriggerMode,
  NavManeuverKind,
)
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.pre_action import PRE_ACTION_S
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.slowdown import (
  EXIT_HEAVY_DECEL_M,
  NavGuidedSlowdown,
  compute_nav_slowdown_target,
  slowdown_start_distance,
)

# R1S Gen 1 wheelbase (m) — used for steering-lag estimate from real logs
R1S_WHEELBASE_M = 3.45


@dataclass
class FrameSample:
  t: float
  distance: float
  v_ego: float
  v_target: float
  a_target: float
  source: str
  desire: str
  pre_action_s: float
  about_to_fire: bool
  chime: bool
  active: bool


@dataclass
class ScenarioResult:
  name: str
  description: str
  frames: list[FrameSample] = field(default_factory=list)
  peak_decel: float = 0.0
  peak_jerk: float = 0.0
  heavy_decel_transition_t: float | None = None
  desire_rising_edge_t: float | None = None
  pre_action_chime_t: float | None = None
  pre_action_duration_s: float = 0.0
  blend_sources: dict[str, int] = field(default_factory=dict)
  ok: bool = True
  notes: list[str] = field(default_factory=list)

  def summary(self) -> dict:
    d = asdict(self)
    d.pop("frames")
    d["n_frames"] = len(self.frames)
    return d


class _CS:
  def __init__(self, v_ego=0., left_blinker=False, right_blinker=False,
               brake_pressed=False, steering_pressed=False, steering_torque=0.,
               steering_angle_deg=0.):
    self.vEgo = v_ego
    self.leftBlinker = left_blinker
    self.rightBlinker = right_blinker
    self.leftBlindspot = False
    self.rightBlindspot = False
    self.brakePressed = brake_pressed
    self.steeringPressed = steering_pressed
    self.steeringTorque = steering_torque
    self.steeringAngleDeg = steering_angle_deg


class _Nav:
  def __init__(self, mtype, modifier, distance):
    self.maneuverType = mtype
    self.maneuverModifier = modifier
    self.maneuverDistance = distance


class _FakeSM:
  def __init__(self, nav: _Nav, recv_time: float, cs: _CS):
    self._nav = nav
    self._cs = cs
    self.seen = {"navInstruction": True, "carState": True, "carControl": True}
    self.valid = dict(self.seen)
    self.recv_time = {"navInstruction": recv_time, "carState": recv_time, "carControl": recv_time}

  def __getitem__(self, key):
    if key == "navInstruction":
      return self._nav
    if key == "carState":
      return self._cs
    if key == "carControl":
      return type("CC", (), {"enabled": True, "cruiseControl": type("C", (), {"override": False})()})()
    raise KeyError(key)


def _desire_name(d: NavGuidedDesire) -> str:
  from openpilot.cereal import custom, log
  if d.turn_direction == custom.ModelDataV2SP.TurnDirection.turnLeft:
    return "turnLeft"
  if d.turn_direction == custom.ModelDataV2SP.TurnDirection.turnRight:
    return "turnRight"
  if d.lane_change_direction == log.LaneChangeDirection.left:
    return "laneChangeLeft"
  if d.lane_change_direction == log.LaneChangeDirection.right:
    return "laneChangeRight"
  return "none"


def _min_blend_source(nav_v: float, scc_vision_v: float, scc_map_v: float, cruise_v: float) -> str:
  targets = {
    "navGuided": nav_v,
    "sccVision": scc_vision_v,
    "sccMap": scc_map_v,
    "cruise": cruise_v,
  }
  return min(targets, key=lambda k: targets[k])


def run_synthetic(name: str, *,
                  mtype: str, modifier: str,
                  v0: float, distance0: float, cruise: float,
                  duration_s: float = 12.0,
                  brake_at_s: float | None = None,
                  freeze_nav_at_s: float | None = None,
                  trigger: NavGuidedTriggerMode = NavGuidedTriggerMode.AUTO,
                  scc_vision_v: float | None = None,
                  scc_map_v: float | None = None,
                  description: str = "") -> ScenarioResult:
  """Simulate a closed-form approach; distance coasts with v_ego."""
  result = ScenarioResult(name=name, description=description or name)

  # Params must be on — both controllers re-read NavGuidedDriving periodically
  try:
    from openpilot.common.params import Params
    params = Params()
    params.put_bool("NavGuidedDriving", True)
    params.put("NavGuidedTriggerMode", int(trigger))
    params.put("LaneTurnValue", 25.0)  # match TURN_DESIRE_MAX_SPEED so Auto can fire after slowdown
  except Exception:
    params = None

  slow = NavGuidedSlowdown()
  slow.enabled = True
  slow.trigger_mode = trigger
  slow.frame = 1
  desire = NavGuidedDesire()
  desire.enabled = True
  desire.trigger_mode = trigger
  desire.frame = 1

  scc_v = scc_vision_v if scc_vision_v is not None else cruise
  scc_m = scc_map_v if scc_map_v is not None else cruise

  v = float(v0)
  distance = float(distance0)
  raw_distance = float(distance0)
  t = 0.0
  n = int(duration_s / DT_MDL)
  prev_a = 0.0
  prev_desire = "none"
  pre_start_t = None
  frozen = False
  hz1 = max(1, int(round(1.0 / DT_MDL)))

  for i in range(n):
    brake = brake_at_s is not None and t >= brake_at_s
    if freeze_nav_at_s is not None and t >= freeze_nav_at_s:
      frozen = True
    # Advance raw distance on a 1 Hz cadence; hold recv_time between ticks so
    # DeadReckonedDistance coasts (mirrors navd). When frozen, keep publishing
    # the same raw + advancing recv (age-fresh but distance-stuck).
    if not frozen and i % hz1 == 0 and i > 0:
      raw_distance = max(0.0, raw_distance - v * 1.0)
    if frozen:
      pub_distance = distance0  # stuck value
      recv = 100.0 + t  # still "fresh" age — freeze guard must catch it
    else:
      pub_distance = raw_distance
      # Only advance recv_time on 1 Hz ticks; between ticks coast
      recv = 100.0 + float(i // hz1)

    distance = pub_distance
    cs = _CS(v_ego=v, brake_pressed=brake)
    nav = _Nav(mtype, modifier, pub_distance)
    sm = _FakeSM(nav, recv if not frozen else (100.0 + t), cs)

    # Keep feature latched even if Params re-read races the test prefix
    slow.enabled = True
    slow.trigger_mode = trigger
    desire.enabled = True
    desire.trigger_mode = trigger

    slow.update(sm, True, False, v, prev_a, cruise, now=100.0 + t)
    desire.update(cs, True, nav, nav_fresh=True, now=100.0 + t,
                  nav_recv_time=float(sm.recv_time["navInstruction"]))

    nav_v = slow.output_v_target if slow.is_active else cruise
    source = _min_blend_source(nav_v, scc_v, scc_m, cruise)
    result.blend_sources[source] = result.blend_sources.get(source, 0) + 1

    dname = _desire_name(desire)
    if prev_desire == "none" and dname != "none" and result.desire_rising_edge_t is None:
      result.desire_rising_edge_t = t
    prev_desire = dname

    if desire.chime_request or slow.chime_request:
      if result.pre_action_chime_t is None:
        result.pre_action_chime_t = t
        pre_start_t = t

    if slow.is_active and distance <= EXIT_HEAVY_DECEL_M + 1.0 and mtype in ("off ramp", "fork", "exit"):
      if result.heavy_decel_transition_t is None and distance <= EXIT_HEAVY_DECEL_M:
        result.heavy_decel_transition_t = t

    a_cmd = float(slow.output_a_target) if slow.is_active else 0.0
    jerk = (a_cmd - prev_a) / DT_MDL if i > 0 else 0.0
    result.peak_decel = min(result.peak_decel, a_cmd)
    result.peak_jerk = min(result.peak_jerk, jerk)
    prev_a = a_cmd

    result.frames.append(FrameSample(
      t=t, distance=float(desire.estimated_distance if desire.estimated_distance is not None else distance),
      v_ego=v, v_target=float(nav_v), a_target=a_cmd, source=source, desire=dname,
      pre_action_s=float(desire.pre_action_s or slow.pre_action_s),
      about_to_fire=bool(slow.about_to_fire or desire.pre_action_active),
      chime=bool(desire.chime_request or slow.chime_request),
      active=bool(slow.is_active),
    ))

    # Simple plant: follow commanded accel lightly
    if slow.is_active:
      v = max(0.0, v + a_cmd * DT_MDL)
    t += DT_MDL

  if pre_start_t is not None and result.desire_rising_edge_t is not None:
    result.pre_action_duration_s = result.desire_rising_edge_t - pre_start_t
  elif pre_start_t is not None:
    result.pre_action_duration_s = PRE_ACTION_S

  # Sanity notes
  if trigger == NavGuidedTriggerMode.AUTO and result.pre_action_chime_t is not None:
    if result.desire_rising_edge_t is None:
      if name in ("brake_tap", "stale_nav"):
        pass  # override / dropout expected to prevent fire
      else:
        result.ok = False
        result.notes.append("Auto countdown chimed but desire never rose (blocked / ended)")
    elif not (1.4 <= result.pre_action_duration_s <= 2.1):
      result.ok = False
      result.notes.append(f"pre-action duration {result.pre_action_duration_s:.2f}s outside 1.5–2.0s")
  if name in ("turn_urban", "exit75") and result.desire_rising_edge_t is None:
    result.ok = False
    result.notes.append(f"{name}: expected Auto desire rising edge")
  if name == "turn90" and result.peak_decel > -0.5:
    result.ok = False
    result.notes.append("turn90: expected meaningful pre-turn deceleration")
  if freeze_nav_at_s is not None:
    # After freeze + FROZEN_DIST_MAX_S, slowdown should release
    late = [f for f in result.frames if f.t > freeze_nav_at_s + 3.0]
    if late and any(f.active for f in late):
      result.ok = False
      result.notes.append("slowdown stayed active after frozen nav dropout")
    else:
      result.notes.append("fail-safe: released after frozen nav")
  if brake_at_s is not None:
    after = [f for f in result.frames if f.t >= brake_at_s and f.t < brake_at_s + 0.5]
    if any(f.desire != "none" for f in after):
      result.ok = False
      result.notes.append("desire stayed on during brake tap")
    else:
      result.notes.append("brake tap cleared desire instantly")

  return result


SCENARIOS = {
  "turn90": dict(
    mtype="turn", modifier="right", v0=55.0 * CV.MPH_TO_MS, distance0=200.0,
    cruise=55.0 * CV.MPH_TO_MS, duration_s=16.0,
    description="55 mph 90° intersection approach (decel ramp & peak jerk)",
  ),
  "turn_urban": dict(
    mtype="turn", modifier="right", v0=18.0 * CV.MPH_TO_MS, distance0=70.0,
    cruise=25.0 * CV.MPH_TO_MS, duration_s=10.0,
    description="18 mph urban right turn (Auto 1.5–2.0 s pre-action + chime)",
  ),
  "exit75": dict(
    mtype="off ramp", modifier="right", v0=75.0 * CV.MPH_TO_MS, distance0=380.0,
    cruise=75.0 * CV.MPH_TO_MS, duration_s=18.0,
    scc_vision_v=70.0 * CV.MPH_TO_MS,
    description="75 mph highway exit (EXIT_HEAVY_DECEL_M + Auto pre-action + min-blend)",
  ),
  "stale_nav": dict(
    mtype="turn", modifier="left", v0=18.0 * CV.MPH_TO_MS, distance0=80.0,
    cruise=25.0 * CV.MPH_TO_MS, duration_s=10.0, freeze_nav_at_s=2.0,
    description="stale/frozen nav dropout fail-safe",
  ),
  "brake_tap": dict(
    mtype="turn", modifier="left", v0=18.0 * CV.MPH_TO_MS, distance0=60.0,
    cruise=25.0 * CV.MPH_TO_MS, duration_s=8.0, brake_at_s=3.5,
    description="brake-tap before light clears Auto desire / pre-action",
  ),
}


def run_all_synthetic() -> list[ScenarioResult]:
  return [run_synthetic(name, **kwargs) for name, kwargs in SCENARIOS.items()]


def analyze_rlog(path: str) -> dict:
  """Best-effort steering-lag + Jetlink frame-time stats from a real rlog/qlog."""
  try:
    from openpilot.tools.lib.logreader import LogReader
  except Exception as e:
    return {"error": f"LogReader unavailable: {e}", "path": path}

  steering_angles = []
  desired_curvatures = []
  model_ts = []
  big_flags = []
  desire_edges = []
  prev_desire = None

  try:
    lr = LogReader(path)
  except Exception as e:
    return {"error": f"failed to open log: {e}", "path": path}

  for msg in lr:
    which = msg.which()
    if which == "carState":
      steering_angles.append((msg.logMonoTime, float(msg.carState.steeringAngleDeg)))
    elif which == "controlsState":
      desired_curvatures.append((msg.logMonoTime, float(msg.controlsState.desiredCurvature)))
    elif which == "modelV2":
      t = msg.logMonoTime * 1e-9
      model_ts.append(t)
      big = bool(getattr(msg.modelV2, "big", False)) if hasattr(msg.modelV2, "big") else False
      big_flags.append(big)
      desire = str(msg.modelV2.meta.desire) if hasattr(msg.modelV2, "meta") else "none"
      if prev_desire is not None and prev_desire in ("none", "None") and desire not in ("none", "None"):
        desire_edges.append({"t": t, "desire": desire, "big": big})
      prev_desire = desire

  out: dict = {"path": path, "n_modelV2": len(model_ts), "desire_rising_edges": desire_edges[:20]}

  if len(model_ts) > 2:
    dts = np.diff(model_ts)
    out["jetlink_frame_dt_ms"] = {
      "mean": float(np.mean(dts) * 1e3),
      "p50": float(np.median(dts) * 1e3),
      "p95": float(np.percentile(dts, 95) * 1e3),
      "max": float(np.max(dts) * 1e3),
    }
    if big_flags:
      out["modelV2_big_fraction"] = float(np.mean(big_flags))

  # Cross-correlate desired curvature → measured steer angle for lag estimate
  if len(desired_curvatures) > 50 and len(steering_angles) > 50:
    # Resample onto a common 100 Hz grid for a short window
    t0 = max(desired_curvatures[0][0], steering_angles[0][0]) * 1e-9
    t1 = min(desired_curvatures[-1][0], steering_angles[-1][0]) * 1e-9
    if t1 > t0 + 2.0:
      grid = np.arange(t0, t1, 0.01)
      k = np.interp(grid, [t * 1e-9 for t, _ in desired_curvatures], [v for _, v in desired_curvatures])
      a = np.interp(grid, [t * 1e-9 for t, _ in steering_angles], [v for _, v in steering_angles])
      # Predicted kinematic angle ≈ atan(k * L) * steer_ratio; use curvature magnitude vs angle magnitude
      k_n = (k - np.mean(k)) / (np.std(k) + 1e-9)
      a_n = (a - np.mean(a)) / (np.std(a) + 1e-9)
      max_lag = 80  # 0.8 s
      xcorr = np.correlate(a_n, k_n, mode="full")
      mid = len(k_n) - 1
      window = xcorr[mid:mid + max_lag + 1]
      lag_i = int(np.argmax(window))
      out["steering_lag_estimate_s"] = lag_i * 0.01
      out["steering_lag_xcorr_peak"] = float(window[lag_i])
      out["wheelbase_m"] = R1S_WHEELBASE_M

  return out


def _print_result(r: ScenarioResult) -> None:
  status = "OK" if r.ok else "FAIL"
  print(f"\n=== {r.name} [{status}] — {r.description}")
  print(f"  peak_decel={r.peak_decel:.3f} m/s²  peak_jerk={r.peak_jerk:.3f} m/s³")
  print(f"  pre_action_chime_t={r.pre_action_chime_t}  desire_rising_edge_t={r.desire_rising_edge_t}  "
        f"pre_action_duration_s={r.pre_action_duration_s:.3f}")
  print(f"  heavy_decel_transition_t={r.heavy_decel_transition_t}")
  print(f"  blend_sources={r.blend_sources}")
  for n in r.notes:
    print(f"  note: {n}")


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("rlogs", nargs="*", help="optional real rlog/qlog paths")
  p.add_argument("--scenario", default="all",
                 help=f"synthetic scenario name or 'all' ({', '.join(SCENARIOS)})")
  p.add_argument("--json", action="store_true", help="emit machine-readable JSON summary")
  p.add_argument("--list", action="store_true", help="list synthetic scenarios and exit")
  args = p.parse_args(argv)

  if args.list:
    for name, kw in SCENARIOS.items():
      print(f"{name}: {kw.get('description', '')}")
    return 0

  results: list[ScenarioResult] = []
  if args.scenario == "all":
    results = run_all_synthetic()
  elif args.scenario in SCENARIOS:
    results = [run_synthetic(args.scenario, **SCENARIOS[args.scenario])]
  else:
    print(f"unknown scenario: {args.scenario}", file=sys.stderr)
    return 2

  rlog_stats = [analyze_rlog(path) for path in args.rlogs]

  if args.json:
    payload = {
      "scenarios": [r.summary() for r in results],
      "rlogs": rlog_stats,
      "constants": {
        "PRE_ACTION_S": PRE_ACTION_S,
        "EXIT_HEAVY_DECEL_M": EXIT_HEAVY_DECEL_M,
        "EXIT_LC_MAX_M": EXIT_LC_MAX_M,
        "R1S_WHEELBASE_M": R1S_WHEELBASE_M,
        "V_CRUISE_UNSET": V_CRUISE_UNSET,
      },
    }
    print(json.dumps(payload, indent=2, default=str))
  else:
    for r in results:
      _print_result(r)
    for stats in rlog_stats:
      print(f"\n=== rlog {stats.get('path')}")
      for k, v in stats.items():
        if k == "path":
          continue
        print(f"  {k}: {v}")

  return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
  # Silence unused-import lint for helper symbols documented in the module docstring
  _ = (compute_nav_slowdown_target, slowdown_start_distance, math)
  raise SystemExit(main())
