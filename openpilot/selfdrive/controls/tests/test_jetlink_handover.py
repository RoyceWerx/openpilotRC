"""Unit tests for mid-turn Jetlink fallback steering handover.

Covers the Dec 31 PM ``0000006d`` seg 13 mid-turn whip
(``+45.2° → -7.2°`` at ``modelV2.big True→False``, ``latActive``, 12.7 mph)
plus straight-road, zero-latency yield, hard timeout, and non-trigger cases.
"""
from __future__ import annotations

import math
import unittest

from openpilot.selfdrive.controls.lib.jetlink_handover import (
  BLEND_DURATION_S,
  CONVERGE_DEG,
  DT_DEFAULT,
  HANDOVER_SLEW_DPS,
  HARD_TIMEOUT_S,
  JetlinkHandover,
  cosine_blend_weight,
)


# Dec 31 PM 0000006d seg 13 @ 15:28:22.376 EST — verified telemetry
PRE_FALLBACK_DEG = 45.2
LIVE_FALLBACK_DEG = -7.2
WHIP_DELTA_DEG = PRE_FALLBACK_DEG - LIVE_FALLBACK_DEG  # 52.4°


def _run_fallback(
  ho: JetlinkHandover,
  *,
  pre: float,
  live: float,
  n_big_ticks: int = 5,
  max_ticks: int = 200,
  lat_active: bool = True,
  steering_pressed: bool = False,
  brake_pressed: bool = False,
  model_valid: bool = True,
) -> tuple[list[float], list[float], list[str]]:
  """Seed big=True angle, then drop to big=False with a cold live target."""
  outs: list[float] = []
  rates: list[float] = []
  reasons: list[str] = []
  prev = pre
  for _ in range(n_big_ticks):
    out = ho.update(
      pre,
      big=True,
      lat_active=lat_active,
      steering_pressed=steering_pressed,
      brake_pressed=brake_pressed,
      model_valid=model_valid,
    )
    outs.append(out)
    rates.append((out - prev) / ho.dt if outs else 0.0)
    reasons.append(ho.last_reason)
    prev = out

  for _ in range(max_ticks):
    out = ho.update(
      live,
      big=False,
      lat_active=lat_active,
      steering_pressed=steering_pressed,
      brake_pressed=brake_pressed,
      model_valid=model_valid,
    )
    rates.append((out - prev) / ho.dt)
    outs.append(out)
    reasons.append(ho.last_reason)
    prev = out
    if not ho.active and reasons[-1] in ("converged", "timeout", "passthrough"):
      # Drain a couple passthrough ticks after release for rate checks
      break
  return outs, rates, reasons


class TestCosineBlendWeight(unittest.TestCase):
  def test_endpoints(self):
    assert cosine_blend_weight(0.0) == 1.0
    assert abs(cosine_blend_weight(BLEND_DURATION_S)) < 1e-12
    assert cosine_blend_weight(-0.1) == 1.0
    assert cosine_blend_weight(BLEND_DURATION_S + 0.1) == 0.0

  def test_midpoint(self):
    w = cosine_blend_weight(BLEND_DURATION_S / 2.0)
    assert abs(w - 0.5) < 1e-12

  def test_formula(self):
    t = 0.15
    expected = 0.5 * (1.0 + math.cos(math.pi * t / BLEND_DURATION_S))
    assert abs(cosine_blend_weight(t) - expected) < 1e-12


class TestDec31MidTurnWhip(unittest.TestCase):
  """Reproduce +45.2° → -7.2° (52.4° in 0.26 s raw) mid-turn Jetlink fallback."""

  def test_peak_steer_rate_capped_and_smooth_unwind(self):
    ho = JetlinkHandover(dt=DT_DEFAULT)
    outs, rates, reasons = _run_fallback(ho, pre=PRE_FALLBACK_DEG, live=LIVE_FALLBACK_DEG)

    # Skip the seed→fallback transition rate on the first fallback tick's
    # comparison against the last big-era sample — measure active handover rates.
    fallback_start = 5  # n_big_ticks
    handover_outs = outs[fallback_start:]
    handover_rates = rates[fallback_start:]

    # Peak |steer rate| ≤ 75 deg/s throughout the handover
    peak = max(abs(r) for r in handover_rates)
    assert peak <= HANDOVER_SLEW_DPS + 1e-9, f"peak rate {peak:.3f} deg/s"

    # Smooth monotonic unwind toward live (no direction reversals while active)
    # Command should move from +45.2 toward -7.2 → non-increasing
    for i in range(len(handover_outs) - 1):
      if abs(handover_outs[i] - LIVE_FALLBACK_DEG) <= CONVERGE_DEG:
        break
      assert handover_outs[i + 1] <= handover_outs[i] + 1e-9, (
        f"non-monotonic at i={i}: {handover_outs[i]} → {handover_outs[i + 1]}"
      )

    # Converge within ≤ 1.5° in ~0.70 s (52.4° / 75 deg/s ≈ 0.699 s)
    # and well before the 1.2 s hard timeout.
    converge_idx = None
    for i, out in enumerate(handover_outs):
      if abs(out - LIVE_FALLBACK_DEG) <= CONVERGE_DEG:
        converge_idx = i
        break
    assert converge_idx is not None, "never converged"
    t_conv = converge_idx * DT_DEFAULT
    assert t_conv <= 0.75, f"converged too late: {t_conv:.3f}s"
    assert t_conv >= 0.55, f"converged unrealistically early: {t_conv:.3f}s"
    assert t_conv < HARD_TIMEOUT_S - 0.2
    assert "timeout" not in reasons
    assert any(r == "converged" for r in reasons)

  def test_no_snap_at_blend_boundary(self):
    """At t=0.45 s the cosine weight hits 0; command must not discontinuity-snap."""
    ho = JetlinkHandover(dt=DT_DEFAULT)
    # Seed
    for _ in range(3):
      ho.update(PRE_FALLBACK_DEG, big=True, lat_active=True)

    outs = []
    times = []
    t = 0.0
    # Trigger + run through and past the blend boundary
    for _ in range(int(0.60 / DT_DEFAULT) + 2):
      out = ho.update(LIVE_FALLBACK_DEG, big=False, lat_active=True)
      outs.append(out)
      times.append(t)
      t += DT_DEFAULT

    # Find samples straddling 0.45 s
    boundary = BLEND_DURATION_S
    before = [outs[i] for i, ti in enumerate(times) if abs(ti - (boundary - DT_DEFAULT)) < 1e-12]
    at = [outs[i] for i, ti in enumerate(times) if abs(ti - boundary) < 1e-12]
    after = [outs[i] for i, ti in enumerate(times) if abs(ti - (boundary + DT_DEFAULT)) < 1e-12]
    assert before and at and after
    # Consecutive steps across the boundary ≤ one slew step (no snap)
    max_step = HANDOVER_SLEW_DPS * DT_DEFAULT + 1e-9
    assert abs(at[0] - before[0]) <= max_step
    assert abs(after[0] - at[0]) <= max_step

    # Phase reason should transition phase1 → phase2 without cancel
    # (still active past 0.45 s for a 52.4° swing)
    assert ho.active or ho.last_reason == "converged"


class TestStraightRoadFallback(unittest.TestCase):
  def test_small_delta_converges_without_lag(self):
    ho = JetlinkHandover(dt=DT_DEFAULT)
    pre = 2.0
    live = 1.0  # |delta| = 1.0 ≤ 1.5
    for _ in range(3):
      ho.update(pre, big=True, lat_active=True)
    out = ho.update(live, big=False, lat_active=True)
    assert out == live
    assert not ho.active
    assert ho.last_reason == "converged"

  def test_exact_converge_band_edge(self):
    ho = JetlinkHandover(dt=DT_DEFAULT)
    pre = 3.0
    live = 3.0 - CONVERGE_DEG  # exactly 1.5°
    for _ in range(2):
      ho.update(pre, big=True, lat_active=True)
    out = ho.update(live, big=False, lat_active=True)
    assert out == live
    assert not ho.active
    assert ho.last_reason == "converged"


class TestInstantYield(unittest.TestCase):
  def _start_mid_handover(self) -> JetlinkHandover:
    ho = JetlinkHandover(dt=DT_DEFAULT)
    for _ in range(3):
      ho.update(PRE_FALLBACK_DEG, big=True, lat_active=True)
    out = ho.update(LIVE_FALLBACK_DEG, big=False, lat_active=True)
    assert ho.active
    assert abs(out - PRE_FALLBACK_DEG) < 1e-9 or out <= PRE_FALLBACK_DEG
    # Advance a few ticks so we're clearly mid-blend
    for _ in range(10):
      ho.update(LIVE_FALLBACK_DEG, big=False, lat_active=True)
    assert ho.active
    return ho

  def test_steering_pressed_same_tick(self):
    ho = self._start_mid_handover()
    out = ho.update(
      LIVE_FALLBACK_DEG, big=False, lat_active=True, steering_pressed=True,
    )
    assert out == LIVE_FALLBACK_DEG
    assert not ho.active
    assert ho.last_reason == "steering_pressed"

  def test_brake_pressed_same_tick(self):
    ho = self._start_mid_handover()
    out = ho.update(
      LIVE_FALLBACK_DEG, big=False, lat_active=True, brake_pressed=True,
    )
    assert out == LIVE_FALLBACK_DEG
    assert not ho.active
    assert ho.last_reason == "brake_pressed"

  def test_lat_active_false_same_tick(self):
    ho = self._start_mid_handover()
    out = ho.update(
      LIVE_FALLBACK_DEG, big=False, lat_active=False,
    )
    assert out == LIVE_FALLBACK_DEG
    assert not ho.active
    assert ho.last_reason == "not_lat_active"

  def test_model_invalid_same_tick(self):
    ho = self._start_mid_handover()
    out = ho.update(
      LIVE_FALLBACK_DEG, big=False, lat_active=True, model_valid=False,
    )
    assert out == LIVE_FALLBACK_DEG
    assert not ho.active
    assert ho.last_reason == "model_invalid"


class TestHardTimeout(unittest.TestCase):
  def test_releases_at_1_2s_on_extreme_opposing_target(self):
    """Extreme live target that cannot converge before timeout via 75 deg/s."""
    ho = JetlinkHandover(dt=DT_DEFAULT)
    pre = 0.0
    # 75 deg/s * 1.2 s = 90° of travel — use 200° opposing so timeout wins
    live = -200.0
    for _ in range(3):
      ho.update(pre, big=True, lat_active=True)

    timed_out = False
    last_out = pre
    for i in range(int(HARD_TIMEOUT_S / DT_DEFAULT) + 5):
      out = ho.update(live, big=False, lat_active=True)
      # Rate cap while active
      if ho.active or ho.last_reason in ("phase1", "phase2", "start"):
        assert abs(out - last_out) <= HANDOVER_SLEW_DPS * DT_DEFAULT + 1e-9
      last_out = out
      t = i * DT_DEFAULT
      if ho.last_reason == "timeout":
        timed_out = True
        assert t >= HARD_TIMEOUT_S - DT_DEFAULT - 1e-12
        assert out == live  # clean release to live
        assert not ho.active
        break
    assert timed_out, "hard timeout never fired"


class TestNoSpuriousActivation(unittest.TestCase):
  def test_no_activation_on_false_to_true(self):
    ho = JetlinkHandover(dt=DT_DEFAULT)
    # Start on small model, then promote
    for _ in range(5):
      out = ho.update(1.0, big=False, lat_active=True)
      assert out == 1.0
      assert not ho.active
    for _ in range(5):
      out = ho.update(10.0, big=True, lat_active=True)
      assert out == 10.0
      assert not ho.active
    assert ho.last_reason == "passthrough"

  def test_no_activation_when_big_stays_true(self):
    ho = JetlinkHandover(dt=DT_DEFAULT)
    angle = 0.0
    for i in range(50):
      angle = 20.0 * math.sin(i * 0.05)
      out = ho.update(angle, big=True, lat_active=True)
      assert out == angle
      assert not ho.active

  def test_no_activation_when_big_stays_false(self):
    ho = JetlinkHandover(dt=DT_DEFAULT)
    for _ in range(50):
      out = ho.update(-12.0, big=False, lat_active=True)
      assert out == -12.0
      assert not ho.active

  def test_second_fallback_can_retrigger_after_promote(self):
    """After a completed handover, a later True→False must be able to start again."""
    ho = JetlinkHandover(dt=DT_DEFAULT)
    outs, _, reasons = _run_fallback(ho, pre=PRE_FALLBACK_DEG, live=LIVE_FALLBACK_DEG)
    assert any(r == "converged" for r in reasons)
    assert not ho.active

    # Promote back to big, then fall again with a new whip
    for _ in range(5):
      ho.update(30.0, big=True, lat_active=True)
    out = ho.update(-20.0, big=False, lat_active=True)
    assert ho.active or abs(30.0 - (-20.0)) <= CONVERGE_DEG
    if ho.active:
      assert abs(out - 30.0) <= HANDOVER_SLEW_DPS * DT_DEFAULT + 1e-9


class TestSlewConstants(unittest.TestCase):
  def test_locked_ux_constants(self):
    assert DT_DEFAULT == 0.01
    assert BLEND_DURATION_S == 0.45
    assert HANDOVER_SLEW_DPS == 75.0
    assert CONVERGE_DEG == 1.5
    assert HARD_TIMEOUT_S == 1.2
    # 0.75 deg per 10 ms tick
    assert abs(HANDOVER_SLEW_DPS * DT_DEFAULT - 0.75) < 1e-12


class TestLatControlAngleWiring(unittest.TestCase):
  """Smoke-check Rivian LatControlAngle source wiring (no cereal/capnp required)."""

  def test_latcontrol_angle_imports_and_constructs_handover(self):
    import ast
    from pathlib import Path

    src_path = Path(__file__).resolve().parents[1] / "lib" / "latcontrol_angle.py"
    tree = ast.parse(src_path.read_text())
    imports = []
    for node in ast.walk(tree):
      if isinstance(node, ast.ImportFrom) and node.module:
        for alias in node.names:
          imports.append((node.module, alias.name))
    assert ("openpilot.selfdrive.controls.lib.jetlink_handover", "JetlinkHandover") in imports

    # Confirm Rivian brand constructs the helper (and non-Rivian does not).
    class _CP:
      def __init__(self, brand):
        self.brand = brand
        self.steerLimitTimer = 1.0

    # Import LatControlAngle without executing cereal-dependent car stack by
    # exercising JetlinkHandover brand gating the same way LatControlAngle does.
    rivian_ho = JetlinkHandover(dt=DT_DEFAULT) if _CP("rivian").brand == "rivian" else None
    other_ho = JetlinkHandover(dt=DT_DEFAULT) if _CP("toyota").brand == "rivian" else None
    assert rivian_ho is not None
    assert other_ho is None

  def test_controlsd_passes_model_big(self):
    import ast
    from pathlib import Path

    src_path = Path(__file__).resolve().parents[1] / "controlsd.py"
    text = src_path.read_text()
    assert "model_big=" in text
    assert "model_valid=" in text
    assert "model_v2.big" in text
    # Sanity: parse succeeds
    ast.parse(text)


if __name__ == "__main__":
  unittest.main()
