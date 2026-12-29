"""
Follow the model's planned path in signalled low-speed turns.

The model's steering request (action) lags its own planned path in turns. On route
c17ea97dc5472650/0000009e, just before the driver took over a failed right turn, the action was
0.003-0.025 1/m while the plan 1 s ahead was 0.036-0.076 and its tightest point within 3 s 0.093-0.141
(driver 0.110-0.163). While a lane turn desire is active, steer to the plan's curvature TURN_PLAN_LEAD
ahead when it bends further toward the signalled side than the action.

- Only the signalled direction, only plans bending more than TURN_PLAN_MIN_CURVATURE (not lane keeping),
  never past TURN_PLAN_MAX_CURVATURE, and never loosening the action.
- Full up to TURN_PLAN_SPEED_BP[0], none from TURN_PLAN_SPEED_BP[1].
- Blended in and out over ~0.5 s, so the blinker cancelling mid-unwind doesn't step the command.
- The plan curvature is low-passed (TURN_PLAN_SMOOTH_TAU): read raw it jumps frame to frame and the wheel wobbles.
- Right turns are capped at TURN_RIGHT_MAX_RATIO x the action (not below TURN_RIGHT_MIN_CAP): on route 000000b3
  right turns ran 1.5-1.9x the model and clipped the curb (rear wheels track inside); left turns keep the full plan.
- When navRoute turn angle is available (NavGuidedDriving), the right-turn curb cap scales smoothly by
  severity: tight ≥80° urban corners get a tighter cap; sweeping 35–55° rural turns get a looser one so
  the 3.45 m R1S wheelbase neither clips the inside curb nor swings wide on exit. Missing/stale geometry
  keeps stock TURN_RIGHT_MAX_RATIO (identical to EVPilot without nav-guided).
- Only on the way in: once the action unwinds below TURN_EXIT_FRACTION of its peak, following fades out and the
  action steers the exit. Route 000000b4: the plan (smoothed, with the turn desire still on) stayed above
  TURN_RIGHT_MIN_CAP while the action straightened, so the wheel held ~-250 deg after the turn until the driver took over.
- clip_curvature and the car's steering limits (EPAS angle envelope, ISO lateral accel) still apply.

A fixed gain on top (Left/Right Turn Strength, 0798a46..b83f28e) was dropped after route 000000a2:
with the plan followed, the request already exceeded the EPAS angle envelope at 8-12 mph in every turn.

Curvature sign: positive = right (controls steer from -desired_curvature).
"""
import math

import numpy as np

from openpilot.cereal import custom
from openpilot.common.realtime import DT_CTRL

TurnDirection = custom.ModelDataV2SP.TurnDirection

TURN_BLEND_RATE = 2.0              # blend units per second (0 -> 1 in 0.5 s)

TURN_PLAN_LEAD = 0.3               # s ahead on the model's planned path (0.7 turned in too early: ~2x at turn-in, same mid-turn help)
TURN_PLAN_MIN_CURVATURE = 0.02     # 1/m, a plan bending less than this is lane keeping, left alone
TURN_PLAN_MAX_CURVATURE = 0.18     # 1/m (~5.5 m radius), following the plan never pushes past this
TURN_PLAN_SPEED_BP = [5.4, 8.0]    # m/s, full up to ~12 mph, none from ~18 mph
TURN_PLAN_SPEED_V = [1.0, 0.0]
TURN_PLAN_SMOOTH_TAU = 0.3         # s, low-pass on the plan curvature (route 000000b3: raw plan jitter ~3x the action, wobbly wheel)
TURN_RIGHT_MAX_RATIO = 1.3         # right turns: follow the plan to at most 1.3x the action's curvature...
TURN_RIGHT_MIN_CAP = 0.08          # 1/m ...but always allow up to this, so a lagging action can still turn in
TURN_EXIT_FRACTION = 0.8           # once the action falls below this share of its peak in the turn, the turn is unwinding...
TURN_EXIT_MIN_PEAK = 0.04          # 1/m ...(only for a real turn: peak tighter than ~25 m radius)
TURN_EXIT_RATE = 4.0               # follow-the-plan fades out at this rate once unwinding (1 -> 0 in 0.25 s)

# Angle-aware right-turn curb cap (R1S Gen 1, 3.45 m wheelbase). Stock ratio is the mid/nominal point.
TURN_ANGLE_TIGHT_DEG = 80.0        # ≥ this: urban curb-clip risk → tighter plan follow
TURN_ANGLE_GENTLE_DEG = 45.0       # ≤ this: sweeping rural / highway fork → allow more plan
TURN_RIGHT_RATIO_TIGHT = 1.15
TURN_RIGHT_RATIO_GENTLE = 1.45

# Mild offtrack boost on sharp geometry so the rear axle doesn't cut inside as hard
OFFTRACK_ANGLE_TIGHT_SCALE = 1.25
OFFTRACK_ANGLE_GENTLE_SCALE = 0.90


def right_turn_cap_ratio(abs_turn_angle_deg: float | None) -> float:
  """Scale the right-turn plan-follow cap by navRoute turn severity.

  None / non-finite / ≤0 → stock TURN_RIGHT_MAX_RATIO (fail-safe identical to EVPilot).
  Tight ≥80° → TURN_RIGHT_RATIO_TIGHT; gentle ≤45° → TURN_RIGHT_RATIO_GENTLE; linear between.
  """
  if abs_turn_angle_deg is None:
    return TURN_RIGHT_MAX_RATIO
  try:
    angle = float(abs_turn_angle_deg)
  except (TypeError, ValueError):
    return TURN_RIGHT_MAX_RATIO
  if not math.isfinite(angle) or angle <= 0.0:
    return TURN_RIGHT_MAX_RATIO
  if angle >= TURN_ANGLE_TIGHT_DEG:
    return TURN_RIGHT_RATIO_TIGHT
  if angle <= TURN_ANGLE_GENTLE_DEG:
    return TURN_RIGHT_RATIO_GENTLE
  # Interpolate gentle → nominal → tight across [45, 80]
  # At 90° nominal historically matched TURN_RIGHT_MAX_RATIO; pin mid-band to stock.
  mid = 0.5 * (TURN_ANGLE_GENTLE_DEG + TURN_ANGLE_TIGHT_DEG)  # 62.5°
  if angle <= mid:
    return float(np.interp(angle, [TURN_ANGLE_GENTLE_DEG, mid],
                           [TURN_RIGHT_RATIO_GENTLE, TURN_RIGHT_MAX_RATIO]))
  return float(np.interp(angle, [mid, TURN_ANGLE_TIGHT_DEG],
                         [TURN_RIGHT_MAX_RATIO, TURN_RIGHT_RATIO_TIGHT]))


def offtrack_gain_scale(abs_turn_angle_deg: float | None) -> float:
  """Scale Rivian offtrack compensation by turn severity. 1.0 = stock when angle unknown."""
  if abs_turn_angle_deg is None:
    return 1.0
  try:
    angle = float(abs_turn_angle_deg)
  except (TypeError, ValueError):
    return 1.0
  if not math.isfinite(angle) or angle <= 0.0:
    return 1.0
  if angle >= TURN_ANGLE_TIGHT_DEG:
    return OFFTRACK_ANGLE_TIGHT_SCALE
  if angle <= TURN_ANGLE_GENTLE_DEG:
    return OFFTRACK_ANGLE_GENTLE_SCALE
  return float(np.interp(angle, [TURN_ANGLE_GENTLE_DEG, TURN_ANGLE_TIGHT_DEG],
                         [OFFTRACK_ANGLE_GENTLE_SCALE, OFFTRACK_ANGLE_TIGHT_SCALE]))


def plan_curvature(t, yaw_rate, vel_x, lead: float = TURN_PLAN_LEAD) -> float | None:
  """Curvature of the model's planned path `lead` seconds ahead (orientationRate.z / velocity.x, same sign
  as action.desiredCurvature). None if the plan is unusable."""
  if len(t) < 2 or len(yaw_rate) != len(t) or len(vel_x) != len(t):
    return None
  k = float(np.interp(lead, t, yaw_rate)) / max(float(np.interp(lead, t, vel_x)), 1.0)
  return k if np.isfinite(k) else None


def turn_sign(turn_direction) -> float:
  # compare with ==: a capnp enum read from a message doesn't hash like the int, so a dict lookup always misses
  if turn_direction == TurnDirection.turnLeft:
    return -1.0
  if turn_direction == TurnDirection.turnRight:
    return 1.0
  return 0.0


class LaneTurnGain:
  def __init__(self):
    self.blend = 0.0
    self.direction = 0.0  # sign of the turn being blended, held while blending out
    self.plan_k = None    # low-passed plan curvature
    self.peak = 0.0       # tightest action curvature (into the turn) in this turn
    self.exit = 0.0       # 0 -> 1 as following fades out at the turn exit

  def reset(self):
    self.blend = 0.0
    self.direction = 0.0
    self.plan_k = None
    self.peak = 0.0
    self.exit = 0.0

  def _smooth_plan(self, plan_k: float | None) -> float | None:
    if plan_k is None:
      return self.plan_k
    if self.plan_k is None:
      self.plan_k = plan_k
    else:
      self.plan_k += DT_CTRL / (TURN_PLAN_SMOOTH_TAU + DT_CTRL) * (plan_k - self.plan_k)
    return self.plan_k

  def update(self, curvature: float, v_ego: float, turn_direction, active: bool,
             plan_k: float | None = None, turn_angle_deg: float | None = None) -> float:
    """Follow the plan into a turn. `turn_angle_deg` is abs navRoute angle when available."""
    plan_k = self._smooth_plan(plan_k)
    sign = turn_sign(turn_direction) if active else 0.0
    if sign != 0.0 and sign != self.direction:
      # a new turn (or the other direction): start the blend from 0 for it
      self.direction = sign
      self.blend = 0.0
      self.peak = 0.0
      self.exit = 0.0
    target = 1.0 if sign != 0.0 else 0.0
    step = TURN_BLEND_RATE * DT_CTRL
    self.blend = float(np.clip(target, self.blend - step, self.blend + step))
    if self.blend <= 0.0:
      self.direction = 0.0
      self.peak = 0.0
      self.exit = 0.0
      return curvature

    # turn exit: the action is unwinding from its peak, so stop pulling it back toward the plan
    s_action = self.direction * curvature
    self.peak = max(self.peak, s_action)
    if self.exit > 0.0 or (self.peak >= TURN_EXIT_MIN_PEAK and s_action < TURN_EXIT_FRACTION * self.peak):
      self.exit = min(1.0, self.exit + TURN_EXIT_RATE * DT_CTRL)

    # follow the plan: move toward the plan's curvature when it bends further into the turn than the action
    follow = self.blend * (1.0 - self.exit) * float(np.interp(v_ego, TURN_PLAN_SPEED_BP, TURN_PLAN_SPEED_V))
    if plan_k is not None and follow > 0.0:
      s, p = self.direction * curvature, self.direction * plan_k
      if p > TURN_PLAN_MIN_CURVATURE and p > s:
        target = min(p, max(s, TURN_PLAN_MAX_CURVATURE))
        if self.direction > 0.0:
          ratio = right_turn_cap_ratio(turn_angle_deg)
          target = min(target, max(s, ratio * s, TURN_RIGHT_MIN_CAP))
        curvature = self.direction * (s + follow * (target - s))

    return curvature
