import math
import time

from openpilot.cereal import log, custom
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeController, AutoLaneChangeMode
from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_desire import LaneTurnController
from openpilot.sunnypilot.selfdrive.controls.lib.nav_guided.desire import NavGuidedDesire, EXIT_BEARING_STARTED_FRAC

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection
TurnDirection = custom.ModelDataV2SP.TurnDirection

LANE_CHANGE_SPEED_MIN = 20 * CV.MPH_TO_MS
LANE_CHANGE_TIME_MAX = 10.
LANE_CHANGE_START_TIME = 0.5

# The model only sees a turn desire on its rising edge, and forgets it ~6.5 s later,
# so a turn signalled early (approaching, waiting at a light, lining up) is dropped
# before the truck gets there. Re-send it until the truck has actually turned: wheel
# near centre, and the heading hasn't changed TURN_STARTED_HEADING toward the signal
# yet. A pulse once the truck has turned reads as a request for another turn.
# Lining up before a turn moves the wheel 75-80 deg but the heading only ~5-15 deg.
# Early in a turn the heading lags the wheel (the pulses that caused phantom turns on
# route 0000009c fired at 14-29 deg heading but 166-237 deg wheel), so the wheel limit
# is what keeps pulses out of a turn; the heading latch covers the wheel coming back
# to centre after the turn with the blinker still on.
TURN_REPULSE_MAX_ANGLE = 30.                    # deg
TURN_REPULSE_INTERVAL = 60                      # model frames (3 s), keeps the pulse well under the ~6.5 s forget time
TURN_STARTED_HEADING = math.radians(30.)        # rad, latched until the turn desire ends
TURN_STARTED_ANGLE = 150.                       # deg, a wheel this far is a real turn (lining up reaches ~80), also latched
TURN_HEADING_STEER_RATIO = 15.2                 # kinematic heading estimate (R1), a rough latch only
TURN_HEADING_WHEELBASE = 3.45                   # m
# After a completed turn (started latch tripped, then the blinker went off), a blinker
# that comes back on within TURN_COOLDOWN gets no turn desire for that whole blinker
# episode: route 2e5e/00000057 488.5 s, blinker back on 1.5 s after a right turn sent
# the truck toward the next side street. Lane changes are unaffected.
TURN_COOLDOWN = 5.                              # s

# Live IMU yaw (deviceMotion / livePose): keep EXIT_BEARING_* accurate on tight
# low-speed turns and wet pavement where tire slip skews kinematic steer integration.
# Fall back to kinematic / GPS whenever pose is missing, stale, or invalid.
LIVE_POSE_STALE_S = 0.5
LIVE_POSE_YAW_MAX = 2.5  # rad/s sanity clamp (~143 deg/s)
# Complementary GPS bearing anchor for TurnHeadingTracker (between 1–5 Hz fixes).
GPS_BEARING_MIN_SPEED = 2.0          # m/s — below this GPS bearing is noisy
GPS_BEARING_MAX_ACC_DEG = 15.0       # good bearingAccuracyDeg upper bound
GPS_HEADING_BLEND = 0.25             # gentle pull toward fresh GPS when IMU is integrating
TURN_HEADING_DT_MAX = 0.25           # s — clamp integration dt


def _wrap_pi(a: float) -> float:
  """Wrap radians to (-π, π]."""
  return (a + math.pi) % (2.0 * math.pi) - math.pi


def compass_bearing_to_left_heading(bearing_deg: float) -> float:
  """Compass bearing (CW from north, deg) → left-positive heading (CCW from north, rad).

  Device/IMU yaw_rate.z is +left (right-hand, z-up). Compass bearing increases
  on a right turn, so the left-positive heading is the negation.
  """
  return _wrap_pi(-math.radians(float(bearing_deg)))


def live_pose_yaw_rate(live_pose, *, now: float | None = None,
                       recv_time: float | None = None,
                       max_age: float = LIVE_POSE_STALE_S) -> float | None:
  """Extract device-frame yaw rate (rad/s, + = left) from livePose/deviceMotion.

  Accepts DeviceMotion (angularVelocityDevice.z + .valid) or LiveLocationKalman
  (angularVelocityDevice.value[2] + .valid). Returns None when missing/stale/invalid.
  """
  if live_pose is None:
    return None
  try:
    inputs_ok = bool(getattr(live_pose, "inputsOK", True))
    posenet_ok = bool(getattr(live_pose, "posenetOK", True))
    sensors_ok = bool(getattr(live_pose, "sensorsOK", True))
    if not (inputs_ok and posenet_ok and sensors_ok):
      return None
  except Exception:
    return None

  if recv_time is not None:
    age = (now if now is not None else time.monotonic()) - float(recv_time)
    if age < 0.0 or age > max_age:
      return None

  try:
    ang = live_pose.angularVelocityDevice
  except Exception:
    return None

  try:
    if hasattr(ang, "z"):
      if not bool(getattr(ang, "valid", False)):
        return None
      yaw = float(ang.z)
    else:
      if not bool(getattr(ang, "valid", False)):
        return None
      value = list(getattr(ang, "value", []) or [])
      if len(value) < 3:
        return None
      yaw = float(value[2])
  except Exception:
    return None

  if not math.isfinite(yaw) or abs(yaw) > LIVE_POSE_YAW_MAX:
    return None
  return yaw


def kinematic_yaw_rate(v_ego: float, steering_angle_deg: float) -> float:
  """Bicycle-model yaw rate (rad/s, + = left) for R1S 3.45 m wheelbase."""
  return v_ego * math.tan(math.radians(steering_angle_deg) / TURN_HEADING_STEER_RATIO) / TURN_HEADING_WHEELBASE


class TurnHeadingTracker:
  """20 Hz yaw-rate fusion into cumulative turn_heading with GPS bearing anchor.

  Primary: integrate livePose / deviceMotion yaw_rate (+left) between 1–5 Hz GPS
  fixes so exit-bearing completion stays accurate on slow 90° turns. Secondary:
  gently correct gyro drift against fresh GPS bearing when v_ego ≥ 2 m/s and
  bearingAccuracyDeg is good. Fail-safe: missing/stale/invalid livePose → GPS
  deltas (or kinematic yaw) with zero errors.
  """

  def __init__(self):
    self.turn_heading = 0.0  # rad turned toward the signalled side
    self._abs_heading = None  # left-positive absolute heading (rad), or None
    self._heading0 = None     # absolute heading at turn start
    self._last_gps_bearing_deg = None
    self._last_t = None
    self._active = False

  def reset(self) -> None:
    self.turn_heading = 0.0
    self._abs_heading = None
    self._heading0 = None
    self._last_gps_bearing_deg = None
    self._last_t = None
    self._active = False

  def seed(self, turn_heading_rad: float, turn_sign: float) -> None:
    """Resume from an existing cumulative turn_heading (tests / mid-turn)."""
    th = max(0.0, float(turn_heading_rad))
    self._active = True
    self.turn_heading = th
    self._heading0 = 0.0
    # Reconstruct absolute heading so further integration stays continuous
    self._abs_heading = float(turn_sign) * th
    self._last_gps_bearing_deg = None

  @staticmethod
  def _gps_ok(gps_bearing_deg, gps_bearing_acc_deg, v_ego: float) -> bool:
    if gps_bearing_deg is None or not math.isfinite(float(gps_bearing_deg)):
      return False
    if v_ego < GPS_BEARING_MIN_SPEED:
      return False
    if gps_bearing_acc_deg is None:
      return False
    try:
      acc = float(gps_bearing_acc_deg)
    except (TypeError, ValueError):
      return False
    return math.isfinite(acc) and 0.0 < acc <= GPS_BEARING_MAX_ACC_DEG

  def update(self, *, turn_sign: float, dt: float,
             yaw_rate: float | None = None,
             gps_bearing_deg: float | None = None,
             gps_bearing_acc_deg: float | None = None,
             v_ego: float = 0.0,
             now: float | None = None) -> float:
    """Advance turn_heading. `turn_sign`: +1 left, −1 right. Returns turn_heading."""
    if not self._active:
      self._active = True
      self.turn_heading = 0.0
      self._heading0 = None
      self._abs_heading = None
      self._last_gps_bearing_deg = None

    dt_clamped = float(dt) if math.isfinite(dt) else DT_MDL
    if not (0.0 < dt_clamped <= TURN_HEADING_DT_MAX):
      dt_clamped = DT_MDL

    gps_ok = self._gps_ok(gps_bearing_deg, gps_bearing_acc_deg, v_ego)
    gps_heading = compass_bearing_to_left_heading(gps_bearing_deg) if gps_ok else None
    bearing_changed = False
    if gps_ok and gps_bearing_deg is not None:
      bearing = float(gps_bearing_deg)
      if self._last_gps_bearing_deg is None:
        bearing_changed = True
      else:
        bearing_changed = abs(_wrap_pi(math.radians(bearing - self._last_gps_bearing_deg))) > 1e-4

    # 20 Hz yaw integration (IMU or kinematic caller-supplied rate)
    if yaw_rate is not None and math.isfinite(yaw_rate):
      if self._abs_heading is None:
        # Prefer GPS seed when the first sample arrives with a fix
        if gps_heading is not None:
          self._abs_heading = gps_heading
          self._heading0 = gps_heading
          self._last_gps_bearing_deg = float(gps_bearing_deg)
        else:
          self._abs_heading = 0.0
          self._heading0 = 0.0
      self._abs_heading = _wrap_pi(self._abs_heading + float(yaw_rate) * dt_clamped)
      if self._heading0 is None:
        self._heading0 = self._abs_heading

    # GPS complementary anchor when a fresh fix arrives.
    # With live IMU/kinematic yaw: gentle blend corrects slow gyro bias.
    # With no usable yaw (livePose down + zero steer): snap to GPS (legacy path).
    if gps_ok and gps_heading is not None and bearing_changed:
      bearing = float(gps_bearing_deg)
      using_yaw = yaw_rate is not None and math.isfinite(yaw_rate) and abs(float(yaw_rate)) > 1e-4
      if self._abs_heading is None or self._heading0 is None:
        self._abs_heading = gps_heading
        self._heading0 = gps_heading
      elif using_yaw:
        err = _wrap_pi(gps_heading - self._abs_heading)
        self._abs_heading = _wrap_pi(self._abs_heading + GPS_HEADING_BLEND * err)
      else:
        # 100% GPS-only fail-safe — no false stall when IMU is gone
        self._abs_heading = gps_heading
        if self._heading0 is None:
          self._heading0 = gps_heading
      self._last_gps_bearing_deg = bearing
    elif gps_ok and gps_heading is not None and self._last_gps_bearing_deg is None:
      self._last_gps_bearing_deg = float(gps_bearing_deg)

    if self._abs_heading is not None and self._heading0 is not None:
      delta = turn_sign * _wrap_pi(self._abs_heading - self._heading0)
      self.turn_heading = max(0.0, float(delta))

    self._last_t = now
    return self.turn_heading

TURN_DESIRES = {
  TurnDirection.none: log.Desire.none,
  TurnDirection.turnLeft: log.Desire.turnLeft,
  TurnDirection.turnRight: log.Desire.turnRight,
}

class DesireHelper:
  def __init__(self):
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
    self.prev_one_blinker = False
    self.prev_steering_pressed = False
    self.steering_pressed = False
    self.desire = log.Desire.none
    self.alc = AutoLaneChangeController(self)
    self.lane_turn_controller = LaneTurnController(self)
    self.nav_guided = NavGuidedDesire()
    self.lane_turn_direction = TurnDirection.none
    self.turn_frames = 0
    self.turn_repulse = 98  # set by modeld from the desire history length
    self.turn_started = False
    self.turn_heading = 0.0  # rad turned toward the signalled side since the turn desire came on
    self.turn_cooldown = 0.0  # s left in which a new blinker gets no turn desire
    self.turn_suppressed = False  # this blinker episode came on during the cooldown
    self.prev_turn_signalled = False
    self._turn_heading_tracker = TurnHeadingTracker()

  @staticmethod
  def get_lane_change_direction(CS):
    return LaneChangeDirection.left if CS.leftBlinker else LaneChangeDirection.right

  def update(self, carstate, lateral_active, lane_change_prob, left_edge_detected=False, right_edge_detected=False,
             nav_instruction=None, nav_fresh: bool = False, nav_recv_time: float | None = None,
             nav_geometry=None, live_pose=None, live_pose_recv_time: float | None = None,
             live_pose_now: float | None = None,
             gps_bearing_deg: float | None = None,
             gps_bearing_acc_deg: float | None = None):
    self.alc.update_params()
    self.lane_turn_controller.update_params()
    v_ego = carstate.vEgo
    one_blinker = carstate.leftBlinker != carstate.rightBlinker
    below_lane_change_speed = v_ego < LANE_CHANGE_SPEED_MIN

    # only count steering presses that start after engaging
    self.steering_pressed = lateral_active and carstate.steeringPressed and (self.steering_pressed or not self.prev_steering_pressed)
    self.prev_steering_pressed = carstate.steeringPressed

    # Lane turn controller update (blinker-based, stock EVPilot path)
    self.lane_turn_controller.update_lane_turn(blindspot_left=carstate.leftBlindspot, blindspot_right=carstate.rightBlindspot,
                                               left_blinker=carstate.leftBlinker, right_blinker=carstate.rightBlinker, v_ego=v_ego)
    self.lane_turn_direction = self.lane_turn_controller.get_turn_direction()

    # Nav-guided turns / exit lane changes (same DesireHelper → modeld path for Jetlink + fallback)
    self.nav_guided.update(
      carstate, lateral_active, nav_instruction,
      blindspot_left=carstate.leftBlindspot, blindspot_right=carstate.rightBlindspot,
      left_edge=left_edge_detected, right_edge=right_edge_detected,
      nav_fresh=nav_fresh,
      turn_heading_rad=self.turn_heading,
      nav_recv_time=nav_recv_time,
      geometry=nav_geometry,
    )
    if self.nav_guided.turn_direction != TurnDirection.none:
      # Nav turn overrides blinker lane-turn when both agree or nav is Auto
      self.lane_turn_direction = self.nav_guided.turn_direction
    elif (
      self.nav_guided.turn_complete and
      self.nav_guided.completed_turn_direction != TurnDirection.none and
      self.lane_turn_direction == self.nav_guided.completed_turn_direction
    ):
      # Exit-bearing complete: release blinker-held LaneTurnController desire so
      # blinker-confirm doesn't over-hold on the 3.45 m-wheelbase R1S. Stock
      # LaneTurnController behavior is unchanged when nav-guided is off / not
      # guiding this turn; TURN_COOLDOWN still arms via turn_started below.
      self.lane_turn_direction = TurnDirection.none

    self.turn_cooldown = max(0., self.turn_cooldown - DT_MDL)
    turn_signalled = self.lane_turn_direction != TurnDirection.none
    if not turn_signalled:
      self.turn_suppressed = False
    elif not self.prev_turn_signalled and self.turn_cooldown > 0.:
      self.turn_suppressed = True
    self.prev_turn_signalled = turn_signalled
    if self.turn_suppressed:
      self.lane_turn_direction = TurnDirection.none

    # Nav Auto exit LC: treat as a virtual blinker for the state machine
    nav_lc = self.nav_guided.lane_change_direction
    nav_lc_active = nav_lc != LaneChangeDirection.none
    effective_one_blinker = one_blinker or nav_lc_active
    if nav_lc_active and not one_blinker:
      # Auto mode: no physical blinker; keep direction from nav
      effective_blinker_direction = nav_lc
    else:
      effective_blinker_direction = self.get_lane_change_direction(carstate) if one_blinker else LaneChangeDirection.none

    if not lateral_active or self.lane_change_timer > LANE_CHANGE_TIME_MAX or self.alc.lane_change_set_timer == AutoLaneChangeMode.OFF:
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.lane_change_timer = 0.0
    else:
      # Rising edge: physical blinker OR Auto nav exit entering the window
      blinker_rising = effective_one_blinker and not self.prev_one_blinker
      if self.lane_change_state == LaneChangeState.off and blinker_rising and not below_lane_change_speed:
        self.lane_change_state = LaneChangeState.preLaneChange
        self.lane_change_timer = 0.0
        self.lane_change_direction = effective_blinker_direction if effective_blinker_direction != LaneChangeDirection.none else nav_lc

      elif self.lane_change_state == LaneChangeState.preLaneChange:
        if one_blinker:
          self.lane_change_direction = self.get_lane_change_direction(carstate)
        elif nav_lc_active:
          self.lane_change_direction = nav_lc

        torque_applied = self.steering_pressed and \
                         ((carstate.steeringTorque > 0 and self.lane_change_direction == LaneChangeDirection.left) or
                          (carstate.steeringTorque < 0 and self.lane_change_direction == LaneChangeDirection.right))

        blindspot_detected = ((carstate.leftBlindspot and self.lane_change_direction == LaneChangeDirection.left) or
                              (carstate.rightBlindspot and self.lane_change_direction == LaneChangeDirection.right))

        edge_detected = ((left_edge_detected and self.lane_change_direction == LaneChangeDirection.left) or
                         (right_edge_detected and self.lane_change_direction == LaneChangeDirection.right))

        self.alc.update_lane_change(blindspot_detected, edge_detected, carstate.brakePressed, torque_applied)

        # Nav Auto exit only: never bypass ALC in blinker-confirm, and never
        # re-fire after a completed LC while still inside the exit window.
        nav_auto = (
          nav_lc_active and self.nav_guided.auto_lane_change and
          not self.alc.lane_change_blocked and not self.alc.prev_lane_change
        )

        if not effective_one_blinker or below_lane_change_speed:
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
          self.lane_change_timer = 0.0
        elif (torque_applied or self.alc.auto_lane_change_allowed or nav_auto) and not self.alc.lane_change_blocked:
          self.lane_change_state = LaneChangeState.laneChangeStarting
          self.lane_change_timer = 0.0
          # Latch immediately so a return to preLaneChange in the same exit
          # window cannot chain a second nav Auto LC toward the shoulder.
          # prev_lane_change also gates nav_auto while ALC remembers the episode.
          if nav_lc_active:
            self.nav_guided.mark_exit_lc_done()

      elif self.lane_change_state == LaneChangeState.laneChangeStarting:
        self.lane_change_timer += DT_MDL

        if lane_change_prob < 0.02 and self.lane_change_timer >= LANE_CHANGE_START_TIME:
          self.lane_change_timer = 0.0
          # After a nav exit LC, go off unless a physical blinker is still held
          # (stock preLaneChange). nav_guided already latched exit_lc_done on start,
          # so Auto will not re-enter via a virtual blinker inside the same window.
          if one_blinker:
            self.lane_change_state = LaneChangeState.preLaneChange
            self.lane_change_direction = self.get_lane_change_direction(carstate)
          else:
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none

    self.prev_one_blinker = effective_one_blinker and lateral_active

    if self.lane_turn_direction != TurnDirection.none:
      self.turn_frames += 1
      turn_sign = 1. if self.lane_turn_direction == TurnDirection.turnLeft else -1.  # steering angle + = left
      # Prefer live IMU yaw when valid/fresh; fall back to kinematic steer integration.
      # TurnHeadingTracker also gently anchors against GPS bearing when available.
      imu_yaw = live_pose_yaw_rate(
        live_pose, now=live_pose_now, recv_time=live_pose_recv_time,
      )
      if imu_yaw is not None:
        yaw_rate = imu_yaw
      else:
        # No livePose: kinematic fills the yaw slot; tracker still accepts GPS
        # deltas so a frozen GPS bearing doesn't stall exit-bearing completion
        # when IMU returns (and GPS-only still advances between good fixes).
        yaw_rate = kinematic_yaw_rate(v_ego, carstate.steeringAngleDeg)
      # Honor externally advanced turn_heading (tests / mid-turn resume) so a
      # manually latched EXIT_BEARING_* seed isn't overwritten by the tracker.
      if self.turn_heading > self._turn_heading_tracker.turn_heading + 1e-3:
        self._turn_heading_tracker.seed(self.turn_heading, turn_sign)
      self.turn_heading = self._turn_heading_tracker.update(
        turn_sign=turn_sign,
        dt=DT_MDL,
        yaw_rate=yaw_rate,
        gps_bearing_deg=gps_bearing_deg,
        gps_bearing_acc_deg=gps_bearing_acc_deg,
        v_ego=v_ego,
        now=live_pose_now,
      )
      if self.turn_heading > TURN_STARTED_HEADING or abs(carstate.steeringAngleDeg) > TURN_STARTED_ANGLE:
        self.turn_started = True
      # Geometry exit-bearing: latch started once we've swept most of the planned turn angle
      exit_delta = self.nav_guided.exit_bearing_delta_rad
      if exit_delta > 0.1 and self.turn_heading >= EXIT_BEARING_STARTED_FRAC * exit_delta:
        self.turn_started = True
      before_turn = not self.turn_started and abs(carstate.steeringAngleDeg) < TURN_REPULSE_MAX_ANGLE
      if self.turn_frames >= min(self.turn_repulse, TURN_REPULSE_INTERVAL) and before_turn:
        self.turn_frames = 0
        self.desire = log.Desire.none  # one-frame gap so the next frame is a fresh rising edge
      else:
        self.desire = TURN_DESIRES[self.lane_turn_direction]
    else:
      if self.turn_started:
        self.turn_cooldown = TURN_COOLDOWN
      self.turn_frames = 0
      self.turn_started = False
      self.turn_heading = 0.0
      self._turn_heading_tracker.reset()
      self.desire = log.Desire.none
      if self.lane_change_state == LaneChangeState.laneChangeStarting:
        if self.lane_change_direction == LaneChangeDirection.left:
          self.desire = log.Desire.laneChangeLeft
        elif self.lane_change_direction == LaneChangeDirection.right:
          self.desire = log.Desire.laneChangeRight

    self.alc.update_state()
