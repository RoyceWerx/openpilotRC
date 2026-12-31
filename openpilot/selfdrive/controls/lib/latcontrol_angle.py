import math

from opendbc.car.rivian.rivian_lat_lead import RivianLatLead
from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.jetlink_handover import JetlinkHandover
from openpilot.selfdrive.controls.lib.latcontrol import LatControl

# TODO This is speed dependent
STEER_ANGLE_SATURATION_THRESHOLD = 2.5  # Degrees
# Rivian: the EPS caps how fast the commanded angle may change (about 18 deg/s above 37 mph), so in a quick curve reversal
# the carcontroller holds the angle back and the wheel trails by a few degrees until it catches up. That isn't
# saturation unless the holding back lasts longer than this.
RATE_LIMIT_GRACE = 2.0  # seconds


class LatControlAngle(LatControl):
  def __init__(self, CP, CP_SP, CI, dt):
    super().__init__(CP, CP_SP, CI, dt)
    self.sat_check_min_speed = 5.
    self.use_steer_limited_by_safety = CP.brand in ("tesla", "hyundai")
    self.rate_limit_grace = CP.brand == "rivian"
    self.limited_time = 0.
    # Rivian-only speed-scheduled phase-lead (upstream of all EPS/ACM limiters)
    self.lat_lead = RivianLatLead(dt=dt) if CP.brand == "rivian" else None
    # Rivian-only mid-turn Jetlink big→small handover (upstream of EPS/ACM limiters)
    self.jetlink_handover = JetlinkHandover(dt=dt) if CP.brand == "rivian" else None

  def update(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, calibrated_pose, curvature_limited, lat_delay,
             model_big: bool = False, model_valid: bool = True):
    angle_log = log.ControlsState.LateralAngleState.new_message()

    if not active:
      angle_log.active = False
      angle_steers_des = float(CS.steeringAngleDeg)
      if self.lat_lead is not None:
        self.lat_lead.reset()
      if self.jetlink_handover is not None:
        self.jetlink_handover.reset()
    else:
      angle_log.active = True
      angle_steers_des = math.degrees(VM.get_steer_from_curvature(-desired_curvature, CS.vEgo, params.roll))
      angle_steers_des += params.angleOffsetDeg
      # Apply Rivian phase-lead upstream of carcontroller EPS/ACM rate & angle limits.
      # lat_delay is intentionally unused here (stock LatControlAngle); lead uses desired-angle rate.
      if self.lat_lead is not None:
        angle_steers_des = self.lat_lead.update(
          angle_steers_des,
          v_ego=float(CS.vEgo),
          lat_active=True,
          steering_pressed=bool(CS.steeringPressed),
        )
      # Mid-turn Jetlink fallback handover: cosine blend + 75 deg/s slew into the
      # live Chronos target when modelV2.big drops True→False. Instantly yields to
      # the driver / disengage / invalid model. Never weakens EPS/ACM clamps.
      if self.jetlink_handover is not None:
        angle_steers_des = self.jetlink_handover.update(
          angle_steers_des,
          big=bool(model_big),
          lat_active=True,
          steering_pressed=bool(CS.steeringPressed),
          brake_pressed=bool(CS.brakePressed),
          model_valid=bool(model_valid),
        )

    if self.use_steer_limited_by_safety:
      # these cars' carcontrollers calculate max lateral accel and jerk, so we can rely on carOutput for saturation
      angle_control_saturated = steer_limited_by_safety
    else:
      # for cars which use a method of limiting torque such as a torque signal (Nissan and Toyota)
      # or relying on EPS (Ford Q3), carOutput does not capture maxing out torque  # TODO: this can be improved
      angle_control_saturated = abs(angle_steers_des - CS.steeringAngleDeg) > STEER_ANGLE_SATURATION_THRESHOLD
    self.limited_time = self.limited_time + self.dt if (active and steer_limited_by_safety) else 0.
    limited = self.rate_limit_grace and steer_limited_by_safety and self.limited_time < RATE_LIMIT_GRACE
    angle_log.saturated = bool(self._check_saturation(angle_control_saturated, CS, limited, curvature_limited))
    angle_log.steeringAngleDeg = float(CS.steeringAngleDeg)
    angle_log.steeringAngleDesiredDeg = angle_steers_des
    return 0, float(angle_steers_des), angle_log

  def reset(self):
    super().reset()
    self.limited_time = 0.
    if self.lat_lead is not None:
      self.lat_lead.reset()
    if self.jetlink_handover is not None:
      self.jetlink_handover.reset()
