from dataclasses import dataclass, field
from enum import StrEnum, IntFlag

import numpy as np

from opendbc.car import Bus, CarSpecs, DbcDict, PlatformConfig, Platforms, structs, uds, ACCELERATION_DUE_TO_GRAVITY
from opendbc.car.docs_definitions import CarHarness, CarDocs, CarParts
from opendbc.car.fw_query_definitions import FwQueryConfig, Request, StdQueries, p16
from opendbc.car.vin import Vin
from opendbc.car.lateral import AngleSteeringLimitsVM, ISO_LATERAL_ACCEL


class WMI(StrEnum):
  RIVIAN_TRUCK = "7FC"
  RIVIAN_MPV = "7PD"


class ModelLine(StrEnum):
  R1T = "T"  # R1T 4-door Pickup Truck
  R1S = "S"  # R1S 4-door MPV


class ModelYear(StrEnum):
  N_2022 = "N"
  P_2023 = "P"
  R_2024 = "R"
  S_2025 = "S"
  T_2026 = "T"


@dataclass
class RivianCarDocs(CarDocs):
  package: str = "All"


@dataclass
class RivianPlatformConfig(PlatformConfig):
  dbc_dict: DbcDict = field(default_factory=lambda: {Bus.pt: 'rivian_primary_actuator', Bus.radar: 'rivian_mando_front_radar_generated',
                                                     Bus.alt: 'rivian_park_assist_can'})
  wmis: set[WMI] = field(default_factory=set)
  lines: set[ModelLine] = field(default_factory=set)
  years: set[ModelYear] = field(default_factory=set)


class RivianFlags(IntFlag):
  GEN2 = 1


class RivianSafetyFlags(IntFlag):
  LONG_CONTROL = 1


class CAR(Platforms):
  config: RivianPlatformConfig

  RIVIAN_R1 = RivianPlatformConfig(
    [
      RivianCarDocs("Rivian R1S 2022-24", video="https://youtu.be/dflSSGQwYNc", setup_video="https://youtu.be/uaISd1j7Z4U",
                    car_parts=CarParts.common([CarHarness.rivian_a])),
      RivianCarDocs("Rivian R1S 2025", car_parts=CarParts.common([CarHarness.rivian_b])),
      RivianCarDocs("Rivian R1T 2022-24", video="https://youtu.be/dflSSGQwYNc", setup_video="https://youtu.be/uaISd1j7Z4U",
                    car_parts=CarParts.common([CarHarness.rivian_a])),
      RivianCarDocs("Rivian R1T 2025", car_parts=CarParts.common([CarHarness.rivian_b])),
    ],
    CarSpecs(wheelbase=3.45, steerRatio=15.2),  # R1T, the R1S is 3.08 m
    wmis={WMI.RIVIAN_TRUCK, WMI.RIVIAN_MPV},
    lines={ModelLine.R1T, ModelLine.R1S},
    years={ModelYear.N_2022, ModelYear.P_2023, ModelYear.R_2024, ModelYear.S_2025},
  )


R1S_WHEELBASE = 3.08


def set_model_line_specs(CP) -> None:
  # the R1T and R1S share one platform, the VIN model line (4th character) tells them apart. Set the R1S's shorter
  # wheelbase on the CarParams every process reads, so paramsd, torqued and controlsd all use the same vehicle model.
  if CP.carVin[3:4] == ModelLine.R1S and CP.wheelbase > R1S_WHEELBASE:
    CP.centerToFront *= R1S_WHEELBASE / CP.wheelbase
    CP.wheelbase = R1S_WHEELBASE


def match_fw_to_car_fuzzy(live_fw_versions, vin, offline_fw_versions) -> set[str]:
  # Rivian VIN reference: https://www.rivianforums.com/forum/threads/rivian-vin-decoder.1546
  vin_obj = Vin(vin)
  line = vin_obj.vds[:1]
  year = vin_obj.vis[:1]

  candidates = set()
  for platform in CAR:
    if vin_obj.wmi in platform.config.wmis and line in platform.config.lines and year in platform.config.years:
      candidates.add(platform)

  return {str(c) for c in candidates}


RIVIAN_VERSION_REQUEST = bytes([uds.SERVICE_TYPE.READ_DATA_BY_IDENTIFIER]) + \
  p16(0xf1a0)
RIVIAN_VERSION_RESPONSE = bytes([uds.SERVICE_TYPE.READ_DATA_BY_IDENTIFIER + 0x40])

FW_QUERY_CONFIG = FwQueryConfig(
  fw_version_regex=br"R1TS_v\d+\.\d+\.\d+\(\d+\),\d+\.\d+\.\d+\x00",
  requests=[
    Request(
      [StdQueries.TESTER_PRESENT_REQUEST, StdQueries.SUPPLIER_SOFTWARE_VERSION_REQUEST],
      [StdQueries.TESTER_PRESENT_RESPONSE, StdQueries.SUPPLIER_SOFTWARE_VERSION_RESPONSE],
      rx_offset=0x40,
      bus=0,
    ),
    Request(
      [StdQueries.TESTER_PRESENT_REQUEST, StdQueries.MANUFACTURER_ECU_HARDWARE_NUMBER_REQUEST],
      [StdQueries.TESTER_PRESENT_RESPONSE, StdQueries.MANUFACTURER_ECU_HARDWARE_NUMBER_RESPONSE],
      rx_offset=0x40,
      bus=0,
      logging=True,
    ),
    Request(
      [StdQueries.TESTER_PRESENT_REQUEST, RIVIAN_VERSION_REQUEST],
      [StdQueries.TESTER_PRESENT_RESPONSE, RIVIAN_VERSION_RESPONSE],
      rx_offset=0x40,
      bus=0,
      logging=True,
    ),
  ],
  match_fw_to_car_fuzzy=match_fw_to_car_fuzzy,
)

GEAR_MAP = {
  0: structs.CarState.GearShifter.unknown,
  1: structs.CarState.GearShifter.park,
  2: structs.CarState.GearShifter.reverse,
  3: structs.CarState.GearShifter.neutral,
  4: structs.CarState.GearShifter.drive,
}

AVERAGE_ROAD_ROLL = 0.06  # ~3.4 degrees, 6% superelevation. higher actual roll lowers lateral acceleration


class CarControllerParams:
  # The R1T 2023 and R1S 2023 we tested on achieves slightly more lateral acceleration going left vs. right
  # and lateral acceleration falls linearly as speed decreases from 38 mph to 20 mph. These values are set
  # conservatively to reach a maximum of 3.0 m/s^2 turning left at 80 mph

  # These refer to turning left:
  # 250 is ~2.8 m/s^2 above 17 m/s, then linearly ramps to ~1.6 m/s^2 from 17 m/s to 9 m/s
  # TODO: it is theorized older models have different steering racks and achieve down to half the
  #  lateral acceleration referenced here at all speeds. detect this and ship a torque increase for those models
  STEER_MAX = 250  # 350 is intended to maintain lateral accel, not increase it
  STEER_MAX_LOOKUP = [9, 17], [350, 250]
  STEER_STEP = 1
  STEER_DELTA_UP = 3  # torque increase per refresh
  STEER_DELTA_DOWN = 5  # torque decrease per refresh
  STEER_DRIVER_ALLOWANCE = 100  # allowed driver torque before start limiting
  STEER_DRIVER_MULTIPLIER = 2  # weight driver torque
  STEER_DRIVER_FACTOR = 100

  # master split AngleSteeringLimits into v1 (rate) + VM (lateral-accel); Rivian
  # angle control uses the VM limiter (ext_controller.apply_steer_angle_limits_vm).
  ANGLE_LIMITS: AngleSteeringLimitsVM = AngleSteeringLimitsVM(
    500,  # deg, STEER_ANGLE_MAX
    MAX_LATERAL_ACCEL=ISO_LATERAL_ACCEL + (ACCELERATION_DUE_TO_GRAVITY * AVERAGE_ROAD_ROLL),  # ~3.6 m/s^2
    MAX_LATERAL_JERK=3.0 + (ACCELERATION_DUE_TO_GRAVITY * AVERAGE_ROAD_ROLL),  # ~3.6 m/s^3
    MAX_ANGLE_RATE=2.5,  # deg/10ms frame
  )

  ACCEL_MIN = -3.5  # m/s^2
  ACCEL_MAX = 2.0  # m/s^2

  # Gen-1 R1 VDM under-delivers vs ACM_AccelerationRequest (579 segments / 148.93 mi
  # alpha-long engaged). Conservative piecewise feedforward closes the bias so pid.i
  # does not wind up across regen→accel. Offset is ALWAYS >= 0 (never weakens braking)
  # and tapers to 0.0 for hard braking (accel <= -2.0) so ACCEL_MIN authority is intact.
  # Measured aEgo-cmd bias: cruise +0.1..+0.2 → -0.138; light regen -1..-0.3 → -0.215;
  # stronger regen < -1 → -0.360. Monotone: d(cmd+ff)/d(cmd) >= 0.85 everywhere.
  VDM_FF_BP = [-3.5, -2.0, -1.0, -0.5, 0.0, 0.15, 0.5, 2.0]
  VDM_FF_V = [0.0, 0.0, 0.20, 0.18, 0.14, 0.12, 0.08, 0.0]

  # Upward-only multi-frame zero-crossing rate limit after leaving regen.
  # Relative to prev_accel_out (never a fixed first-frame cap). Never limits decel.
  # Latch stays armed until out reaches the uncapped target (no early clear at +0.15).
  VDM_ZERO_CROSS_UP_JERK = 2.0  # m/s^3
  VDM_CTRL_DT = 0.01  # s, carcontroller / controlsd rate

  def __init__(self, CP):
    pass


def rivian_vdm_feedforward_offset(accel_cmd: float) -> float:
  """Bounded, strictly monotone VDM regen/accel feedforward offset (m/s^2)."""
  return float(np.interp(accel_cmd, CarControllerParams.VDM_FF_BP, CarControllerParams.VDM_FF_V))


def apply_rivian_vdm_accel(accel_cmd: float, *, long_active: bool, standstill_hold: bool,
                           gas_pressed: bool, brake_pressed: bool,
                           prev_accel_out: float, zc_slewing: bool = False,
                           dt: float = CarControllerParams.VDM_CTRL_DT,
                           adaptive_delta: float = 0.0) -> tuple[float, bool]:
  """Apply Rivian VDM feedforward + latched upward-only regen→accel zero-crossing slew.

  Returns (accel_out, zc_slewing_out).

  ``adaptive_delta`` is an optional residual-adapted offset from
  ``vdm_regen_adapt.VdmRegenAdapt`` (default 0.0 preserves PR #16 behavior
  exactly). It is added around the nominal FF table:

    accel = accel_cmd + rivian_vdm_feedforward_offset(accel_cmd) + adaptive_delta

  Safety invariants:
  - Feedforward offset is 0 when not longActive, standstill/stopping hold, or pedal pressed
    (base accel_cmd still passes through; callers zero the whole request on pedal/disable).
  - Offset tapers to 0 for accel_cmd <= -2.0 (hard braking never weakened).
  - Adaptive delta is expected to already be hard-brake-tapered by VdmRegenAdapt;
    when FF is disabled, adaptive_delta is ignored (zero effect).
  - Result is always clipped to [ACCEL_MIN, ACCEL_MAX].
  - Zero-crossing latch arms on regen→accel, slews relative to prev_accel_out for multiple
    frames, and clears immediately on any downward/braking request or loss of longActive.
  """
  enable_ff = long_active and (not standstill_hold) and (not gas_pressed) and (not brake_pressed)
  accel = float(accel_cmd)

  if not enable_ff:
    return float(np.clip(accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX)), False

  accel = float(accel_cmd + rivian_vdm_feedforward_offset(accel_cmd) + float(adaptive_delta))

  # Arm latch on upward regen→accel zero crossing
  if prev_accel_out < 0.0 and accel > 0.0:
    zc_slewing = True

  if zc_slewing:
    # Any downward / stronger braking request: clear latch, pass through with zero delay
    if accel <= prev_accel_out:
      return float(np.clip(accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX)), False

    step = CarControllerParams.VDM_ZERO_CROSS_UP_JERK * dt
    out = min(accel, prev_accel_out + step)
    # Clear only once we have reached the uncapped target (not an intermediate deadband)
    if out >= accel - 1e-9:
      zc_slewing = False
    return float(np.clip(out, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX)), zc_slewing

  return float(np.clip(accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX)), False


DBC = CAR.create_dbc_map()
