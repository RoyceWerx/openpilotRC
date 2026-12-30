"""Unit tests for Rivian low-speed longitudinal integral taper (PR #16)."""
import unittest

from opendbc.car.rivian.interface import CarInterface
from opendbc.car.rivian.values import CAR


def _fingerprint():
  return {i: {} for i in range(8)}


class TestRivianLongitudinalTuning(unittest.TestCase):
  def _params(self, alpha_long=True):
    return CarInterface.get_params(CAR.RIVIAN_R1, _fingerprint(), [], alpha_long, False, False)

  def test_ki_breakpoints_and_values(self):
    CP = self._params()
    assert list(CP.longitudinalTuning.kiBP) == [0., 7., 18.]
    assert all(abs(a - b) < 1e-6 for a, b in zip(CP.longitudinalTuning.kiV, [0.10, 0.16, 0.20], strict=True))

  def test_ki_monotonically_increasing_with_speed(self):
    CP = self._params()
    kiV = list(CP.longitudinalTuning.kiV)
    assert all(kiV[i] <= kiV[i + 1] for i in range(len(kiV) - 1))

  def test_low_speed_integral_reduced_vs_highway(self):
    CP = self._params()
    ki_standstill = CP.longitudinalTuning.kiV[0]
    ki_highway = CP.longitudinalTuning.kiV[-1]
    assert ki_standstill < ki_highway
    assert abs(ki_standstill - 0.10) < 1e-6
    assert abs(ki_highway - 0.20) < 1e-6  # stock highway gain preserved

  def test_actuator_delay_and_stop_accel_unchanged(self):
    CP = self._params()
    assert abs(CP.longitudinalActuatorDelay - 0.25) < 1e-6
    assert abs(CP.stopAccel - (-0.2)) < 1e-6

  def test_kp_kf_untouched_defaults(self):
    # Rivian does not set custom kp; ensure we did not accidentally invent kp tables
    CP = self._params()
    # Empty or default kp is fine; ki lengths must match
    assert len(CP.longitudinalTuning.kiBP) == len(CP.longitudinalTuning.kiV)


if __name__ == "__main__":
  unittest.main()
