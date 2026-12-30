import re

from openpilot.common.hardware.base import HardwareBase
from openpilot.common.hardware.comma.hardware import HardwareComma


class _BaseProbe(HardwareBase):
  def get_device_type(self):
    return "pc"


def test_base_started_by_external_power_is_false():
  assert _BaseProbe().started_by_external_power() is False


def test_comma_non_mici_is_not_external_power(mocker):
  hw = HardwareComma.__new__(HardwareComma)
  mocker.patch.object(hw, "get_device_type", return_value="tici")
  assert hw.started_by_external_power() is False


def test_comma_mici_cold_cbl_boot_is_external_power(mocker):
  hw = HardwareComma.__new__(HardwareComma)
  mocker.patch.object(hw, "get_device_type", return_value="mici")
  dmesg = "PMIC@SID0: Power-on reason: Triggered from CBL (HARD_RESET): 'cold' boot"
  mocker.patch("subprocess.check_output", return_value=dmesg)
  assert hw.started_by_external_power() is True


def test_comma_mici_power_button_is_not_external_power(mocker):
  hw = HardwareComma.__new__(HardwareComma)
  mocker.patch.object(hw, "get_device_type", return_value="mici")
  dmesg = "PMIC@SID0: Power-on reason: Triggered from KPD (soft): 'warm' boot"
  mocker.patch("subprocess.check_output", return_value=dmesg)
  assert hw.started_by_external_power() is False


def test_pmic_regex_matches_evpilot_cold_boot_line():
  pat = re.compile(r"PMIC@SID0:? Power-on reason: Triggered from CBL .*'cold' boot")
  assert pat.search("PMIC@SID0: Power-on reason: Triggered from CBL (HARD_RESET): 'cold' boot")
  assert pat.search("PMIC@SID0 Power-on reason: Triggered from CBL xyz 'cold' boot")
  assert not pat.search("PMIC@SID0: Power-on reason: Triggered from KPD: 'cold' boot")
