"""Regression checks for comma four WebRTC livestream encoder settings.

loggerd.h / v4l_encoder.cc are C++; these tests pin the source text so a
revert to 1280×720 / 5 Mbps / Level 3.1 / GOP 5 cannot land unnoticed.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]  # .../openpilotRC
LOGGERD_H = REPO / "openpilot" / "system" / "loggerd" / "loggerd.h"
V4L_CC = REPO / "openpilot" / "system" / "loggerd" / "encoder" / "v4l_encoder.cc"


def _read(path: Path) -> str:
  return path.read_text(encoding="utf-8")


def test_mici_livestream_is_native_1344x760():
  text = _read(LOGGERD_H)
  # MICI (comma four) must stream OS04C10 native 1344×760, not 1280×720.
  assert "case cereal::InitData::DeviceType::MICI: return 1344;" in text
  assert "case cereal::InitData::DeviceType::MICI: return 760;" in text
  assert "case cereal::InitData::DeviceType::MICI: return 1280;" not in text
  # Tizi stays on its own size
  assert "case cereal::InitData::DeviceType::TIZI: return 1152;" in text
  assert "case cereal::InitData::DeviceType::TIZI: return 720;" in text


def test_stream_encoder_default_bitrate_and_gop():
  text = _read(LOGGERD_H)
  # Isolate StreamEncoderSettings() body (through its closing brace)
  start = text.index("static EncoderSettings StreamEncoderSettings()")
  body = text[start: text.index("}", start) + 1]
  assert "8'000'000" in body
  assert "5'000'000" not in body
  assert "gop_size = 10" in body
  assert "gop_size = 5" not in body


def test_live_h264_level_bumps_for_native_resolution():
  text = _read(V4L_CC)
  assert "V4L2_MPEG_VIDEO_H264_LEVEL_4_0" in text
  assert "V4L2_MPEG_VIDEO_H264_LEVEL_3_1" in text
  # Level choice must stay resolution-gated so tizi/smaller streams keep 3.1
  assert "out_width * out_height > 1280 * 720" in text
