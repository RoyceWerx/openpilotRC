"""Rivian R1S everyday longitudinal feel helpers (regen-first glide + cut-in anticipation).

Both features are strictly Level-2-safe:
  * decel-only blending via ``min(planned_accel, comfort_accel)``
  * never weaken or delay hard braking / AEB / MPC stronger decel
  * instant yield on gas override, lead/track loss, or stale radar

Pure-Python interfaces so they unit-test cleanly and replay offline against rlogs.
"""

from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.stopped_lead_glide import (
  StoppedLeadGlide,
  GLIDE_ACCEL_LIGHT,
  GLIDE_ACCEL_STRONG,
  GLIDE_D_REL_MAX,
  GLIDE_V_LEAD_MAX,
)
from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.cutin_anticipation import (
  CutInAnticipation,
  CUTIN_ACCEL,
  CUTIN_PERSIST_S,
  CUTIN_Y_REL_MIN,
  CUTIN_Y_REL_MAX,
)

__all__ = [
  "StoppedLeadGlide",
  "CutInAnticipation",
  "GLIDE_ACCEL_LIGHT",
  "GLIDE_ACCEL_STRONG",
  "GLIDE_D_REL_MAX",
  "GLIDE_V_LEAD_MAX",
  "CUTIN_ACCEL",
  "CUTIN_PERSIST_S",
  "CUTIN_Y_REL_MIN",
  "CUTIN_Y_REL_MAX",
]
