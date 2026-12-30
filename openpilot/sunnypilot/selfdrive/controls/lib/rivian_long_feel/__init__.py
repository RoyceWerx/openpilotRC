"""Rivian R1S everyday longitudinal feel helpers (regen-first glide + cut-in anticipation).

Both features are strictly Level-2-safe:
  * decel-only blending via ``min(planned_accel, comfort_ceiling)``
  * jerk-limited comfort ceiling so entry/exit never step the command
  * never weaken or delay hard braking / AEB / MPC stronger decel
  * clean reset when not longActive / gas override / stale radar

Pure-Python interfaces so they unit-test cleanly and replay offline against rlogs.
"""

from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.comfort_ceiling import (
  COMFORT_JERK_MAX,
  ComfortCeiling,
)
from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.stopped_lead_glide import (
  StoppedLeadGlide,
  GLIDE_ACCEL_LIGHT,
  GLIDE_ACCEL_STRONG,
  GLIDE_D_REL_MAX,
  GLIDE_V_LEAD_MAX,
  GLIDE_V_LEAD_MIN,
  GLIDE_Y_REL_MAX,
  GLIDE_V_EGO_MIN,
)
from openpilot.sunnypilot.selfdrive.controls.lib.rivian_long_feel.cutin_anticipation import (
  CutInAnticipation,
  CUTIN_ACCEL,
  CUTIN_D_REL_MAX,
  CUTIN_D_REL_MIN,
  CUTIN_PERSIST_S,
  CUTIN_Y_REL_MIN,
  CUTIN_Y_REL_MAX,
  CUTIN_V_TRACK_MIN,
  CUTIN_CONFIRM_V_INWARD,
  CUTIN_NET_INWARD_MIN,
)

__all__ = [
  "ComfortCeiling",
  "COMFORT_JERK_MAX",
  "StoppedLeadGlide",
  "CutInAnticipation",
  "GLIDE_ACCEL_LIGHT",
  "GLIDE_ACCEL_STRONG",
  "GLIDE_D_REL_MAX",
  "GLIDE_V_LEAD_MAX",
  "GLIDE_V_LEAD_MIN",
  "GLIDE_Y_REL_MAX",
  "GLIDE_V_EGO_MIN",
  "CUTIN_ACCEL",
  "CUTIN_D_REL_MAX",
  "CUTIN_D_REL_MIN",
  "CUTIN_PERSIST_S",
  "CUTIN_Y_REL_MIN",
  "CUTIN_Y_REL_MAX",
  "CUTIN_V_TRACK_MIN",
  "CUTIN_CONFIRM_V_INWARD",
  "CUTIN_NET_INWARD_MIN",
]
