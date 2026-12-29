#!/usr/bin/env python3
"""Offline helper: filter clean Rivian R1S Gen 1 routes for Springbock fine-tune.

Scans local route directories (or a JSON list of route paths) and keeps segments that
look usable for frozen-vision policy fine-tuning:

  - fingerprint / carParams brand rivian (when present)
  - contiguous engaged lateral time ≥ --min-engaged-s
  - low steering-override fraction
  - optional: require navInstruction / navRoute

See docs/r1s_springbock_finetune.md for the full R&D playbook.

Examples:
  python openpilot/tools/r1s_segment_select.py --routes-glob '/data/media/0/realdata/*' --out /tmp/r1s.json
  python openpilot/tools/r1s_segment_select.py --demo --out /tmp/demo.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
from dataclasses import asdict, dataclass


@dataclass
class SegmentScore:
  path: str
  engaged_s: float
  override_frac: float
  has_nav: bool
  n_model_frames: int
  accept: bool
  reason: str = ""


def _score_rlog(path: str, *, min_engaged_s: float, max_override_frac: float,
                require_nav: bool) -> SegmentScore:
  """Best-effort scan of one rlog/qlog. Missing LogReader → reject with reason."""
  try:
    from openpilot.tools.lib.logreader import LogReader
  except Exception as e:
    return SegmentScore(path, 0.0, 1.0, False, 0, False, f"LogReader unavailable: {e}")

  try:
    lr = LogReader(path)
  except Exception as e:
    return SegmentScore(path, 0.0, 1.0, False, 0, False, f"open failed: {e}")

  engaged_frames = 0
  override_frames = 0
  model_frames = 0
  has_nav = False
  dt = 0.05  # model / controls nominal
  brand_ok = True

  for msg in lr:
    which = msg.which()
    if which == "carParams":
      brand = str(getattr(msg.carParams, "brand", "")).lower()
      fp = str(getattr(msg.carParams, "carFingerprint", ""))
      if brand and brand != "rivian" and "RIVIAN" not in fp:
        brand_ok = False
    elif which == "selfdriveState":
      if msg.selfdriveState.active:
        engaged_frames += 1
    elif which == "carState":
      if msg.carState.steeringPressed:
        override_frames += 1
    elif which == "modelV2":
      model_frames += 1
    elif which in ("navInstruction", "navRoute"):
      has_nav = True

  engaged_s = engaged_frames * dt
  total = max(engaged_frames + override_frames, 1)
  override_frac = override_frames / total

  if not brand_ok:
    return SegmentScore(path, engaged_s, override_frac, has_nav, model_frames, False, "not rivian")
  if engaged_s < min_engaged_s:
    return SegmentScore(path, engaged_s, override_frac, has_nav, model_frames, False,
                        f"engaged {engaged_s:.1f}s < {min_engaged_s}")
  if override_frac > max_override_frac:
    return SegmentScore(path, engaged_s, override_frac, has_nav, model_frames, False,
                        f"override_frac {override_frac:.2f} > {max_override_frac}")
  if require_nav and not has_nav:
    return SegmentScore(path, engaged_s, override_frac, has_nav, model_frames, False, "missing nav")
  return SegmentScore(path, engaged_s, override_frac, has_nav, model_frames, True, "ok")


def demo_segments(n: int = 24, holdout_frac: float = 0.2, seed: int = 0) -> dict:
  """Synthetic catalog for CI / dry-runs without real rlogs."""
  rng = random.Random(seed)
  routes = []
  for i in range(n):
    routes.append({
      "route_id": f"r1s_demo_{i:03d}",
      "path": f"/demo/r1s/{i:03d}/rlog",
      "engaged_s": 60.0 + rng.random() * 120.0,
      "override_frac": rng.random() * 0.05,
      "has_nav": True,
      "split": "holdout" if i < max(1, int(n * holdout_frac)) else "train",
    })
  return {
    "fingerprint": "RIVIAN_R1",
    "wheelbase_m": 3.45,
    "n_train": sum(1 for r in routes if r["split"] == "train"),
    "n_holdout": sum(1 for r in routes if r["split"] == "holdout"),
    "routes": routes,
  }


def select_segments(paths: list[str], *, min_engaged_s: float, max_override_frac: float,
                    require_nav: bool, max_routes: int, holdout_frac: float,
                    seed: int) -> dict:
  scored = [
    _score_rlog(p, min_engaged_s=min_engaged_s, max_override_frac=max_override_frac,
                require_nav=require_nav)
    for p in paths
  ]
  accepted = [s for s in scored if s.accept]
  accepted.sort(key=lambda s: -s.engaged_s)
  accepted = accepted[:max_routes]

  rng = random.Random(seed)
  order = list(accepted)
  rng.shuffle(order)
  n_hold = max(1, int(len(order) * holdout_frac)) if order else 0
  holdout_paths = {s.path for s in order[:n_hold]}

  routes = []
  for s in accepted:
    routes.append({
      **asdict(s),
      "split": "holdout" if s.path in holdout_paths else "train",
    })

  return {
    "fingerprint": "RIVIAN_R1",
    "wheelbase_m": 3.45,
    "n_scanned": len(scored),
    "n_accepted": len(accepted),
    "n_train": sum(1 for r in routes if r["split"] == "train"),
    "n_holdout": sum(1 for r in routes if r["split"] == "holdout"),
    "rejected": [asdict(s) for s in scored if not s.accept][:50],
    "routes": routes,
  }


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--routes-glob", default="", help="glob of route dirs or rlog files")
  p.add_argument("--out", required=True, help="output JSON path")
  p.add_argument("--max-routes", type=int, default=30)
  p.add_argument("--min-engaged-s", type=float, default=60.0)
  p.add_argument("--max-override-frac", type=float, default=0.08)
  p.add_argument("--require-nav", action="store_true")
  p.add_argument("--holdout-frac", type=float, default=0.2)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--demo", action="store_true", help="write a synthetic catalog (no rlogs needed)")
  args = p.parse_args(argv)

  if args.demo:
    payload = demo_segments(n=min(30, max(20, args.max_routes)),
                            holdout_frac=args.holdout_frac, seed=args.seed)
  else:
    if not args.routes_glob:
      print("--routes-glob is required unless --demo", flush=True)
      return 2
    matches = sorted(glob.glob(args.routes_glob))
    paths: list[str] = []
    for m in matches:
      if os.path.isdir(m):
        for name in ("rlog", "rlog.bz2", "qlog", "qlog.bz2"):
          cand = os.path.join(m, name)
          if os.path.isfile(cand):
            paths.append(cand)
            break
      elif os.path.isfile(m):
        paths.append(m)
    payload = select_segments(
      paths,
      min_engaged_s=args.min_engaged_s,
      max_override_frac=args.max_override_frac,
      require_nav=args.require_nav,
      max_routes=args.max_routes,
      holdout_frac=args.holdout_frac,
      seed=args.seed,
    )

  os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
  with open(args.out, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
  print(f"wrote {args.out}  train={payload.get('n_train')} holdout={payload.get('n_holdout')}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
