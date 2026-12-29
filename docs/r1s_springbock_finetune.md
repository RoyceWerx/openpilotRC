# R1S Springbock Policy Fine-Tune (RTX 5090 → Jetson)

Practical R&D playbook for frozen-vision lateral policy fine-tuning on Royce’s
2022 Rivian R1S (Gen 1, 3.45 m wheelbase) before compiling a TensorRT `.plan`
on the Jetson Orin Nano Super (Springbock via Jetlink USB 3).

**Goal:** reduce held-out lateral error vs stock Springbock on R1S routes
without touching the vision backbone, then validate offline before any on-car
TensorRT build.

## Hardware / software

| Role | Box |
|------|-----|
| Training | NVIDIA RTX 5090, CUDA 12.x, PyTorch CUDA wheels |
| Target | Jetson Orin Nano Super + Springbock (Jetlink) |
| Comma | comma four + xnor Extreme Dev Kit |
| Vehicle | Rivian R1S Gen 1 (`RIVIAN_R1`) |

Repo references (community / EVPilot tooling):

- `openpilot-local-finetune` — frozen-vision policy fine-tune loop (PyTorch)
- This repo’s `openpilot/tools/r1s_segment_select.py` — pick clean R1S segments
- `openpilot/tools/nav_guided_replay.py` — offline nav-guided / lag checks on rlogs

## 1. Pull 20–30 clean R1S routes

Prefer engaged, daytime, dry-pavement segments with:

- Fingerprint `RIVIAN_R1` (Gen 1)
- Lateral engaged ≥ 60 s contiguous
- Steering override / disengage rate low
- GPS + `navRoute` present if you will also evaluate nav-guided shaping
- No cabin-camera-only / offroad / reverse clips

```bash
# From a machine with route access (comma connect / local /data):
python openpilot/tools/r1s_segment_select.py \
  --routes-glob '/data/media/0/realdata/*' \
  --out /tmp/r1s_segments.json \
  --max-routes 30 \
  --min-engaged-s 60
```

Hold out ~20% of routes (by route id, not random frames) for scoring.

## 2. Frozen-vision fine-tune on the 5090

Keep the vision encoder frozen; train only the policy / lateral head that
consumes desire + features (Springbock-compatible checkpoint).

Checklist:

1. Install CUDA PyTorch matching the 5090 driver (`torch` + `torchvision`).
2. Point `openpilot-local-finetune` at the selected train split JSON.
3. Start from the **stock Springbock** weights you currently flash on Jetlink.
4. Use a low LR (e.g. 1e-5–5e-5) and early-stop on held-out lateral RMSE /
   path-cross-track — do **not** chase train loss alone.
5. Log desire rising-edge timing (`modelV2.big == true` Jetlink path) so you
   do not regress nav-guided Auto / blinker-confirm behavior.

Suggested offline metric (held-out):

\[
e_{\text{lat}} = \mathrm{RMSE}\big(y_{\text{plan}} - y_{\text{ego}}\big)_{\,0.5\text{–}2.5\,\mathrm{s}}
\]

Pass criterion: mean held-out \(e_{\text{lat}}\) **≤ stock Springbock** on the
same split, and no increase in hard-override rate on replay.

## 3. Score vs stock Springbock

```bash
# Pseudocode — plug into openpilot-local-finetune's eval entrypoint
python -m local_finetune.eval \
  --checkpoint stock_springbock.pt \
  --holdout /tmp/r1s_segments_holdout.json \
  --out /tmp/stock_metrics.json

python -m local_finetune.eval \
  --checkpoint r1s_finetune.pt \
  --holdout /tmp/r1s_segments_holdout.json \
  --out /tmp/ft_metrics.json
```

Also run nav-guided offline checks on a few real rlogs:

```bash
python openpilot/tools/nav_guided_replay.py --scenario all
python openpilot/tools/nav_guided_replay.py /path/to/r1s/rlog --json
```

Confirm steering-lag estimate stays in the familiar R1S band and Jetlink
frame-time p95 stays inside the USB3 budget.

## 4. Validate before TensorRT on the Jetson

Do **not** compile a `.plan` until:

1. Held-out lateral error beats or ties stock.
2. Synthetic nav-guided scenarios (`turn90`, `exit75`, `stale_nav`, `brake_tap`) pass.
3. At least one real R1S rlog replay shows sane lag + frame-time stats.
4. Desire rising-edge timing for Jetlink (`modelV2.big`) matches fallback within
   a frame of `DT_MDL` on the same route.

Then, on the Jetson only:

1. Export ONNX from the fine-tuned checkpoint.
2. Build TensorRT `.plan` with the same Springbock engine flags you use in
   production.
3. A/B on a closed route with a spotter before any public-road trust.

## Safety notes

- Fine-tuning does not replace on-road Level-2 supervision.
- Nav-guided Auto still requires the 1.5–2.0 s pre-action cue + instant brake /
  opposite-blinker override shipped in this branch.
- If held-out error regresses on tight (≥80°) urban rights, re-check
  angle-aware `LaneTurnGain` curb capping before blaming the policy weights.
