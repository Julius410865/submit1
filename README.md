# Generative upscaling entry — screen / other router + four specialists

Entry for the VidAIO generative upscaling competition (`sn85-upscaling-006`). Contract: `/bin/sh /app/run.sh INPUT_DIR OUTPUT_DIR`
(see the example contender's README in the VidAIO miner repository).

## What it does

The task file gives the upscale factor but not the content type, so a router decides it first:

| Scale | Router says | Model | Base |
| --- | --- | --- | --- |
| x2 | screen | `weights/x2_screen_realesrgan.safetensors` | Real-ESRGAN x2plus, fine-tuned on screen content |
| x2 | other (AI video, 3D render, anything else) | `weights/x2_other_realesrgan.safetensors` | Real-ESRGAN x2plus, fine-tuned on AI video + 3D render |
| x4 | screen | SeedVR2-3B + `weights/x4_screen_seedvr2_lora.safetensors` | SeedVR2-3B one-step, LoRA rank 32 |
| x4 | other | SeedVR2-3B + `weights/x4_other_seedvr2_lora.safetensors` | SeedVR2-3B one-step, LoRA rank 32 (same base, add-on swapped per clip) |

Router (`app/router.py`): CLIP RN50 embeddings of 6 frames + our 3-class head; route = screen if p(screen) >= 0.5.

Per batch (`app/entry.py`, one Python process): read tasks -> route every clip -> run cheap clips first (x2, then x4, short before long)
-> each clip walks its chain from `app/config.json` (specialist -> Real-ESRGAN x4 fallback for x4 -> Lanczos), skipping a model whose
estimated time would not fit before the deadline (estimates adapt to the measured speed) -> low-resolution self-check (the validator's
gate, >= 29 dB, else next model) -> H.264 encode, BT.709 limited range, exact geometry / frame count / frame rate.
`run.sh` gives the Python process 3120 s, then Lanczos-encodes anything still missing, and always exits 0 (batch limit 3600 s).

## Files

| Path | Content |
| --- | --- |
| `Dockerfile` | pinned base image (PyTorch 2.14.1, CUDA 12.6), static ffmpeg 9.0, pinned pip packages, SeedVR code at a fixed commit, sha256-checked weight downloads |
| `run.sh` | competition entry point |
| `app/` | `entry.py` (batch driver), `router.py`, `svr2.py` (SeedVR2 + LoRA, tiled full-HD inference), `rrdbnet.py`, `sr_common.py` (colour path, gate, video I/O), `flash_attn.py` (SDPA stand-in), `config.json` (routes, models, time estimates) |
| `weights/` | our fine-tuned weights (299 MB) |
| `tools/convert_seedvr2_bf16.py` | build step: SeedVR2 DiT -> bf16 |
| `tools/export_weights.py` | developer step that wrote `weights/` from the training runs |
| `LICENSE`, `LICENSES.md` | Apache-2.0 for our code and weights; every third-party component |

## Measured (official comp-006 scorer, no speed term; RTX PRO 5000 timings)

| Route | Held-out test | Practice items |
| --- | --- | --- |
| x2 screen | — | p04 0.941, p05 0.995 |
| x2 other | — | p02 0.540, p03 0.972 |
| x4 screen | 18 screen recordings: 0.887 | — |
| x4 other | 20 AI + render clips: 0.794 | p06 0.730, p07 0.517, p08 0.934 |

SeedVR2 runs at about 1.9 s per output frame on the development GPU (Real-ESRGAN about 0.2 s); A100 timing still to be measured.
