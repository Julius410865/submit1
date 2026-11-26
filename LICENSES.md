# Third-party components

Everything this entry ships or downloads besides its own code and weights (Apache-2.0, see `LICENSE`). Every component that makes the
output — model code and weights — is Apache-2.0, MIT or BSD licensed. Every download is pinned by content in the `Dockerfile`
(a sha256 check in the same `RUN` step, a 40-hex git commit, or an exact `==` version).

## Models and model code

| Component | Version | Source | Licence | Location | Role |
| --- | --- | --- | --- | --- | --- |
| SeedVR (SeedVR2 model code) | commit `e4de8c24441a67e1b7df56abea10645059bb1185` | https://github.com/ByteDance-Seed/SeedVR | Apache-2.0 | `/app/third_party/SeedVR` | x4 upscaler (DiT, VAE, sampler code) |
| SeedVR2-3B weights `seedvr2_ema_3b.pth`, `ema_vae.pth` | HF revision `37255ff8cccfb01071b87f635a5948ca8d53117c`, sha256 `6bcc5ac5…`, `c7df8a67…` | https://huggingface.co/ByteDance-Seed/SeedVR2-3B | Apache-2.0 | `/app/weights_dl` (DiT converted to bf16 at build) | x4 base model |
| Real-ESRGAN `RealESRGAN_x2plus` (base of our two x2 models) | release v0.2.1 | https://github.com/xinntao/Real-ESRGAN | BSD-3-Clause | fine-tuned copies in `/app/weights` | x2 base model |
| Real-ESRGAN `RealESRGAN_x4plus.pth` | release v0.1.0, sha256 `4fa0d389…` | https://github.com/xinntao/Real-ESRGAN | BSD-3-Clause | `/app/weights_dl` | x4 fallback when SeedVR2 does not fit the time budget |
| RRDBNet architecture (re-implemented in `app/rrdbnet.py`, same layout as BasicSR) | — | https://github.com/XPixelGroup/BasicSR | Apache-2.0 (BasicSR) / BSD-3-Clause (Real-ESRGAN) | `app/rrdbnet.py` | x2 / x4 Real-ESRGAN network |
| OpenAI CLIP RN50 weights `RN50.pt` | sha256 `afeb0e10…` (the validator pins the same file) | https://github.com/openai/CLIP | MIT | `/app/weights_dl/clip-RN50-afeb0e10.pt` | router image encoder |
| piq (CLIP model code `piq.feature_extractors.clip`, a port of OpenAI's MIT code) | 0.8.0 | https://github.com/photosynthesis-team/piq | Apache-2.0 | pip | router image encoder code |

## Our weights (`/app/weights`, Apache-2.0 like the rest of this repository)

| File | What it is | Base | Training data |
| --- | --- | --- | --- |
| `x2_screen_realesrgan.safetensors` | Real-ESRGAN x2plus fine-tuned on screen content (step 6000) | RealESRGAN_x2plus (BSD-3) | screen recordings and own synthetic screens |
| `x2_other_realesrgan.safetensors` | Real-ESRGAN x2plus fine-tuned on AI video + 3D render (step 10,000, EMA) | RealESRGAN_x2plus (BSD-3) | own AI clips, Blender films, own Blender scenes |
| `x4_screen_seedvr2_lora.safetensors` | LoRA rank 32 on the SeedVR2-3B DiT video branch, screen content (step 1500, EMA, bf16) | SeedVR2-3B (Apache-2.0) | as x2 screen |
| `x4_other_seedvr2_lora.safetensors` | LoRA rank 32 on the SeedVR2-3B DiT video branch, AI video + 3D render (step 2000, EMA, bf16) | SeedVR2-3B (Apache-2.0) | as x2 other |
| `router_head.safetensors`, `router_head.json` | 3-class logistic regression (ai / render / screen) on CLIP RN50 embeddings; the entry routes on p(screen) | trained from scratch | low-res versions of the training clips |

Training data licences (originals): CC0 / public domain, CC BY (2.0, 3.0, 4.0), CC BY-SA (3.0, 4.0), and own work (own Blender scenes with
CC0 Poly Haven assets; own synthetic screen recordings; own AI clips generated with Apache-2.0 models). No practice-pack item that is
evaluation-only was used for training or for choosing checkpoints or settings.

## Runtime libraries (not models)

| Component | Version | Source | Licence | Location |
| --- | --- | --- | --- | --- |
| PyTorch official image `pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime` | 2.14.1, pinned by digest | https://hub.docker.com/r/pytorch/pytorch | PyTorch BSD-3-Clause; Python and system packages under their own licences; NVIDIA CUDA 12.6 and cuDNN 9 runtime libraries under NVIDIA's redistribution licences | base image |
| FFmpeg and ffprobe, static build `mwader/static-ffmpeg` | 9.0, pinned by digest | https://github.com/wader/static-ffmpeg | GPL-3.0-or-later, run as a separate program | `/usr/local/bin/ffmpeg`, `/usr/local/bin/ffprobe` |
| diffusers | 0.43.0 | https://github.com/huggingface/diffusers | Apache-2.0 | pip (imported by the SeedVR VAE code) |
| huggingface_hub | 2.4.0 | https://github.com/huggingface/huggingface_hub | Apache-2.0 | pip (dependency of diffusers; offline at run time) |
| omegaconf | 2.4.0 | https://github.com/omry/omegaconf | BSD-3-Clause | pip (SeedVR configs) |
| einops | 0.8.2 | https://github.com/arogozhnikov/einops | MIT | pip |
| rotary-embedding-torch | 0.5.3 | https://github.com/lucidrains/rotary-embedding-torch | MIT | pip (SeedVR DiT) |
| PyYAML | 6.0.3 | https://github.com/yaml/pyyaml | MIT | pip |
| safetensors | 0.8.0 | https://github.com/huggingface/safetensors | Apache-2.0 | pip |
| tqdm | 4.70.1 | https://github.com/tqdm/tqdm | MPL-2.0 AND MIT | pip (progress bars imported by the SeedVR sampler; produces no output) |
| git, curl, ca-certificates | distribution packages | Ubuntu | GPL-2.0 / curl licence / MPL-2.0 | build-time tools only |

Packages installed by pip as dependencies of the ones above keep their own licences (all permissive; none is a model).
