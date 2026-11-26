# Generative upscaling entry (competition sn85-upscaling-006): a screen / other content router in front of four specialists.
#   x2 screen -> Real-ESRGAN x2 fine-tuned on screen content      x2 other -> Real-ESRGAN x2 fine-tuned on AI video + 3D render
#   x4 screen -> SeedVR2-3B + screen LoRA                         x4 other -> SeedVR2-3B + AI/render LoRA (one shared base)
# The build has network access but no GPU; the run has one A100 80 GB, no network and a read-only root filesystem, so code,
# libraries AND weights are all installed here. Only FROM, COPY, RUN, ENV and WORKDIR are used (the sandbox builder is not Docker).
# Every download is pinned by content: a sha256 check in the same RUN step or a 40-hex git commit. Licences: LICENSES.md.

# pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime (PyTorch 2.14.1, CUDA 12.6, Python 3.12 in /usr/local), pinned by digest.
FROM pytorch/pytorch@sha256:1262abc856a428933c0477b4be87079173a0b087b7691c47fcb396b7b5775c56

# ffmpeg + ffprobe 9.0, static build with libx264 (mwader/static-ffmpeg:9.0), the build the VidAIO examples use.
COPY --from=mwader/static-ffmpeg@sha256:b90574a4e2ae62b763c39c384526689e7eb435da6398f4fb3f6c3f1c6a14ce33 /ffmpeg /ffprobe /usr/local/bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Python packages the SeedVR2 code and the router import (versions = the environment every reported score was measured in).
RUN python3 -m pip install --no-cache-dir \
    diffusers==0.43.0 omegaconf==2.4.0 einops==0.8.2 rotary-embedding-torch==0.5.3 PyYAML==6.0.3 \
    safetensors==0.8.0 tqdm==4.70.1 piq==0.8.0 huggingface_hub==2.4.0

WORKDIR /app

# SeedVR model code (Apache-2.0), pinned commit.
RUN git clone https://github.com/ByteDance-Seed/SeedVR.git /app/third_party/SeedVR \
 && cd /app/third_party/SeedVR && git checkout e4de8c24441a67e1b7df56abea10645059bb1185 && rm -rf .git

# SeedVR2-3B weights (Apache-2.0, Hugging Face revision 37255ff8cccfb01071b87f635a5948ca8d53117c). The DiT is converted to bf16 in the
# same step (inference runs it in bf16; 6.8 GB instead of 13.6 GB) and the fp32 file is removed.
COPY tools/convert_seedvr2_bf16.py /app/tools/convert_seedvr2_bf16.py
RUN mkdir -p /app/weights_dl && cd /app/weights_dl \
 && curl -fsSL --retry 5 -o seedvr2_ema_3b.pth https://huggingface.co/ByteDance-Seed/SeedVR2-3B/resolve/37255ff8cccfb01071b87f635a5948ca8d53117c/seedvr2_ema_3b.pth \
 && echo "6bcc5ac59447e97b100477480aebb01be2ec724c8340bb83faae21f64848604b  seedvr2_ema_3b.pth" | sha256sum -c - \
 && python3 /app/tools/convert_seedvr2_bf16.py seedvr2_ema_3b.pth seedvr2_ema_3b_bf16.pth \
 && rm -f seedvr2_ema_3b.pth
RUN cd /app/weights_dl \
 && curl -fsSL --retry 5 -o ema_vae.pth https://huggingface.co/ByteDance-Seed/SeedVR2-3B/resolve/37255ff8cccfb01071b87f635a5948ca8d53117c/ema_vae.pth \
 && echo "c7df8a67e68b7f9aca3d5d2153d2ce8ab4373687741a0f9ce87cb356ace51cac  ema_vae.pth" | sha256sum -c -

# OpenAI CLIP RN50 (MIT), the original release the validator also pins: the router's image encoder.
RUN cd /app/weights_dl \
 && curl -fsSL --retry 5 -o clip-RN50-afeb0e10.pt https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt \
 && echo "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762  clip-RN50-afeb0e10.pt" | sha256sum -c -

# Real-ESRGAN x4plus (BSD-3-Clause): the fast x4 fallback when SeedVR2 would not fit the batch time budget.
RUN cd /app/weights_dl \
 && curl -fsSL --retry 5 -o RealESRGAN_x4plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
 && echo "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1  RealESRGAN_x4plus.pth" | sha256sum -c -

# Our code and our fine-tuned weights (Apache-2.0, see LICENSE): routed models, LoRA add-ons, the router head.
COPY run.sh /app/run.sh
COPY app /app/app
COPY weights /app/weights
RUN chmod 0755 /app/run.sh && chmod -R a+rX /app

# Fail the build, not the evaluation, when something the run relies on is missing (no GPU at build: CUDA is checked at run time).
RUN ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libx264 && ffprobe -version >/dev/null \
 && command -v timeout >/dev/null && command -v sed >/dev/null \
 && test -s /app/weights_dl/seedvr2_ema_3b_bf16.pth && test -s /app/weights_dl/ema_vae.pth && test -s /app/third_party/SeedVR/pos_emb.pt \
 && test -s /app/third_party/SeedVR/configs_3b/main.yaml \
 && cd /app/app && python3 -c "import sys; sys.path.insert(1, '/app/third_party/SeedVR'); \
import torch, sr_common, rrdbnet, router, svr2, entry, flash_attn; \
import models.dit_v2.nadit, models.video_vae_v3.modules.attn_video_vae; \
from safetensors.torch import load_file; [load_file('/app/weights/' + f) for f in ('x2_screen_realesrgan.safetensors', 'x2_other_realesrgan.safetensors', \
'x4_screen_seedvr2_lora.safetensors', 'x4_other_seedvr2_lora.safetensors', 'router_head.safetensors')]; \
assert torch.__version__.startswith('2.14.1'), torch.__version__; print('entry imports ok')"
