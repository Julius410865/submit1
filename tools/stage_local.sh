#!/bin/bash
# Local test outside Docker: mirror the image's /app layout with symlinks (code and our weights from this folder, big upstream files from
# the development tree), then run run.sh against it.
#   tools/stage_local.sh STAGE_DIR
#   CONTENDER_APP_DIR=STAGE_DIR PYTHON=/venv/main/bin/python EXTRA_PATH=/workspace/sr/bin sh run.sh INPUT_DIR OUTPUT_DIR
set -euo pipefail
S=${1:?stage dir}; SUB=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$S/third_party" "$S/weights_dl"
ln -sfn "$SUB/app" "$S/app"; ln -sfn "$SUB/weights" "$S/weights"; ln -sfn "$SUB/run.sh" "$S/run.sh"
ln -sfn /workspace/sr/third_party/SeedVR "$S/third_party/SeedVR"
ln -sfn /workspace/sr/weights_dl/SeedVR2-3B/seedvr2_ema_3b_bf16.pth "$S/weights_dl/seedvr2_ema_3b_bf16.pth"
ln -sfn /workspace/sr/weights_dl/SeedVR2-3B/ema_vae.pth "$S/weights_dl/ema_vae.pth"
ln -sfn /root/.cache/torch/hub/checkpoints/clip-RN50-afeb0e10.pt "$S/weights_dl/clip-RN50-afeb0e10.pt"
ln -sfn /workspace/sr/weights_dl/RealESRGAN_x4plus.pth "$S/weights_dl/RealESRGAN_x4plus.pth"
echo "staged $S"
