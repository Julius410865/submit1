#!/usr/bin/env python3
"""Developer step (not run in the image): write our fine-tuned weights into submit/weights/ as safetensors.
  x2_screen_realesrgan.safetensors   runs/x2_SCR/best.pth (step 6000; Real-ESRGAN x2plus fine-tuned on screen content)
  x2_other_realesrgan.safetensors    runs/x2_SHARED/ema_010000.pth (step 10k; fine-tuned on AI video + 3D render)
  x4_screen_seedvr2_lora.safetensors runs/x4_SCREEN_SVR2/best.pt  (step 1500; EMA LoRA r32, bf16)
  x4_other_seedvr2_lora.safetensors  runs/x4_AIR_SVR2/best.pt     (step 2000; EMA LoRA r32, bf16)
  router_head.safetensors + .json    router/router_v1.pt (3-class head on CLIP RN50 embeddings)
usage: python export_weights.py"""
import json
from pathlib import Path
import torch
from safetensors.torch import save_file
R = Path("/workspace/sr"); O = Path(__file__).resolve().parent.parent / "weights"; O.mkdir(exist_ok=True)
def esr(p): s = torch.load(p, map_location="cpu", weights_only=True); return {k: v.contiguous() for k, v in s.get("params_ema", s.get("params", s)).items()}
save_file(esr(R / "runs/x2_SCR/best.pth"), O / "x2_screen_realesrgan.safetensors")
save_file(esr(R / "runs/x2_SHARED/ema_010000.pth"), O / "x2_other_realesrgan.safetensors")
for src, dst in (("runs/x4_SCREEN_SVR2/best.pt", "x4_screen_seedvr2_lora.safetensors"), ("runs/x4_AIR_SVR2/best.pt", "x4_other_seedvr2_lora.safetensors")):
    c = torch.load(R / src, map_location="cpu", weights_only=True); assert c["rank"] == 32 and c["alpha"] == 32.0
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in c["lora"].items()}, O / dst, metadata={"step": str(c["step"]), "rank": "32", "alpha": "32"})
h = torch.load(R / "router/router_v1.pt", map_location="cpu", weights_only=False)
save_file({k: h[k].float().contiguous() for k in ("W", "b", "mean", "std")}, O / "router_head.safetensors")
(O / "router_head.json").write_text(json.dumps({"classes": h["classes"], "features": h["features"], "l2": h["l2"], "threshold_screen": 0.5}, indent=1))
for f in sorted(O.iterdir()): print(f"{f.stat().st_size / 1e6:8.1f} MB  {f.name}")
