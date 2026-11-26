#!/usr/bin/env python3
"""Build step: SeedVR2-3B DiT checkpoint (fp32, 13.6 GB) -> bf16 state dict (6.8 GB) that SeedVR's own loader reads unchanged
(torch.load(..., mmap=True)). Inference runs the DiT in bf16 anyway, so nothing changes numerically.
usage: python convert_seedvr2_bf16.py SRC.pth DST.pth"""
import sys, torch
src, dst = sys.argv[1], sys.argv[2]
sd = torch.load(src, map_location="cpu", mmap=True, weights_only=True)
out = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v.clone()) for k, v in sd.items()}
torch.save(out, dst)
print(f"{len(out)} tensors, {sum(v.numel() for v in out.values()) / 1e9:.2f} B params -> {dst}")
