"""Screen / other content router (our model). screen -> the screen specialists; other (AI video, 3D render, anything else) -> the shared
AI + render specialists. The upscale factor is read from the task file, so the router only decides the content family.

Features: OpenAI CLIP RN50 image embeddings (weights clip-RN50-afeb0e10.pt, the original MIT release, downloaded at build with a sha256 check;
model code piq.feature_extractors.clip, Apache-2.0, a port of OpenAI's MIT code) of 6 frames (3 consecutive pairs at 20 / 50 / 80 % of the
clip), 3 crops along the long side, L2-normalised and averaged. Head: our 3-class logistic regression (ai / render / screen) in
weights/router_head.safetensors; the route uses p(screen) only (screen if >= 0.5). Validation: 0 screen/other mistakes on 404 held-out clips
and on the 10 practice items; mixed-content stress set 53/54 (the miss sat at p 0.52)."""
import json, os, subprocess
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from sr_common import yuv420_to_rgb

APP = Path(os.path.abspath(__file__)).parent.parent
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1); STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
POS = (0.2, 0.5, 0.8); THRESHOLD = 0.5


def frame_indices(n):
    out = []
    for p in POS:
        i = min(max(int(round(p * (n - 1))), 0), max(n - 2, 0)); out += [i, min(i + 1, n - 1)]
    return out


class Router:
    def __init__(self, device="cuda", ffmpeg="ffmpeg"):
        from piq.feature_extractors import clip as pclip
        from safetensors.torch import load_file
        self.dev, self.ffmpeg = torch.device(device), ffmpeg
        self.clip = pclip.build_model(torch.jit.load(str(APP / "weights_dl" / "clip-RN50-afeb0e10.pt"), map_location="cpu").eval().state_dict()).float().eval().to(self.dev)
        h = load_file(str(APP / "weights" / "router_head.safetensors")); meta = json.loads((APP / "weights" / "router_head.json").read_text())
        assert meta["classes"] == ["ai", "render", "screen"] and meta["features"] == "clip", meta
        self.W, self.b, self.mu, self.sd = (h[k].to(self.dev, torch.float32) for k in ("W", "b", "mean", "std"))

    def _frames(self, path, w, h, n):
        idx = frame_indices(n); uniq = sorted(set(idx)); sel = "+".join(f"eq(n\\,{i})" for i in uniq)
        raw = subprocess.run([self.ffmpeg, "-v", "error", "-nostdin", "-threads", "2", "-i", str(path), "-vf", f"select={sel},format=yuv420p", "-fps_mode", "passthrough",
                              "-frames:v", str(len(uniq)), "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        fs = w * h * 3 // 2; k = len(raw) // fs; a = np.frombuffer(raw[:k * fs], np.uint8).reshape(k, fs)
        pos = {f: min(j, k - 1) for j, f in enumerate(uniq)}; a = a[[pos[i] for i in idx]]
        return a[:, :w * h].reshape(-1, h, w), a[:, w * h:].reshape(-1, 2, h // 2, w // 2)

    @torch.no_grad()
    def __call__(self, path, w, h, n, scale):
        iy, iuv = self._frames(path, w, h, n)
        rgb = yuv420_to_rgb(torch.from_numpy(np.ascontiguousarray(iy)).to(self.dev), torch.from_numpy(np.ascontiguousarray(iuv)).to(self.dev)).float().clamp(0, 1)
        if scale == 2: rgb = F.interpolate(rgb, scale_factor=0.5, mode="area")
        k, _, hh, ww = rgb.shape; s = 224 / min(hh, ww); H, W = max(224, round(hh * s)), max(224, round(ww * s))
        r = F.interpolate(rgb, size=(H, W), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        L = max(H, W); offs = [0, (L - 224) // 2, L - 224]
        crops = torch.cat([r[:, :, o:o + 224, :224] if H > W else r[:, :, :224, o:o + 224] for o in offs])
        e = self.clip.encode_image((crops - MEAN.to(self.dev)) / STD.to(self.dev), pos_embedding=True).float(); e = e / e.norm(dim=-1, keepdim=True)
        emb = e.view(3, k, -1).mean(0); emb = emb / emb.norm(dim=-1, keepdim=True); v = emb.mean(0); v = v / v.norm()
        p = torch.softmax(((v - self.mu) / self.sd) @ self.W + self.b, 0).cpu().numpy()
        return {"route": "screen" if p[2] >= THRESHOLD else "other", "p_screen": round(float(p[2]), 4), "p_ai": round(float(p[0]), 4), "p_render": round(float(p[1]), 4)}
