"""SeedVR2-3B one-step x4 upscaling for the entry, with our two LoRA add-ons on one shared base (x4 screen, x4 AI + 3D render).

Upstream (Apache-2.0): code ByteDance-Seed/SeedVR @ e4de8c24441a67e1b7df56abea10645059bb1185 (cloned at build into /app/third_party/SeedVR),
weights ByteDance-Seed/SeedVR2-3B @ 37255ff8cccfb01071b87f635a5948ca8d53117c (DiT converted to bf16 at build by tools/convert_seedvr2_bf16.py).
Path (identical to the one every reported score used): low-res frames -> BT.709 RGB -> bicubic to the target size -> replicate-pad to a
multiple of 16 -> VAE encode -> DiT one step from noise (seed 42, the positive text embedding, cfg 1) -> VAE decode -> crop -> BT.709 YUV.
Our changes to upstream behaviour: padding instead of DivisibleCrop (keeps the exact target geometry); no wavelet colour fix (upstream does
not ship it; its README points to StableSR's, a non-commercial licence); spatial tiles (TILE px, OVERLAP px, linear ramps) so a full-HD clip
fits; SDPA attention (app/flash_attn.py) and PyTorch norms instead of flash-attn / Apex; a file-based single-process group (no TCP port)."""
import math, os, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

APP = Path(os.path.abspath(__file__)).parent.parent; SEEDVR = APP / "third_party" / "SeedVR"; WD = APP / "weights_dl"; WO = APP / "weights"
for p in (os.path.dirname(os.path.abspath(__file__)), str(SEEDVR)):
    if p not in sys.path: sys.path.insert(0, p)
from sr_common import yuv420_to_rgb, rgb_to_yuv420  # noqa: E402

SEED = 42


class RMSNorm(nn.Module):
    def __init__(self, dim, eps, elementwise_affine):
        super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x):
        y = (x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(dtype=x.dtype)
        return y * self.weight if self.weight is not None else y


def _get_norm_layer(norm_type):
    def make(dim, eps, elementwise_affine):
        if norm_type is None: return nn.Identity()
        if norm_type in ("layer", "fusedln"): return nn.LayerNorm(dim, eps=eps, elementwise_affine=elementwise_affine)
        if norm_type in ("rms", "fusedrms"): return RMSNorm(dim, eps, elementwise_affine)
        raise NotImplementedError(norm_type)
    return make


class LoRALinear(nn.Module):
    """y = base(x) + x A^T B^T * alpha / rank. A / B are stored in bf16 (inference already ran them in bf16)."""

    def __init__(self, base, rank, alpha):
        super().__init__(); self.base, self.scale = base, alpha / rank; self.in_features, self.out_features = base.in_features, base.out_features
        self.A = nn.Parameter(torch.zeros(rank, base.in_features, device=base.weight.device, dtype=torch.bfloat16), requires_grad=False)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.bfloat16), requires_grad=False)

    @property
    def weight(self): return self.base.weight

    @property
    def bias(self): return self.base.bias

    def forward(self, x):
        return self.base(x) + (x @ self.A.to(x.dtype).t() @ self.B.to(x.dtype).t()) * self.scale


def _video_linear(name):
    parts = name.split(".")
    return "txt" not in parts and ("vid" in parts or "all" in parts)


def _start_process_group():
    import torch.distributed as dist
    for k, v in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")): os.environ.setdefault(k, v)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method=f"file:///tmp/svr2_pg_{os.getpid()}", rank=0, world_size=1)


def _pad_t(v):
    t = v.shape[1]; need = 0 if (t - 1) % 4 == 0 else 4 - (t - 1) % 4
    return torch.cat([v, v[:, -1:].expand(-1, need, -1, -1)], 1) if need else v


def _starts(L, t, ov):
    if t >= L: return [0]
    n = math.ceil((L - ov) / (t - ov)); return [round(k * (L - t) / (n - 1)) for k in range(n)]


def _ramp(t, start, L, r):
    w = torch.ones(t)
    if start > 0: w[:r] = torch.linspace(0, 1, r + 2)[1:-1]
    if start + t < L: w[-r:] = torch.linspace(1, 0, r + 2)[1:-1]
    return w


class SeedVR2:
    def __init__(self, loras, tile=(576, 1024), overlap=96, ramp=64, max_frames=121, rank=32, alpha=32.0, meta_init=True):
        """loras: {name: path to a safetensors file of LoRA A/B tensors}."""
        _start_process_group()
        import models.dit_v2.nadit as nadit, models.dit_v2.normalization as normmod
        nadit.get_norm_layer = _get_norm_layer; normmod.get_norm_layer = _get_norm_layer
        from common.config import load_config
        from omegaconf import OmegaConf
        from projects.video_diffusion_sr.infer import VideoDiffusionInfer
        from safetensors.torch import load_file
        cwd = os.getcwd(); os.chdir(SEEDVR)   # the config files include each other by relative path
        try:
            cfg = load_config(str(SEEDVR / "configs_3b" / "main.yaml")); r = VideoDiffusionInfer(cfg); OmegaConf.set_readonly(r.config, False)
            r.config.vae.checkpoint = str(WD / "ema_vae.pth"); r.config.diffusion.timesteps.sampling.steps = 1; r.config.diffusion.cfg.scale = 1.0
            # meta_init: build the DiT on PyTorch's meta device (upstream's own init_with_meta_device path) instead of allocating and
            # randomly initialising 3.4 B fp32 parameters on the CPU that the checkpoint overwrites anyway; same weights, much faster load.
            if meta_init: OmegaConf.set_struct(r.config, False); r.config.dit.init_with_meta_device = True
            r.configure_dit_model(device="cuda", checkpoint=str(WD / "seedvr2_ema_3b_bf16.pth")); r.configure_vae_model(); r.configure_diffusion()
        finally:
            os.chdir(cwd)
        r.dit.requires_grad_(False).to(dtype=torch.bfloat16).eval()
        if hasattr(r.vae, "set_memory_limit"): r.vae.set_memory_limit(**r.config.vae.memory_limit)
        r.vae.set_causal_slicing(split_size=4, memory_device="same")
        self.r = r; self.pos = torch.load(SEEDVR / "pos_emb.pt", map_location="cuda", weights_only=True).to(dtype=torch.bfloat16)
        targets = []
        for pn, parent in list(r.dit.named_modules()):
            for cn, child in list(parent.named_children()):
                full = f"{pn}.{cn}" if pn else cn
                if isinstance(child, nn.Linear) and full.startswith("blocks.") and _video_linear(full): targets.append((parent, cn))
        for parent, cn in targets: setattr(parent, cn, LoRALinear(getattr(parent, cn), rank, alpha))
        self.mods = dict(r.dit.named_modules()); self.loras = {k: load_file(str(v), device="cuda") for k, v in loras.items()}
        for k, sd in self.loras.items():
            want = {f"{n}.{s}" for n, m in self.mods.items() if isinstance(m, LoRALinear) for s in ("A", "B")}
            assert set(sd) == want, f"LoRA {k}: {len(set(sd) ^ want)} keys differ from the injected layers"
        self.active = None; self.tile, self.overlap, self.ramp, self.max_frames = tile, overlap, ramp, max_frames

    def use(self, name):
        if name == self.active: return
        for key, v in self.loras[name].items():
            n, leaf = key.rsplit(".", 1); getattr(self.mods[n], leaf).data.copy_(v)
        self.active = name

    @torch.no_grad()
    def _x0(self, lat):
        from models.dit_v2 import na
        r = self.r; g = torch.Generator(device="cuda"); g.manual_seed(SEED)
        noise = torch.randn(lat.shape, generator=g, device=lat.device, dtype=lat.dtype); cond = r.get_condition(noise, lat, task="sr")
        latents, shapes = na.flatten([noise]); latents_cond, _ = na.flatten([cond]); text, text_shapes = na.flatten([self.pos])
        t = r.sampler.timesteps.timesteps[-1]
        pred = r.dit(vid=torch.cat([latents, latents_cond], dim=-1), txt=text, vid_shape=shapes, txt_shape=text_shapes, timestep=t.reshape(1)).vid_sample
        x0, _ = r.schedule.convert_from_pred(pred, r.sampler.prediction_type, latents, t)
        return na.unflatten(x0, shapes)[0]

    @torch.no_grad()
    def _tile_pass(self, v):
        with torch.autocast("cuda", torch.bfloat16):
            lat = self.r.vae_encode([_pad_t(v).to(torch.bfloat16)])[0]; out = self.r.vae_decode([self._x0(lat)])[0]
        return out[:, :v.shape[1]].float().clamp(-1, 1)

    @torch.no_grad()
    def upscale(self, iy, iuv, scale=4):
        """iy (n,h,w) / iuv (n,2,h/2,w/2) uint8 numpy -> (Y, UV) uint8 numpy at x`scale`."""
        n, h, w = iy.shape; H, W = h * scale, w * scale; oy, ouv = [], []
        for s0 in range(0, n, self.max_frames):
            ly = torch.from_numpy(np.ascontiguousarray(iy[s0:s0 + self.max_frames])).cuda(); luv = torch.from_numpy(np.ascontiguousarray(iuv[s0:s0 + self.max_frames])).cuda()
            up = F.interpolate(yuv420_to_rgb(ly, luv), size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)
            v = F.pad(up, (0, (-W) % 16, 0, (-H) % 16), mode="replicate").mul(2).sub(1).permute(1, 0, 2, 3).contiguous().to(torch.bfloat16); del up
            m, Hp, Wp = v.shape[1], v.shape[2], v.shape[3]
            th, tw = self.tile if Wp >= Hp else self.tile[::-1]; th, tw = min(th, Hp), min(tw, Wp)
            acc = torch.zeros(3, m, Hp, Wp, device="cuda"); wsum = torch.zeros(1, 1, Hp, Wp, device="cuda")
            for y in _starts(Hp, th, self.overlap):
                for x in _starts(Wp, tw, self.overlap):
                    o = self._tile_pass(v[:, :, y:y + th, x:x + tw])
                    wt = (_ramp(th, y, Hp, self.ramp)[:, None] * _ramp(tw, x, Wp, self.ramp)[None]).cuda()[None, None]
                    acc[:, :, y:y + th, x:x + tw] += o * wt; wsum[:, :, y:y + th, x:x + tw] += wt; del o
            rgb = (acc / wsum)[:, :, :H, :W].add(1).div(2).clamp(0, 1).permute(1, 0, 2, 3); del acc, v
            for i in range(0, m, 8):
                Y, UV = rgb_to_yuv420(rgb[i:i + 8].contiguous()); oy.append(Y.cpu().numpy()); ouv.append(UV.cpu().numpy())
            del rgb; torch.cuda.empty_cache()
        return np.concatenate(oy), np.concatenate(ouv)
