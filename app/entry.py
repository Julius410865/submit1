#!/usr/bin/env python3
"""Batch driver of the entry (our code). /app/run.sh calls it once per batch:  entry.py INPUT_DIR OUTPUT_DIR --deadline <unix seconds>

Per item (named by its sha256, task in the hidden file .vidaio-next-upscale-task-<name>):
  1. route: app/router.py -> "screen" or "other" (AI video / 3D render / anything else); on any router error -> "other";
  2. model chain from app/config.json for (upscale factor, route), e.g. x4 other: SeedVR2 + AI/render LoRA -> Real-ESRGAN x4 -> Lanczos;
     a model is skipped when its estimated time (frames x measured seconds per frame, + loading) does not fit before the deadline
     while keeping a Lanczos reserve for every item still waiting;
  3. low-resolution self-check: the validator's gate (Lanczos4 down to the input size, Gaussian sigma 1, luma PSNR) must be >= GATE_DB,
     otherwise the next model in the chain is used;
  4. encode: H.264, BT.709 limited range, the input's frame count and frame rate, exactly the target size, CRF 10 (coarser only if the
     file would exceed its share of the 2 GiB batch budget); written as a hidden partial file, then renamed into place.
Cheap items run first (x2 before x4, short before long) so a slow model can never starve the rest. Every failure is caught per item:
the process exits 0, and run.sh Lanczos-encodes anything still missing.
Time savings without changing any output: SeedVR2 is built on the meta device (svr2.py) and loaded in a background thread from the first
second of the batch, overlapping the router and the x2 clips; each clip's x264 encode runs in a CPU thread while the GPU takes the next clip."""
import argparse, json, os, subprocess, sys, time, traceback
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent; APP = HERE.parent
sys.path.insert(0, str(HERE))
import numpy as np, torch  # noqa: E402
from sr_common import probe, read_yuv, encode, lowres_psnr, yuv420_to_rgb, rgb_to_yuv420  # noqa: E402

CFG = json.loads((HERE / "config.json").read_text()); GATE_DB = CFG["gate_db"]; FF, FP = "ffmpeg", "ffprobe"
MAX_FILE, BATCH_BYTES = 500_000_000, 1_800_000_000


def log(*a): print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


class ESRGAN:
    def __init__(self, path, scale):
        from rrdbnet import RRDBNet
        if str(path).endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(str(path))
        else:
            sd = torch.load(str(path), map_location="cpu", weights_only=True); sd = sd.get("params_ema", sd.get("params", sd))
        self.net = RRDBNet(3, 3, scale=scale); self.net.load_state_dict(sd, strict=True)
        self.net = self.net.half().cuda().eval().to(memory_format=torch.channels_last)

    @torch.no_grad()
    def upscale(self, iy, iuv, scale):
        oy, ouv = [], []
        for i in range(0, len(iy), 4):
            x = yuv420_to_rgb(torch.from_numpy(np.ascontiguousarray(iy[i:i + 4])).cuda(), torch.from_numpy(np.ascontiguousarray(iuv[i:i + 4])).cuda())
            with torch.autocast("cuda", dtype=torch.float16):
                o = self.net(x.half().contiguous(memory_format=torch.channels_last))
            Y, UV = rgb_to_yuv420(o.float()); oy.append(Y.cpu().numpy()); ouv.append(UV.cpu().numpy())
        return np.concatenate(oy), np.concatenate(ouv)


class Models:
    """Model cache for one batch. Every model is loaded at most once per batch. `preload` starts a load in a background thread (SeedVR2 at
    the very start of the batch, so its loading overlaps the router and the x2 clips); `get` waits for it if it is still loading.
    SeedVR2 holds both LoRAs; a route only switches the active add-on (~10 ms)."""

    def __init__(self):
        self.cache, self.pending, self.started = {}, {}, {}

    @staticmethod
    def key(name): return name.split(":")[0] if name.startswith("svr2") else name

    def _load(self, key):
        t = time.time(); m = CFG["models"][key]
        if key == "svr2":
            from svr2 import SeedVR2
            mdl = SeedVR2({k: APP / v for k, v in m["loras"].items()}, tile=tuple(m["tile"]), overlap=m["overlap"], max_frames=m["max_frames"])
        else:
            mdl = ESRGAN(APP / m["file"], m["scale"])
        log(f"loaded {key} in {time.time() - t:.1f} s"); return mdl

    def preload(self, key):
        if key in self.cache or key in self.pending: return
        import concurrent.futures as cf
        self.started[key] = time.time(); self.pending[key] = cf.ThreadPoolExecutor(1, thread_name_prefix=f"load-{key}").submit(self._load, key)

    def load_seconds_left(self, name, load_s):
        k = self.key(name)
        if k in self.cache: return 0.0
        if k in self.pending: return max(0.0, load_s.get(k, 0) - (time.time() - self.started[k]))
        return load_s.get(k, 0)

    def get(self, name):
        k = self.key(name)
        if k not in self.cache:
            self.cache[k] = self.pending.pop(k).result() if k in self.pending else self._load(k)
        mdl = self.cache[k]
        if k == "svr2": mdl.use(name.split(":")[1])
        return mdl


def lanczos(src, dst, W, H, crf):
    subprocess.run([FF, "-v", "error", "-nostdin", "-y", "-i", str(src), "-vf", f"scale={W}:{H}:flags=lanczos,setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709",
                    "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-color_range", "tv", "-fps_mode", "passthrough", "-an", "-movflags", "+faststart", "-f", "mp4", str(dst)], check=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--deadline", type=float, required=True)
    a = ap.parse_args(); inp, out = Path(a.inp), Path(a.out); t0 = time.time()
    spf = dict(CFG["seconds_per_frame"]); load_s = CFG["load_seconds"]
    items = []
    for f in sorted(p for p in inp.iterdir() if p.is_file() and not p.name.startswith(".")):
        try:
            task = json.loads((inp / f".vidaio-next-upscale-task-{f.name}").read_text()); w, h, n, fps = probe(f, FP)
            items.append({"name": f.name, "path": f, "scale": int(task["upscale_factor"]), "W": int(task["target_width"]), "H": int(task["target_height"]),
                          "w": w, "h": h, "n": n, "fps": fps})
        except Exception:
            log("cannot read task/probe", f.name); traceback.print_exc()
    log(f"{len(items)} items, {a.deadline - time.time():.0f} s to the deadline")
    models = Models()
    if any(it["scale"] == 4 for it in items): models.preload("svr2")      # the heavy model loads while the router and the x2 clips run
    if any(it["scale"] == 2 for it in items):                               # both small x2 models load while the router decides
        models.preload("esr_x2_other"); models.preload("esr_x2_screen")
    try:
        from router import Router
        router = Router(ffmpeg=FF)
    except Exception:
        router = None; log("router unavailable, every item -> other"); traceback.print_exc()
    for it in items:
        try: it.update(router(it["path"], it["w"], it["h"], it["n"], it["scale"]) if router else {"route": "other"})
        except Exception:
            it["route"] = "other"; log("router failed on", it["name"]); traceback.print_exc()
        log(f"{it['name'][:12]} x{it['scale']} {it['w']}x{it['h']} {it['n']} fr -> {it['route']} (p_screen {it.get('p_screen', '-')})")
    del router; torch.cuda.empty_cache()
    items.sort(key=lambda it: (it["scale"], it["n"]))
    import concurrent.futures as cf
    enc = cf.ThreadPoolExecutor(1, thread_name_prefix="encode"); pending = []   # x264 runs on the CPU while the GPU starts the next clip

    def finish(it, k, Y, UV, gate, model, t_start):
        name, final, tmp = it["name"], out / it["name"], out / f".partial-{it['name']}"
        try:
            used = sum(p.stat().st_size for p in out.iterdir() if p.is_file()); allowance = min(MAX_FILE, (BATCH_BYTES - used) // (len(items) - k))
            for crf in (10, 14, 18, 23):
                encode(Y, UV, it["fps"], tmp, crf, FF)
                if tmp.stat().st_size <= allowance: break
            os.chmod(tmp, 0o644); os.replace(tmp, final)
            log(f"{name[:12]}: {model} done, {time.time() - t_start:.1f} s incl. encode, low-res check {gate:.2f} dB, {final.stat().st_size / 1e6:.1f} MB")
        except Exception:
            log(f"{name[:12]}: encode failed, Lanczos instead"); traceback.print_exc(); tmp.unlink(missing_ok=True)
            try: lanczos(it["path"], tmp, it["W"], it["H"], 14); os.chmod(tmp, 0o644); os.replace(tmp, final)
            except Exception: traceback.print_exc(); tmp.unlink(missing_ok=True)

    for k, it in enumerate(items):
        name, W, H, n = it["name"], it["W"], it["H"], it["n"]; final = out / name; tmp = out / f".partial-{name}"
        reserve = sum(x["n"] * spf["lanczos"] + 5 for x in items[k + 1:]) + 10 * sum(not f.done() for f in pending)
        done = False
        for model in CFG["routes"][str(it["scale"])][it["route"]]:
            left = a.deadline - time.time() - reserve
            est = n * spf[Models.key(model)] + (0 if model == "lanczos" else models.load_seconds_left(model, load_s))
            if model != "lanczos" and est * 1.15 > left:
                log(f"{name[:12]}: skip {model} (needs ~{est:.0f} s, {left:.0f} s left)"); continue
            try:
                t = time.time()
                if model == "lanczos":
                    used = sum(p.stat().st_size for p in out.iterdir() if p.is_file()); allowance = min(MAX_FILE, (BATCH_BYTES - used) // (len(items) - k))
                    lanczos(it["path"], tmp, W, H, 12)
                    if tmp.stat().st_size > allowance: lanczos(it["path"], tmp, W, H, 28)
                    os.chmod(tmp, 0o644); os.replace(tmp, final); log(f"{name[:12]}: lanczos done in {time.time() - t:.1f} s"); done = True; break
                iy, iuv = read_yuv(it["path"], it["w"], it["h"], FF)
                mdl = models.get(model); t = time.time()              # model time only (a background load may have been waited for)
                Y, UV = mdl.upscale(iy, iuv, it["scale"])
                assert Y.shape == (len(iy), H, W) and len(iy) == n, f"geometry {Y.shape} vs {(n, H, W)}"
                gate = lowres_psnr(Y, iy, it["scale"])
                if gate < GATE_DB:
                    log(f"{name[:12]}: {model} low-res check {gate:.2f} dB < {GATE_DB}: next model"); continue
                kk = Models.key(model); spf[kk] = 0.5 * spf[kk] + 0.5 * (time.time() - t) / n      # adapt the estimate to this GPU
                pending.append(enc.submit(finish, it, k, Y, UV, gate, model, t)); del iy, iuv; done = True
                break
            except Exception:
                log(f"{name[:12]}: {model} failed"); traceback.print_exc(); tmp.unlink(missing_ok=True); torch.cuda.empty_cache()
        if not done: log(f"{name[:12]}: no output (run.sh falls back to Lanczos)")
    for f in pending: f.result()
    enc.shutdown(wait=True)
    log(f"batch done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    sys.exit(0)
