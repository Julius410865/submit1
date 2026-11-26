"""Shared ops of the entry (our code): BT.709 limited-range YUV 4:2:0 <-> RGB (the colour path every model was trained and scored with),
the validator's low-resolution gate (OpenCV-equivalent Lanczos4 x2 / x4 downscale + Gaussian sigma 1 on luma), raw-frame video I/O.
Named sr_common (not common) so it can never shadow SeedVR's own `common` package."""
import math
import numpy as np, torch
from torch.nn import functional as F

KR, KB = 0.2126, 0.0722; KG = 1.0 - KR - KB


def yuv420_to_rgb(y, uv):
    """y: (N,1,H,W) or (N,H,W) uint8/float 0-255, uv: (N,2,H/2,W/2) -> RGB float (N,3,H,W), clamped to [0,1]."""
    if y.dim() == 3: y = y[:, None]
    y = y.float(); uv = F.interpolate(uv.float(), scale_factor=2, mode="bilinear", align_corners=False)
    l = (y - 16.0) / 219.0; cb = (uv[:, :1] - 128.0) / 224.0; cr = (uv[:, 1:] - 128.0) / 224.0
    r = l + 2 * (1 - KR) * cr; g = l - (2 * KB * (1 - KB) / KG) * cb - (2 * KR * (1 - KR) / KG) * cr; b = l + 2 * (1 - KB) * cb
    return torch.cat([r, g, b], 1).clamp(0, 1)


def rgb_to_luma255(rgb):
    """RGB [0,1] -> BT.709 limited-range luma in 8-bit units (float, unrounded)."""
    return 16.0 + 219.0 * (KR * rgb[:, :1] + KG * rgb[:, 1:2] + KB * rgb[:, 2:3])


def rgb_to_yuv420(rgb):
    """RGB [0,1] (N,3,H,W) -> (Y (N,H,W), UV (N,2,H/2,W/2)) uint8, BT.709 limited range, 2x2-averaged chroma."""
    rgb = rgb.float().clamp(0, 1); yp = KR * rgb[:, :1] + KG * rgb[:, 1:2] + KB * rgb[:, 2:3]
    cb = (rgb[:, 2:3] - yp) / (2 * (1 - KB)); cr = (rgb[:, :1] - yp) / (2 * (1 - KR))
    y = (16.0 + 219.0 * yp).round().clamp(0, 255).to(torch.uint8)[:, 0]
    c = F.avg_pool2d(torch.cat([cb, cr], 1), 2)
    uv = (128.0 + 224.0 * c).round().clamp(0, 255).to(torch.uint8)
    return y, uv


def _lanczos4_x2_taps():
    d = np.arange(-3.5, 4.0, 1.0)
    sinc = lambda x: np.sinc(x)
    w = sinc(d) * sinc(d / 4.0)
    return torch.tensor(w / w.sum(), dtype=torch.float32)


_L4 = _lanczos4_x2_taps()


def lanczos4_down2(x):
    """cv2.resize(..., INTER_LANCZOS4) for an exact 2x downscale: output i samples input 2i+0.5 with 8 taps (2i-3..2i+4),
    replicate border. x: (N,C,H,W) float."""
    k = _L4.to(x)
    n, c, h, w = x.shape
    x = F.pad(x, (3, 4, 0, 0), mode="replicate"); x = F.conv2d(x.reshape(n * c, 1, h, w + 7), k.view(1, 1, 1, 8), stride=(1, 2))
    x = F.pad(x, (0, 0, 3, 4), mode="replicate"); x = F.conv2d(x, k.view(1, 1, 8, 1), stride=(2, 1))
    return x.reshape(n, c, h // 2, w // 2)


def _gauss_taps(sigma=1.0):
    r = int(math.ceil(3 * sigma)); x = np.arange(-r, r + 1, dtype=np.float64); g = np.exp(-x * x / (2 * sigma * sigma))
    return torch.tensor(g / g.sum(), dtype=torch.float32)


_G1 = _gauss_taps(1.0)


def gauss_blur(x, sigma=1.0):
    k = _G1.to(x) if sigma == 1.0 else _gauss_taps(sigma).to(x); r = (k.numel() - 1) // 2
    n, c, h, w = x.shape; x = x.reshape(n * c, 1, h, w)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return x.reshape(n, c, h, w)


def lanczos4_down4(x):
    """cv2.resize(..., INTER_LANCZOS4) for an exact 4x downscale: output i samples input 4i+1.5 with the same 8 taps as the 2x case
    (inputs 4i-2..4i+5), replicate border. x: (N,C,H,W) float."""
    k = _L4.to(x); n, c, h, w = x.shape
    x = F.conv2d(F.pad(x.reshape(n * c, 1, h, w), (2, 2, 0, 0), mode="replicate"), k.view(1, 1, 1, 8), stride=(1, 4))
    x = F.conv2d(F.pad(x, (0, 0, 2, 2), mode="replicate"), k.view(1, 1, 8, 1), stride=(4, 1))
    return x.reshape(n, c, h // 4, w // 4)


@torch.no_grad()
def lowres_psnr(out_y, in_y, scale, device="cuda"):
    """The validator's low-resolution consistency gate on luma: output Y (n,H,W) uint8 numpy Lanczos4-downscaled to the input size,
    both Gaussian-blurred (sigma 1), PSNR over all frames (the gate needs >= 28 dB)."""
    down = lanczos4_down2 if scale == 2 else lanczos4_down4; sq, cnt = 0.0, 0
    for i in range(0, len(out_y), 16):
        o = torch.from_numpy(np.ascontiguousarray(out_y[i:i + 16])).to(device).float()[:, None]
        t = torch.from_numpy(np.ascontiguousarray(in_y[i:i + 16])).to(device).float()[:, None]
        d = gauss_blur(down(o)) - gauss_blur(t); sq += float((d.double() ** 2).sum()); cnt += d.numel()
    return 99.0 if sq == 0 else 10 * math.log10(255 ** 2 / (sq / cnt))


def probe(path, ffprobe="ffprobe"):
    """(width, height, frame count, r_frame_rate string) of the first video stream."""
    import json, subprocess
    s = json.loads(subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=width,height,r_frame_rate,nb_read_packets",
                                   "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout)["streams"][0]
    return int(s["width"]), int(s["height"]), int(s["nb_read_packets"]), s["r_frame_rate"]


def read_yuv(path, w, h, ffmpeg="ffmpeg"):
    """Every frame of `path` as raw yuv420p planes: (Y (n,h,w), UV (n,2,h/2,w/2)) uint8 numpy."""
    import subprocess
    raw = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, w * h * 3 // 2)
    return a[:, :w * h].reshape(-1, h, w), a[:, w * h:].reshape(-1, 2, h // 2, w // 2)


def encode(Y, UV, fps, path, crf=10, ffmpeg="ffmpeg"):
    """yuv420p planes -> H.264 MP4 at `path` (any name, container forced), tagged BT.709 limited range. setparams first: ffmpeg >= 7
    treats untagged raw input as BT.601 and would convert the matrix (measured: luma -3.2 levels on reddish content)."""
    import subprocess
    n, H, W = Y.shape
    p = subprocess.Popen([ffmpeg, "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-framerate", str(fps), "-i", "-",
                          "-vf", "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709", "-c:v", "libx264", "-preset", "medium",
                          "-crf", str(crf), "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                          "-fps_mode", "passthrough", "-movflags", "+faststart", "-f", "mp4", str(path)], stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write(Y[i].tobytes()); p.stdin.write(UV[i].tobytes())
    p.stdin.close()
    if p.wait() != 0: raise RuntimeError(f"ffmpeg encode failed for {path}")
