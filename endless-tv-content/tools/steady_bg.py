#!/usr/bin/env python3
"""Steady background for a locked-off anchor shot: keep the video inside a soft mask around the anchor, and outside it use
one clean background plate, so the studio, skyline and desk stop shimmering between clips.

The plate is the per-pixel median of the video itself (sampled at 1 fps), so it lines up and matches the render's colours
exactly. The mask comes from where the picture actually moves over the whole video (98th-percentile distance from the
median, smoothed, the component under the anchor, filled, grown and feathered). A slow per-channel offset (about 2 s)
follows real lighting drift without copying the clip-to-clip flicker.

    steady_bg.py IN.mp4 OUT.mp4 [--start S --duration D] [--plate-from FULL.mp4] [--save-assets DIR]

A standard step for every Riverside Today segment: run it on the joined segment, before watching and approving it.
Needs ffmpeg, numpy, scipy and Pillow. It stops, writing nothing, when the anchor mask looks wrong (the anchor not found
under the centre of the frame, or a mask covering most of it): check the shot, or air the joined file as it is.
Real time: the per-frame work is one blend (mask * frame + (1 - mask) * plate); the timing is printed at the end."""
import argparse
import json
import subprocess
import time

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def probe(path):
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate",
                                   "-of", "json", path], capture_output=True, text=True, check=True).stdout)["streams"][0]
    return s["width"], s["height"], s["r_frame_rate"]


def frames(path, w, h, vf=None, fmt="rgb24", extra=()):
    ch = 3 if fmt == "rgb24" else 1
    cmd = ["ffmpeg", "-v", "error", *extra, "-i", path] + (["-vf", vf] if vf else []) + ["-f", "rawvideo", "-pix_fmt", fmt, "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * ch
    while True:
        raw = p.stdout.read(size)
        if len(raw) < size:
            break
        yield np.frombuffer(raw, np.uint8).reshape(h, w, ch)


def build_assets(path, w, h):
    sample = np.stack([f for f in frames(path, w, h, vf="fps=1")]).astype(np.float32)  # [n, h, w, 3]
    plate = np.median(sample, 0)
    gray = sample.mean(3)
    dev = np.percentile(np.abs(gray - np.median(gray, 0)), 98, axis=0)
    smooth = ndi.uniform_filter(dev, 9)
    lab, _ = ndi.label(smooth > 15)
    core = lab == lab[int(h * 0.62), w // 2]  # the anchor sits centre-low in frame
    core = ndi.binary_fill_holes(ndi.binary_closing(core, iterations=6))
    grown = ndi.binary_dilation(core, iterations=max(6, w // 80))
    mask = np.clip(ndi.gaussian_filter(grown.astype(np.float32), max(2, w // 200)) * 1.15, 0, 1)
    cover = float((mask > 0.5).mean())
    if not lab[int(h * 0.62), w // 2] or not 0.05 <= cover <= 0.6:
        raise SystemExit(f"steady_bg: the anchor mask looks wrong (covers {cover:.0%} of the frame; about 25% is usual). Nothing written.")
    return plate, mask, len(sample)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--duration", type=float)
    ap.add_argument("--plate-from", help="build the plate and mask from this video (default: src)")
    ap.add_argument("--save-assets", help="write plate.png and mask.png here")
    a = ap.parse_args()
    w, h, rate = probe(a.src)
    t0 = time.time()
    plate, mask, n_sample = build_assets(a.plate_from or a.src, w, h)
    t_assets = time.time() - t0
    if a.save_assets:
        Image.fromarray(plate.astype(np.uint8)).save(f"{a.save_assets}/plate.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(f"{a.save_assets}/mask.png")
    m3 = mask[..., None]
    bg = mask < 0.02
    step = 4
    bgs = bg[::step, ::step]
    plate_mean = plate[::step, ::step][bgs].mean(0)
    cut = (["-ss", str(a.start)] if a.start else []) + (["-t", str(a.duration)] if a.duration else [])
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", rate, "-i", "-",
                            *cut, "-i", a.src, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                            "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", "-shortest", a.dst], stdin=subprocess.PIPE)
    offset, n, t_blend = None, 0, 0.0
    for f in frames(a.src, w, h, extra=cut):
        tb = time.perf_counter()
        frame = f.astype(np.float32)
        off = frame[::step, ::step][bgs].mean(0) - plate_mean
        offset = off if offset is None else 0.98 * offset + 0.02 * off  # ~2 s at 24 fps: drift yes, flicker no
        out = m3 * frame + (1 - m3) * (plate + offset)
        out = np.clip(out, 0, 255).astype(np.uint8)
        t_blend += time.perf_counter() - tb
        enc.stdin.write(out.tobytes())
        n += 1
    enc.stdin.close()
    enc.wait()
    print(f"{n} frames {w}x{h}; plate+mask from {n_sample} samples in {t_assets:.1f}s; "
          f"blend {1000 * t_blend / max(n, 1):.2f} ms/frame on CPU ({n / max(t_blend, 1e-9):.0f} fps) -> {a.dst}")


if __name__ == "__main__":
    main()
