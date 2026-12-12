"""3D camera move on a still picture (2.5D parallax).

An AI depth model (Depth Anything V2 Small) estimates how near each pixel is.
Near things then move and grow more than far things as the camera glides,
which reads as a real 3D shot.
"""
import subprocess

import cv2
import numpy as np

_DEPTH = None
_GRID = {}


def depth_map(img_path, w, h):
    global _DEPTH
    from PIL import Image
    if _DEPTH is None:
        from transformers import pipeline
        _DEPTH = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf",
                          device="cpu")
    d = np.array(_DEPTH(Image.open(img_path).convert("RGB"))["depth"], dtype=np.float32)
    d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    d = (d - d.min()) / max(1e-6, d.max() - d.min())  # 1 = nearest
    d = cv2.GaussianBlur(d, (0, 0), sigmaX=w / 160)   # soft edges, no tearing
    return d


def free():
    global _DEPTH
    _DEPTH = None


MOVES = [(1, 0), (-1, 0), (0.6, -0.6), (-0.6, 0.6), (0, 1), (0.8, 0.4)]


def render(img_path, depth, audio, secs, move_no, out, fps=30):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    if (w, h) not in _GRID:
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        _GRID[(w, h)] = (X - w / 2, Y - h / 2)
    Xc, Yc = _GRID[(w, h)]
    n = max(2, round(secs * fps))
    dx, dy = MOVES[move_no % len(MOVES)]
    zoom_in = move_no % 2 == 0
    shift = w * 0.022          # how far near objects slide
    push = 0.07                # how much near objects grow (dolly)

    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
         "-i", "-", "-i", str(audio), "-af", "apad", "-t", f"{n / fps:.3f}",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
         "-video_track_timescale", "30000", str(out)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for i in range(n):
        t = i / (n - 1)
        t = t * t * (3 - 2 * t)                      # smooth start and stop
        p = t if zoom_in else 1 - t
        scale = 1.07 + 0.05 * p + push * depth * p   # bigger = closer
        ox = depth * (shift * dx * (t - 0.5) * 2)
        oy = depth * (shift * dy * (t - 0.5) * 2)
        mx = (Xc / scale + w / 2 - ox).astype(np.float32)
        my = (Yc / scale + h / 2 - oy).astype(np.float32)
        frame = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"encode failed for {out}")
