"""Director pass: turns a finished narrated video into a tense, cinematic one.

Per scene (from the emotion written for its line):
  tense   -> dark, desaturated, cold shadows, heartbeat, camera jolt on shocks, red alarm pulse
  sad     -> cold, washed-out blue
  triumph -> warm golden
  calm    -> gentle cinematic grade
Everywhere: cinematic black bars, vignette, film grain, a dark score that follows the mood,
and big title cards with a bass hit at key moments.

Usage: python tools/director.py projects/<name>   (reads output/video.mp4 + captions.srt)
"""
import json
import math
import pathlib
import re
import subprocess
import sys

import numpy as np

SR = 48000
TENSE = ("tense", "alarm", "urgent", "ominous", "suspense", "shocked", "dramatic", "grave",
         "concerned", "heavy", "breathless", "mysterious", "whisper", "low voice", "building")
SAD = ("sad", "solemn")
TRIUMPH = ("triumphant", "proud", "energetic", "excited", "awe", "grand", "epic", "inspiring",
           "hopeful", "admiring", "revealing")
SHOCK = ("alarm", "urgent", "shocked", "dramatic and fast")
FONTS = ["/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
         "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"]


def mood(emotion):
    e = (emotion or "").lower()
    if any(w in e for w in SAD):
        return "sad"
    if any(w in e for w in TENSE):
        return "tense"
    if any(w in e for w in TRIUMPH):
        return "triumph"
    return "calm"


def read_srt(path):
    spans = []
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        a, b = block.split("\n")[1].split(" --> ")
        f = lambda t: int(t[:2]) * 3600 + int(t[3:5]) * 60 + float(t[6:].replace(",", "."))
        spans.append((f(a), f(b) + 0.1))
    return spans


def union(spans):
    return "+".join(f"between(t,{a:.2f},{b:.2f})" for a, b in spans) or "0"


# ---------------- title cards ----------------
def card_png(text, out):
    from PIL import Image, ImageDraw, ImageFilter, ImageFont, features
    font_path = next(p for p in FONTS if pathlib.Path(p).exists())
    kw = {"layout_engine": ImageFont.Layout.RAQM} if features.check("raqm") else {}
    size = 120 if len(text) < 14 else 92
    font = ImageFont.truetype(font_path, size, **kw)
    im = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    box = d.textbbox((0, 0), text, font=font)
    x, y = (1920 - (box[2] - box[0])) // 2, 760 - (box[3] - box[1]) // 2
    glow = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).text((x, y), text, font=font, fill=(0, 0, 0, 230))
    im = Image.alpha_composite(im, glow.filter(ImageFilter.GaussianBlur(14)))
    ImageDraw.Draw(im).text((x, y), text, font=font, fill=(255, 236, 200, 255),
                            stroke_width=3, stroke_fill=(20, 10, 0, 255))
    im.save(out)


# ---------------- score ----------------
def score(spans, moods, hits, total, out):
    n = int(total * SR) + SR
    t = np.arange(n, dtype=np.float32) / SR
    rng = np.random.default_rng(7)

    def smooth(x, k):
        k = int(k)
        c = np.cumsum(np.concatenate([[0], x]))
        y = (c[k:] - c[:-k]) / k
        return np.concatenate([y, np.full(len(x) - len(y), y[-1])])

    weights = {m: np.zeros(n, np.float32) for m in ("tense", "sad", "triumph", "calm")}
    for (a, b), m in zip(spans, moods):
        weights[m][int(a * SR):int(b * SR)] = 1
    for m in weights:  # 0.8 s crossfades between moods
        weights[m] = smooth(weights[m][::120], int(0.8 * SR / 120)).repeat(120)[:n]

    def chord(freqs, amp, trem):
        s = sum(np.sin(2 * np.pi * f * t + i) for i, f in enumerate(freqs)) / len(freqs)
        return (amp * s * (0.8 + 0.2 * np.sin(2 * np.pi * trem * t))).astype(np.float32)

    rumble = smooth(rng.standard_normal(n).astype(np.float32), 400) * 6
    beat = np.zeros(n, np.float32)  # heartbeat: lub-dub every 0.9 s
    for start in np.arange(0, total, 0.9):
        for off, amp in ((0.0, 1.0), (0.22, 0.7)):
            i = int((start + off) * SR)
            L = int(0.18 * SR)
            if i + L < n:
                tt = np.arange(L) / SR
                beat[i:i + L] += amp * np.sin(2 * np.pi * 52 * tt) * np.exp(-tt * 22)
    mix = (weights["tense"] * (chord([55, 82.4, 110.5], 0.22, 0.12) + rumble * 0.25 + beat * 0.55)
           + weights["sad"] * chord([220, 261.6, 329.6, 440], 0.09, 0.08)
           + weights["triumph"] * chord([110, 138.6, 164.8, 220], 0.12, 0.25)
           + weights["calm"] * chord([110, 164.8], 0.06, 0.1))
    for h in hits:  # bass hit + whoosh into every title card / explosion
        i = int(h * SR)
        L = int(1.6 * SR)
        if i + L < n:
            tt = np.arange(L) / SR
            mix[i:i + L] += (0.9 * np.sin(2 * np.pi * 42 * tt) * np.exp(-tt * 3)
                             + 0.4 * smooth(rng.standard_normal(L).astype(np.float32), 30) * np.exp(-tt * 6))
        j = int((h - 0.5) * SR)
        if j > 0:
            L = int(0.5 * SR)
            ramp = np.linspace(0, 1, L) ** 2
            mix[j:j + L] += 0.35 * smooth(rng.standard_normal(L).astype(np.float32), 8) * ramp
    mix /= max(1e-6, np.abs(mix).max()) / 0.6
    pcm = (np.stack([mix, mix], 1) * 32767).astype(np.int16)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "-",
                    str(out)], input=pcm.tobytes(), check=True)


def main():
    project = pathlib.Path(sys.argv[1])
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else None  # seconds, for a quick preview
    out_dir = project / "output"
    src = out_dir / "video.mp4"
    cfg = json.loads((project / "scenes.json").read_text(encoding="utf-8"))
    scenes = cfg["scenes"]
    spans = read_srt(out_dir / "captions.srt")
    total = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                  "default=nw=1:nk=1", str(src)], capture_output=True, text=True).stdout)
    if limit:
        total = min(total, limit)
        keep = [i for i, (a, _) in enumerate(spans) if a < total]
        spans, scenes = [spans[i] for i in keep], [scenes[i] for i in keep]
    moods = [mood(s.get("emotion")) for s in scenes]
    by = lambda m: [sp for sp, mm in zip(spans, moods) if mm == m]

    shocks = [a for (a, b), s in zip(spans, scenes) if any(w in s.get("emotion", "") for w in SHOCK)]
    alarm = [sp for sp, s in zip(spans, scenes)
             if re.search(r"warning|alarm|missile|explosion", s["prompt"]) and mood(s.get("emotion")) == "tense"]
    flashes = [a + 0.15 for (a, b), s in zip(spans, scenes)
               if re.search(r"explosion|hit by a missile|flash", s["prompt"])]
    cards = [(a + 0.1, s["card"]) for (a, b), s in zip(spans, scenes) if s.get("card")]

    work = project / "work" / "director"
    work.mkdir(parents=True, exist_ok=True)
    inputs, overlays = ["-i", str(src)], []
    for k, (at, text) in enumerate(cards):
        png = work / f"card{k}.png"
        card_png(text, png)
        inputs += ["-itsoffset", f"{at:.2f}", "-loop", "1", "-t", "2.4", "-i", str(png)]
        overlays.append((k + 1, at))
    score(spans, moods, flashes + [a for a, _ in cards], total, work / "score.wav")
    inputs += ["-i", str(work / "score.wav")]
    score_idx = len(overlays) + 1

    shake = "+".join(f"between(t,{a:.2f},{a + 0.9:.2f})*(1-(t-{a:.2f})/0.9)" for a in shocks) or "0"
    flash = "+".join(f"exp(-pow((t-{f:.2f})*6,2))" for f in flashes) or "0"
    v = ("[0:v]"
         f"eq=contrast=1.32:brightness=-0.10:saturation=0.68:gamma=0.85:enable='{union(by('tense'))}',"
         f"colorbalance=rs=-0.10:bs=0.12:rm=-0.04:bm=0.05:rh=0.05:bh=-0.04:enable='{union(by('tense'))}',"
         f"eq=contrast=1.08:brightness=-0.05:saturation=0.45:enable='{union(by('sad'))}',"
         f"colorbalance=rs=-0.05:bs=0.12:bm=0.06:enable='{union(by('sad'))}',"
         f"eq=contrast=1.10:saturation=1.15:enable='{union(by('triumph'))}',"
         f"colorbalance=rh=0.08:gh=0.03:bh=-0.08:rm=0.04:bm=-0.04:enable='{union(by('triumph'))}',"
         f"eq=contrast=1.06:saturation=0.92:enable='{union(by('calm'))}',"
         f"eq=gamma_r='1+0.45*abs(sin(5*t))':gamma_g='1-0.12*abs(sin(5*t))':eval=frame:enable='{union(alarm)}',"
         f"eq=brightness='0.55*({flash})':eval=frame,"
         f"crop=w=iw-56:h=ih-56:x='28+({shake})*18*sin(t*61)':y='28+({shake})*18*cos(t*47)',"
         "scale=1920:1080,vignette=angle=PI/4.2,noise=alls=3:allf=t,"
         "drawbox=x=0:y=0:w=iw:h=118:color=black:t=fill,drawbox=x=0:y=ih-118:w=iw:h=118:color=black:t=fill[v0]")
    chain, last = [v], "v0"
    for k, (idx, at) in enumerate(overlays):
        chain.append(f"[{idx}:v]format=rgba,fade=in:st={at:.2f}:d=0.25:alpha=1,"
                     f"fade=out:st={at + 1.9:.2f}:d=0.5:alpha=1[c{k}]")
        chain.append(f"[{last}][c{k}]overlay=eof_action=pass:enable='between(t,{at:.2f},{at + 2.4:.2f})'[o{k}]")
        last = f"o{k}"
    chain.append(f"[0:a][{score_idx}:a]amix=inputs=2:duration=first:normalize=0:weights='1 0.42'[a]")
    dst = out_dir / ("preview_cinematic.mp4" if limit else "video_cinematic.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(chain),
           "-map", f"[{last}]", "-map", "[a]", "-t", f"{total:.2f}", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "22", "-maxrate", "12M", "-bufsize", "24M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
           str(dst)]
    subprocess.run(cmd, check=True)
    from collections import Counter
    print(f"director: {dict(Counter(moods))}, {len(cards)} title cards, {len(shocks)} jolts, "
          f"{len(alarm)} alarm scenes, {len(flashes)} flashes -> {dst}", flush=True)


if __name__ == "__main__":
    main()
