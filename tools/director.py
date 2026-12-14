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
    mix = weights["tense"] * beat * 0.45   # real music comes from the soundtrack; here only heartbeat + hits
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


# ---------------- real soundtrack (Kevin MacLeod, incompetech.com, CC BY 4.0) ----------------
MUSIC_DIR = "https://incompetech.com/music/royalty-free/mp3-royaltyfree/"
PREFER = {
    "tense": ["Unseen Horrors", "Gathering Darkness", "Long Note Two", "Echoes of Time", "Stay the Course",
              "Symmetry"],
    "sad": ["Night Vigil", "Dark Times", "Sad Trio", "SCP-x6x (Hopes)"],
    "triumph": ["Five Armies", "Heroic Age", "Volatile Reaction", "Magistar", "Crusade - Heavy Industry",
                "Strength of the Titans"],
    "calm": ["Stay the Course", "Night Vigil", "Leaving Home"],
}
FEEL = {"tense": ("Suspenseful", "Dark", "Eerie", "Ominous", "Tense"), "sad": ("Somber", "Sad"),
        "triumph": ("Epic", "Heroic", "Action", "Driving"), "calm": ("Calming", "Mystical")}


def _secs(length):
    parts = [float(x) for x in str(length).split(":")]
    return sum(v * 60 ** i for i, v in enumerate(reversed(parts)))


def pick_tracks(work):
    """One track per mood from the incompetech catalogue (preferred titles first)."""
    import urllib.request
    cat = json.loads(urllib.request.urlopen("https://incompetech.com/music/royalty-free/pieces.json",
                                            timeout=60).read())
    rows = cat if isinstance(cat, list) else cat.get("pieces", list(cat.values()))
    by_title = {str(r.get("title", "")).strip().lower(): r for r in rows if isinstance(r, dict)}
    chosen, used = {}, set()
    for m, titles in PREFER.items():
        r = next((by_title[t.lower()] for t in titles if t.lower() in by_title and t not in used), None)
        if r is None:  # fall back to the longest track with a matching feel
            cands = [x for x in by_title.values() if any(f in str(x.get("feel", "")) for f in FEEL[m])
                     and x.get("title") not in used]
            r = max(cands, key=lambda x: _secs(x.get("length", "0")), default=None)
        if r is None:
            continue
        used.add(r["title"])
        dst = work / f"music_{m}.mp3"
        if not dst.exists():
            urllib.request.urlretrieve(MUSIC_DIR + urllib.request.quote(r["filename"]), dst)
        chosen[m] = (r["title"], dst)
        print(f"  music for {m}: {r['title']}", flush=True)
    return chosen


def soundtrack(spans, moods, total, work, out):
    """Music follows the story in blocks (no choppy switching), with 3 s crossfades."""
    tracks = pick_tracks(work)
    # chunk the story into ~30 s blocks; each block takes the mood that fills most of it
    blocks, cur = [], []
    for (a, b), m in zip(spans, moods):
        cur.append((a, b, m))
        if cur[-1][1] - cur[0][0] >= 30:
            blocks.append(cur)
            cur = []
    if cur:
        if blocks and cur[-1][1] - cur[0][0] < 15:
            blocks[-1] += cur
        else:
            blocks.append(cur)
    rank = {"tense": 3, "triumph": 2, "sad": 1, "calm": 0}
    merged = []
    for blk in blocks:
        dur = {}
        for a, b, m in blk:
            dur[m] = dur.get(m, 0) + (b - a)
        m = max(dur, key=lambda k: (dur[k], rank[k]))
        if merged and merged[-1][2] == m:
            merged[-1] = (merged[-1][0], blk[-1][1], m)
        else:
            merged.append((blk[0][0], blk[-1][1], m))
    for k in range(1, len(merged)):  # no gaps between blocks
        merged[k] = (merged[k - 1][1], merged[k][1], merged[k][2])
    merged[0] = (0.0, merged[0][1], merged[0][2])
    merged[-1] = (merged[-1][0], total, merged[-1][2])
    pieces, offsets = [], {}
    for k, (a, b, m) in enumerate(merged):
        mm = m if m in tracks else next(iter(tracks))
        title, f = tracks[mm]
        dur = b - a + (3 if k < len(merged) - 1 else 0)
        start = offsets.get(mm, 0.0)       # continue a track where it left off
        offsets[mm] = start + dur
        seg = work / f"seg{k}.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-stream_loop", "-1", "-ss", f"{start:.2f}", "-i", str(f),
                        "-t", f"{dur:.2f}", "-ar", str(SR), "-ac", "2", str(seg)], check=True)
        pieces.append(seg)
    if len(pieces) == 1:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(pieces[0]), str(out)], check=True)
    else:
        ins, graph, last = [], [], "0:a"
        for p in pieces:
            ins += ["-i", str(p)]
        for k in range(1, len(pieces)):
            graph.append(f"[{last}][{k}:a]acrossfade=d=3:c1=tri:c2=tri[x{k}]")
            last = f"x{k}"
        subprocess.run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", ";".join(graph),
                        "-map", f"[{last}]", str(out)], check=True)
    credits = [tracks[m if m in tracks else next(iter(tracks))][0] for _, _, m in merged]
    (work / "music_credits.txt").write_text("\n".join(
        f'Music: "{t}" Kevin MacLeod (incompetech.com)\nLicensed under Creative Commons: By Attribution 4.0 '
        f'License http://creativecommons.org/licenses/by/4.0/' for t in dict.fromkeys(credits)), encoding="utf-8")
    print("  soundtrack blocks:", [(round(a), round(b), m) for a, b, m in merged], flush=True)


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
    music_idx = None
    try:
        soundtrack(spans, moods, total, work, work / "music.wav")
        inputs += ["-i", str(work / "music.wav")]
        music_idx = score_idx + 1
    except Exception as e:
        print(f"  soundtrack unavailable ({e}); using sound effects only", flush=True)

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
    if music_idx:
        # music sits under the voice and swells in the pauses (side-chain ducking)
        chain.append("[0:a]asplit=2[voice][key]")
        chain.append(f"[{music_idx}:a]volume=0.55[mus]")
        chain.append("[mus][key]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[duck]")
        chain.append(f"[voice][duck][{score_idx}:a]amix=inputs=3:duration=first:normalize=0:weights='1 1 0.45',"
                     "loudnorm=I=-14:TP=-1.5:LRA=11[a]")
    else:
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
