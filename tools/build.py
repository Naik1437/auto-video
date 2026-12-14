"""Turn projects/<name>/scenes.json into a finished YouTube video.

Steps: Hindi voice per scene (edge-tts) -> one AI picture per scene (SD-Turbo on the GitHub computer, free;
Pollinations instead if a POLLINATIONS_TOKEN secret is set)
-> slow-zoom clip per scene timed to its voice -> join -> soft music -> captions,
thumbnail and YouTube text.

Usage: python tools/build.py projects/safed-sagar [--offline]
--offline makes placeholder voice and pictures, to test the editing on a computer
with no internet.
"""
import asyncio
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.parse

FPS = 24
W, H = 1920, 1080
ZOOM = 0.10  # how far each picture zooms (10%)


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        check=True, capture_output=True, text=True).stdout
    return float(out.strip())


# ---------- voice ----------
async def _tts(text, voice, rate, out):
    import edge_tts
    await edge_tts.Communicate(text, voice, rate=rate).save(str(out))


def make_voice(text, voice, rate, out, offline):
    if out.exists() and out.stat().st_size > 1000:
        return
    if offline:
        secs = max(1.2, len(text.split()) * 0.42)
        run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=f=220:d={secs}",
             "-af", "volume=0.2", "-ar", "48000", "-ac", "2", str(out)])
        return
    for attempt in range(5):
        try:
            asyncio.run(_tts(text, voice, rate, out))
            if out.exists() and out.stat().st_size > 1000:
                return
        except Exception as e:  # network hiccup: wait and retry
            print(f"  voice retry {attempt + 1}: {e}", flush=True)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Voice failed for: {text}")


# ---------- pictures ----------
def fit_picture(src, dst):
    from PIL import Image
    im = Image.open(src).convert("RGB")
    scale = max(W / im.width, H / im.height)
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    left, top = (im.width - W) // 2, (im.height - H) // 2
    im.crop((left, top, left + W, top + H)).save(dst, quality=93)


_PIPE = None
_CLIP = None


def clip_score(images, text):
    """How well each picture matches the line (CLIP, higher = better)."""
    global _CLIP
    import torch
    from transformers import CLIPModel, CLIPProcessor
    if _CLIP is None:
        name = "openai/clip-vit-base-patch32"
        _CLIP = (CLIPModel.from_pretrained(name).eval(), CLIPProcessor.from_pretrained(name))
    model, proc = _CLIP
    with torch.no_grad():
        x = proc(text=[text], images=images, return_tensors="pt", padding=True, truncation=True)
        return model(**x).logits_per_image[:, 0].tolist()


def local_picture(prompt, seed, out, subject="", candidates=3):
    """Free picture made on the GitHub computer (SD-Turbo). Makes several and keeps
    the one an AI checker (CLIP) says matches the line best."""
    global _PIPE
    import torch
    from diffusers import AutoPipelineForText2Image
    if _PIPE is None:
        torch.set_num_threads(os.cpu_count())
        _PIPE = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float32)
        _PIPE.enable_attention_slicing()
        _PIPE.set_progress_bar_config(disable=True)
    ims = [_PIPE(prompt, num_inference_steps=1, guidance_scale=0.0, width=768, height=432,
                 generator=torch.manual_seed(seed * 10 + k)).images[0] for k in range(candidates)]
    best = 0
    if candidates > 1:
        scores = clip_score(ims, subject or prompt)
        best = max(range(len(ims)), key=lambda k: scores[k])
        print(f"  match scores {[round(x, 1) for x in scores]} -> kept #{best + 1}", flush=True)
    tmp = out.with_suffix(".png")
    ims[best].save(tmp)
    fit_picture(tmp, out)
    tmp.unlink()
    return True


def make_picture(prompt, seed, out, offline, token, subject="", candidates=3):
    if out.exists() and out.stat().st_size > 5000:
        return True
    if not offline and not token:
        return local_picture(prompt, seed, out, subject, candidates)
    if offline:
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (W, H), (200 + seed % 40, 180, 140))
        d = ImageDraw.Draw(im)
        for i in range(0, W, 120):
            d.line([(i, 0), (i + 400, H)], fill=(120, 90, 60), width=6)
        im.save(out, quality=90)
        return True
    import requests
    url = ("https://gen.pollinations.ai/image/" + urllib.parse.quote(prompt) +
           f"?width={W}&height={H}&seed={seed}&model=flux&nologo=true")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for attempt in range(6):
        try:
            r = requests.get(url, headers=headers, timeout=240)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                tmp = out.with_suffix(".raw")
                tmp.write_bytes(r.content)
                fit_picture(tmp, out)
                tmp.unlink()
                return True
            print(f"  picture HTTP {r.status_code}, retry {attempt + 1}", flush=True)
        except Exception as e:
            print(f"  picture retry {attempt + 1}: {e}", flush=True)
        time.sleep(20 * (attempt + 1))
    return False


# ---------- editing ----------
def make_clip(img, audio, secs, zoom_in, out):
    frames = max(1, round(secs * FPS))
    z = (f"1+{ZOOM}*on/{frames}") if zoom_in else (f"{1 + ZOOM}-{ZOOM}*on/{frames}")
    vf = (f"scale={W * 3 // 2}:{H * 3 // 2},"
          f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
          f":d={frames}:s={W}x{H}:fps={FPS},format=yuv420p")
    run(["ffmpeg", "-y", "-i", str(img), "-i", str(audio),
         "-vf", vf, "-af", "apad", "-t", f"{frames / FPS:.3f}",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
         "-video_track_timescale", "24000", str(out)])


def srt_time(t):
    ms = round(t * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def make_thumbnail(img, text, fallback, out):
    from PIL import Image, ImageDraw, ImageFont, features
    from PIL import ImageEnhance
    im = Image.open(img).convert("RGB").resize((1280, 720))
    im = ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(0.72)).enhance(1.35)
    im = ImageEnhance.Color(im).enhance(0.8)
    glow = Image.new("RGB", im.size, (200, 40, 0))       # red danger glow from the bottom
    mask = Image.linear_gradient("L").resize(im.size)
    im = Image.composite(glow, im, mask.point(lambda v: int(v * 0.45)))
    d = ImageDraw.Draw(im)
    hindi_font = "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf"
    if features.check("raqm") and os.path.exists(hindi_font):
        font = ImageFont.truetype(hindi_font, 120, layout_engine=ImageFont.Layout.RAQM)
    else:  # no Hindi text shaping available: use the English line
        text = fallback
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 120)
    box = d.textbbox((0, 0), text, font=font, stroke_width=10)
    x = (1280 - (box[2] - box[0])) // 2
    d.rectangle([0, 520, 1280, 720], fill=(0, 0, 0))
    d.text((x, 540), text, font=font, fill=(255, 214, 0), stroke_width=10, stroke_fill=(0, 0, 0))
    im.save(out, quality=92)


def main():
    project = pathlib.Path(sys.argv[1])
    offline = "--offline" in sys.argv
    token = os.environ.get("POLLINATIONS_TOKEN", "").strip()
    cfg = json.loads((project / "scenes.json").read_text(encoding="utf-8"))
    scenes = cfg["scenes"]
    limit = int(os.environ.get("PREVIEW_SCENES", "0") or 0)
    if limit:
        scenes = scenes[:limit]
        cfg["thumbnail_scene"] = 1
    if cfg.get("voice_engine") == "gemini" and not offline and not os.environ.get("GEMINI_API_KEY"):
        print("WARNING: GEMINI_API_KEY secret is missing, using the basic voice for now.", flush=True)
    work = project / "work"
    out_dir = project / "output"
    for p in (work / "voice", work / "pics", work / "clips", out_dir):
        p.mkdir(parents=True, exist_ok=True)

    print(f"{len(scenes)} scenes", flush=True)

    lengths = []
    if not os.environ.get("SHARD"):  # picture-only jobs skip the voice
        # 1. voices -> exact length of every scene
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        ext = "wav" if gemini_key and not offline else "mp3"
        if ext == "wav":
            sys.path.insert(0, str(pathlib.Path(__file__).parent))
            import gemini_voice
            gemini_voice.narrate(gemini_key, scenes, cfg.get("gemini_voice", "Charon"),
                                 cfg.get("narration_style", "Read in Hindi like a documentary narrator."), work)
        for i, s in enumerate(scenes):
            a = work / "voice" / f"{i:03}.{ext}"
            if ext == "mp3":
                make_voice(s["text"], cfg["voice"], cfg.get("rate", "+0%"), a, offline)
            lengths.append(duration(a) + (0.0 if ext == "wav" else cfg.get("pause_sec", 0.35)))
            print(f"voice {i + 1}/{len(scenes)}  {lengths[-1]:.1f}s", flush=True)
        print(f"Total length: {sum(lengths) / 60:.1f} min", flush=True)

    # 2. pictures (~25 s each on GitHub's free computer)
    last_good = None
    shard = os.environ.get("SHARD", "")  # "k/n": this job makes only every n-th picture
    k_n = tuple(int(x) for x in shard.split("/")) if shard else None
    for i, s in enumerate(scenes):
        if k_n and i % k_n[1] != k_n[0]:
            continue
        img = work / "pics" / f"{i:03}.jpg"
        prompt = f"{s['prompt']}, {cfg['style']}"
        t0 = time.time()
        import hashlib
        cache = work / "piccache" / (hashlib.sha1(f"{prompt}|{cfg.get('seed', 42) + i}".encode()).hexdigest()[:16] + ".jpg")
        cache.parent.mkdir(exist_ok=True)
        if cache.exists() and not img.exists():
            img.write_bytes(cache.read_bytes())
        if make_picture(prompt, cfg.get("seed", 42) + i, img, offline, token,
                        s["prompt"], cfg.get("candidates", 3)):
            last_good = img
            if not cache.exists():
                cache.write_bytes(img.read_bytes())
        elif last_good:  # keep the video going with the previous picture
            img.write_bytes(last_good.read_bytes())
            print(f"  picture {i + 1} failed, reusing previous", flush=True)
        else:
            raise RuntimeError("First picture failed; Pollinations may be down.")
        print(f"picture {i + 1}/{len(scenes)}", flush=True)
        if token and not offline:  # Pollinations: be gentle
            time.sleep(max(0, 3 - (time.time() - t0)))

    if k_n:
        print(f"Pictures for shard {shard} done.", flush=True)
        return

    global _PIPE, _CLIP
    _PIPE = _CLIP = None  # free the memory before editing
    import gc
    gc.collect()

    # 3. one clip per scene, timed to its voice, with a 3D camera move
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    use_3d = not offline or os.environ.get("TEST_3D")
    if use_3d:
        import depth_camera
        import motion
    # How many frames of each AI clip stay clean (checker scores from Kaggle, every 8th frame).
    KEEP_SIM, MIN_CLEAN = 0.98, 36
    anim_clean = {}
    alog = work / "anim" / "log.json"
    if alog.exists():
        for x in json.loads(alog.read_text()).get("clips", []):
            sims = x.get("similarity") or []
            if not sims:
                continue
            k = next((j for j, v in enumerate(sims) if v < KEEP_SIM), None)
            anim_clean[x["name"]] = 73 if k is None else max(0, (k - 1) * 8 + 4)
        print(f"AI clips clean enough: {sum(v >= MIN_CLEAN for v in anim_clean.values())}/{len(anim_clean)}",
              flush=True)
    prev = None
    for i in range(len(scenes)):
        c = work / "clips" / f"{i:03}.mp4"
        pic, aud = work / "pics" / f"{i:03}.jpg", work / "voice" / f"{i:03}.{ext}"
        try:
            anim = work / "anim" / "clips" / f"{i:03}.mp4"
            clean = anim_clean.get(f"{i:03}")
            if anim.exists() and use_3d and (clean is None or clean >= MIN_CLEAN):
                motion.render_ai_clip(anim, aud, lengths[i], scenes[i]["prompt"], c, FPS, clean_frames=clean)
                prev = None
                print(f"clip {i + 1}/{len(scenes)}", flush=True)
                continue
            if anim.exists():
                print(f"  AI clip for scene {i + 1} morphs too early; using calm 3D camera instead", flush=True)
                calm = True
                sharp = work / "pics" / f"{i:03}_sharp.jpg"  # the AI clip's sharp first frame
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(anim), "-frames:v", "1",
                                "-vf", f"scale={W}:{H}", "-q:v", "2", str(sharp)], check=True)
                pic = sharp
            else:
                calm = False
            if not use_3d:
                raise RuntimeError("offline")
            d = depth_camera.depth_map(pic, W, H) if not os.environ.get("TEST_3D") else None
            if d is None:  # offline test: fake depth (bottom of picture = near)
                import numpy as np
                d = np.tile(np.linspace(0, 1, H, dtype=np.float32)[:, None], (1, W))
            prev = motion.render(pic, d, aud, lengths[i], i, scenes[i]["prompt"], c, prev, FPS,
                                 allow_cutout=not calm)
            if lengths[i] > 4.5:  # long still shot -> cut to a closer framing halfway
                motion.punch_cut(c)
                prev = None
        except Exception as e:
            if use_3d:
                print(f"  motion failed on scene {i + 1} ({e}); using zoom", flush=True)
            make_clip(pic, aud, lengths[i], i % 2 == 0, c)
            prev = None
        print(f"clip {i + 1}/{len(scenes)}", flush=True)

    # 4. join clips
    lst = work / "clips.txt"
    lst.write_text("".join(f"file 'clips/{i:03}.mp4'\n" for i in range(len(scenes))))
    body = work / "body.mp4"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(body)])
    total = duration(body)

    # 5. soft background music under the voice
    music_file = next((p for p in [project / "music.mp3", pathlib.Path("assets/music.mp3")]
                       if p.exists()), None)
    final = out_dir / "video.mp4"
    if cfg.get("director", True) and not offline and not music_file:
        music_in = ["-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={total + 1}"]  # director adds the score
        mvol = 0.0
    elif music_file:
        music_in = ["-stream_loop", "-1", "-i", str(music_file)]
        mvol = 0.10
    else:  # gentle synth pad, made on the spot (no copyright)
        pad = ("0.30*sin(2*PI*110*t)+0.22*sin(2*PI*164.81*t)+0.18*sin(2*PI*220*t)"
               "+0.10*sin(2*PI*329.63*t)")
        music_in = ["-f", "lavfi", "-i",
                    f"aevalsrc='({pad})*(0.75+0.25*sin(2*PI*0.07*t))':s=48000:c=stereo:d={total + 1}"]
        mvol = 0.05
    run(["ffmpeg", "-y", "-i", str(body), *music_in, "-filter_complex",
         f"[1:a]lowpass=f=1200,volume={mvol},afade=t=in:d=3,"
         f"afade=t=out:st={max(0, total - 4):.2f}:d=4[m];"
         f"[0:a][m]amix=inputs=2:duration=first:normalize=0[a]",
         "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-movflags", "+faststart", str(final)])

    # 6. captions file (upload to YouTube as subtitles)
    t, lines = 0.0, []
    for i, (s, L) in enumerate(zip(scenes, lengths)):
        lines.append(f"{i + 1}\n{srt_time(t)} --> {srt_time(t + L - 0.1)}\n{s['text']}\n")
        t += L
    (out_dir / "captions.srt").write_text("\n".join(lines), encoding="utf-8")

    # 7. thumbnail + YouTube text
    n = min(max(cfg.get("thumbnail_scene", 1), 1), len(scenes)) - 1
    make_thumbnail(work / "pics" / f"{n:03}.jpg", cfg.get("thumbnail_text", ""),
                   cfg.get("thumbnail_text_fallback", cfg.get("thumbnail_text", "")),
                   out_dir / "thumbnail.jpg")
    (out_dir / "youtube.txt").write_text(
        f"TITLE:\n{cfg['title']}\n\nDESCRIPTION:\n{cfg.get('description', '')}\n\n"
        f"TAGS:\n{', '.join(cfg.get('tags', []))}\n", encoding="utf-8")

    if cfg.get("director", True) and not offline:
        subprocess.run([sys.executable, str(pathlib.Path(__file__).parent / "director.py"), str(project)],
                       check=True)
        plain = out_dir / "video_plain.mp4"
        final.replace(plain)
        (out_dir / "video_cinematic.mp4").replace(final)
        credits = project / "work" / "director" / "music_credits.txt"
        if credits.exists():
            yt = out_dir / "youtube.txt"
            yt.write_text(yt.read_text(encoding="utf-8").replace(
                "\n\nTAGS:", "\n\n" + credits.read_text(encoding="utf-8") + "\n\nTAGS:"), encoding="utf-8")
        print("director pass done (plain version kept as video_plain.mp4)", flush=True)

    print(f"DONE: {final}  ({total / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
