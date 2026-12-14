"""Professional motion graphics for one scene (CPU only, free).

- 3D camera move from a depth map (near things move more than far things)
- the main object is cut out and moves on its own (jet flies, parachute drifts, people breathe)
- weather and effects: snow, drifting haze, embers, explosion flash + camera shake
- a soft cross-dissolve from the previous scene
- matching sound effects (jet pass, boom, whoosh, wind), mixed under the voice
"""
import re
import subprocess

import cv2
import numpy as np

_REMBG = None
_GRID = {}


# ---------------- what should move in this scene ----------------
def plan(prompt):
    p = prompt.lower()
    has = lambda *w: any(re.search(rf"\b{x}", p) for x in w)
    motion, overlay, sfx = "none", [], []
    if has("parachute"):
        motion = "drift_down"
    elif has("fighter jet", "jets", "helicopter", "delta-wing"):
        if has("diving", "dropping", "firing"):
            motion = "fly_down"
        elif has("taking off", "rising"):
            motion = "fly_up"
        elif has("landing"):
            motion = "fly_land"
        elif has("flying", "circling", "turning", "formation", "shining"):
            motion = "fly"
        else:
            motion = "breathe"
        if motion.startswith("fly"):
            sfx.append("jet")
    elif has("missile with", "missile flying", "bomb flying", "guided bomb flying"):
        motion = "fly_up" if "rising" in p else "fly_down"
        sfx.append("whoosh")
    elif has("man", "men", "soldier", "pilot", "officer", "crowd", "engineer", "crew", "shepherd",
             "instructor", "teacher", "technician", "porters", "people", "hand"):
        motion = "breathe"
    if has("explosion", "explosions", "hit by a missile", "firing rockets") or re.search(r"\bflash\b", p):
        overlay.append("flash")
        sfx.append("boom")
    if has("eject"):
        sfx.append("whoosh")
    if has("snow", "blizzard", "winter"):
        overlay.append("snow")
        if "jet" not in sfx:
            sfx.append("wind")
    if has("fire", "candle", "fireworks", "smoke"):
        overlay.append("embers")
    if has("cloud", "mountain", "peak", "valley", "sky"):
        overlay.append("haze")
    return motion, overlay, sfx


# ---------------- cut-out ----------------
def cutout(img_bgr):
    """Returns (mask 0..1 float32, background with the object removed) or (None, img)."""
    global _REMBG
    try:
        from rembg import new_session, remove
        if _REMBG is None:
            _REMBG = new_session("u2net")
        rgba = remove(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), session=_REMBG)
        a = np.asarray(rgba)[:, :, 3].astype(np.float32) / 255.0
    except Exception as e:
        print(f"  cut-out unavailable ({e})", flush=True)
        return None, img_bgr
    cover = a.mean()
    if cover < 0.01 or cover > 0.45:   # nothing found, or the "object" is the whole picture
        return None, img_bgr
    h, w = a.shape
    hole = (cv2.dilate((a > 0.2).astype(np.uint8), np.ones((25, 25), np.uint8)) * 255)
    small = cv2.resize(img_bgr, (w // 3, h // 3))
    bg = cv2.inpaint(small, cv2.resize(hole, (w // 3, h // 3)), 7, cv2.INPAINT_TELEA)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)
    m = cv2.GaussianBlur(a, (0, 0), 1.5)[:, :, None]
    bg = (bg * (hole[:, :, None] / 255.0) + img_bgr * (1 - hole[:, :, None] / 255.0)).astype(np.uint8)
    return m, bg


# ---------------- effects ----------------
class Snow:
    def __init__(self, w, h, n=420, seed=0):
        r = np.random.default_rng(seed)
        self.p = np.c_[r.uniform(0, w, n), r.uniform(0, h, n)]
        self.v = np.c_[r.uniform(-0.6, 0.6, n), r.uniform(1.2, 3.4, n)]
        self.s = r.choice([1, 2, 2, 3], n)
        self.w, self.h = w, h

    def draw(self, f):
        self.p += self.v
        self.p[:, 0] %= self.w
        self.p[:, 1] %= self.h
        layer = np.zeros(f.shape[:2], np.uint8)
        for (x, y), s in zip(self.p.astype(int), self.s):
            cv2.circle(layer, (x, y), int(s), 255, -1, cv2.LINE_AA)
        a = cv2.GaussianBlur(layer, (0, 0), 0.8)[:, :, None].astype(np.float32) / 255 * 0.85
        return (f * (1 - a) + 255 * a).astype(np.uint8)


class Embers:
    def __init__(self, w, h, n=90, seed=1):
        r = np.random.default_rng(seed)
        self.p = np.c_[r.uniform(0, w, n), r.uniform(h * 0.4, h, n)]
        self.v = np.c_[r.uniform(-0.5, 0.5, n), r.uniform(-2.2, -0.8, n)]
        self.w, self.h = w, h

    def draw(self, f):
        self.p += self.v
        self.p[self.p[:, 1] < 0, 1] = self.h
        layer = np.zeros_like(f)
        for x, y in self.p.astype(int):
            cv2.circle(layer, (x, y), 2, (60, 170, 255), -1, cv2.LINE_AA)
        return cv2.add(f, cv2.GaussianBlur(layer, (0, 0), 2))


class Haze:
    def __init__(self, w, h, seed=2):
        r = np.random.default_rng(seed)
        n = r.random((h // 24 + 2, w // 24 + 2)).astype(np.float32)
        n = cv2.resize(n, (w * 2, h), interpolation=cv2.INTER_CUBIC)
        self.tex = cv2.GaussianBlur(n, (0, 0), 40)
        self.tex = (self.tex - self.tex.min()) / (self.tex.max() - self.tex.min() + 1e-6)
        self.w, self.x = w, 0.0

    def draw(self, f):
        self.x = (self.x + 1.3) % self.w
        a = self.tex[:, int(self.x):int(self.x) + self.w][:, :, None] * 0.16
        return (f * (1 - a) + 235 * a).astype(np.uint8)


# ---------------- sound effects ----------------
def make_sfx(kinds, secs, out, sr=48000):
    n = int(secs * sr)
    t = np.arange(n) / sr
    mix = np.zeros(n, np.float32)
    rng = np.random.default_rng(len(kinds) + n)

    def lowpass(x, k):
        return np.convolve(x, np.ones(k) / k, mode="same")

    if "jet" in kinds:  # rumble that swells and fades like a pass-by
        env = np.exp(-((t - secs * 0.45) / (secs * 0.35)) ** 2)
        mix += lowpass(lowpass(rng.standard_normal(n), 300), 300) * 12 * env * 0.5  # deep rumble, no hiss
    if "wind" in kinds:
        pass  # wind hiss removed: the music carries the cold mood now
    if "whoosh" in kinds:
        d = min(1.2, secs)
        m = t < d
        env = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 2
        mix += np.where(m, lowpass(rng.standard_normal(n), 40) * env, 0) * 0.6
    if "boom" in kinds:
        st = min(0.6, secs * 0.3)
        tt = np.clip(t - st, 0, None)
        env = np.where(t >= st, np.exp(-tt * 3.5), 0)
        mix += (lowpass(rng.standard_normal(n), 90) * 1.6 + np.sin(2 * np.pi * 45 * tt) * 0.8) * env
    peak = np.abs(mix).max()
    if peak > 0:
        mix = mix / peak * 0.5
    pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    subprocess.run(["ffmpeg", "-y", "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "-",
                    "-ac", "2", str(out)], input=pcm.tobytes(), check=True, capture_output=True)


# ---------------- render one scene ----------------
def render(img_path, depth, audio, secs, scene_no, prompt, out, prev_frame=None, fps=24, allow_cutout=True):
    """Writes the clip and returns its last frame (for the next scene's dissolve)."""
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    motion, overlay, sfx = plan(prompt)
    mask, bg = cutout(img) if (motion != "none" and allow_cutout) else (None, img)
    if mask is None:
        motion_obj = "none"
    else:
        motion_obj = motion
    if (w, h) not in _GRID:
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        _GRID[(w, h)] = (X - w / 2, Y - h / 2)
    Xc, Yc = _GRID[(w, h)]
    n = max(2, round(secs * fps))
    moves = [(1, 0), (-1, 0), (0.6, -0.6), (-0.6, 0.6), (0, 1), (0.8, 0.4)]
    dx, dy = moves[scene_no % len(moves)]
    zoom_in = scene_no % 2 == 0
    fx = {"snow": Snow(w, h, seed=scene_no), "embers": Embers(w, h, seed=scene_no),
          "haze": Haze(w, h, seed=scene_no)}

    sfx_file = None
    if sfx:
        sfx_file = out.with_suffix(".sfx.wav")
        make_sfx(sfx, n / fps, sfx_file)
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-i", str(audio)]
    if sfx_file:
        cmd += ["-i", str(sfx_file), "-filter_complex",
                "[1:a]apad[v];[2:a]volume=0.30[s];[v][s]amix=inputs=2:duration=first:normalize=0[a]",
                "-map", "0:v", "-map", "[a]"]
    else:
        cmd += ["-af", "apad"]
    cmd += ["-t", f"{n / fps:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-video_track_timescale", "24000", str(out)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def cam(src, t, p):
        scale = 1.07 + 0.05 * p + 0.07 * depth * p
        ox = depth * (w * 0.022 * dx * (t - 0.5) * 2)
        oy = depth * (w * 0.022 * dy * (t - 0.5) * 2)
        return cv2.remap(src, (Xc / scale + w / 2 - ox).astype(np.float32),
                         (Yc / scale + h / 2 - oy).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    last = None
    for i in range(n):
        t = i / (n - 1)
        te = t * t * (3 - 2 * t)
        p = te if zoom_in else 1 - te
        frame = cam(bg, te, p)
        if motion_obj != "none":
            # object layer: its own movement on top of the camera move
            ox, oy, s = 0.0, 0.0, 1.0
            if motion_obj == "fly":
                ox = w * 0.12 * (t - 0.5) * 2 * (1 if scene_no % 2 == 0 else -1)
                oy = h * 0.015 * np.sin(t * np.pi * 2)
            elif motion_obj == "fly_down":
                ox, oy = w * 0.08 * (t - 0.5) * 2, h * 0.10 * (t - 0.5) * 2
            elif motion_obj == "fly_up":
                ox, oy = w * 0.08 * (t - 0.5) * 2, -h * 0.10 * (t - 0.5) * 2
            elif motion_obj == "fly_land":
                ox, oy = -w * 0.08 * (t - 0.5) * 2, h * 0.06 * (t - 0.5) * 2
            elif motion_obj == "drift_down":
                ox, oy = w * 0.02 * np.sin(t * np.pi * 2), h * 0.12 * (t - 0.5) * 2
            elif motion_obj == "breathe":
                s = 1.0 + 0.035 * te
                oy = -h * 0.006 * np.sin(t * np.pi * 3)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
            M[0, 2] += ox
            M[1, 2] += oy
            obj = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            mk = cv2.warpAffine(mask, M, (w, h))[:, :, None]
            obj, mk = cam(obj, te, p), cam(mk, te, p)[:, :, None]
            frame = (frame * (1 - mk) + obj * mk).astype(np.uint8)
        for o in overlay:
            if o in fx:
                frame = fx[o].draw(frame)
        if "flash" in overlay:
            st = 0.3
            if t >= st:
                k = np.exp(-(t - st) * 9)
                frame = cv2.addWeighted(frame, 1, np.full_like(frame, 255), 0.75 * k, 0)
                sh = int(14 * k)
                if sh:
                    frame = np.roll(frame, (np.random.randint(-sh, sh + 1), np.random.randint(-sh, sh + 1)), (0, 1))
        if prev_frame is not None and i < 9:  # soft dissolve from the previous scene
            a = (i + 1) / 10
            frame = cv2.addWeighted(prev_frame, 1 - a, frame, a, 0)
        enc.stdin.write(frame.tobytes())
        last = frame
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"encode failed for {out}")
    print(f"  motion={motion_obj} effects={overlay} sound={sfx}", flush=True)
    return last


def punch_cut(clip, at=0.55, w=1920, h=1080):
    """Long still-picture shot -> two shots: wide, then a hard cut to a closer framing."""
    secs = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                 "-of", "default=nw=1:nk=1", str(clip)], check=True, capture_output=True,
                                text=True).stdout)
    t1 = secs * at
    tmp = clip.with_suffix(".cut.mp4")
    vf = (f"[0:v]split[a][b];[a]trim=0:{t1:.3f},setpts=PTS-STARTPTS[a1];"
          f"[b]trim={t1:.3f},setpts=PTS-STARTPTS,crop=iw/1.3:ih/1.3,scale={w}:{h}:flags=lanczos,setsar=1[b1];"
          f"[a1][b1]concat=n=2:v=1:a=0,format=yuv420p[v]")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(clip), "-filter_complex", vf, "-map", "[v]",
                    "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "copy",
                    "-video_track_timescale", "24000", str(tmp)], check=True)
    tmp.replace(clip)


def render_ai_clip(anim, audio, secs, prompt, out, fps=24, w=1920, h=1080, clean_frames=None):
    """Use a real AI-animated clip (from Kaggle) for this scene, timed to the voice.
    Only the clean part (before any morphing) is used, never slowed down much;
    for long lines it plays forward then backward (a smooth loop)."""
    _, _, sfx = plan(prompt)
    src = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "default=nw=1:nk=1", str(anim)],
                               check=True, capture_output=True, text=True).stdout)
    clean = min(src, (clean_frames or 10**6) / 24.0)
    n = max(2, round(secs * fps))
    target = n / fps
    smooth = "minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
    if target <= clean * 1.15:
        vf = (f"[0:v]trim=0:{clean:.3f},setpts=PTS-STARTPTS,setpts=PTS*{max(target / clean, 0.5):.4f}"
              f",scale={w}:{h}:flags=lanczos,fps={fps},format=yuv420p[v]")
    else:
        # never play backwards: smooth slow motion first, then (if the line is long) a cut to a
        # close-up of the final moment with a slow push, the way an editor would cover it
        f = target / clean
        if f > 2.0:
            f = 1.6
        d1 = clean * f
        rest = target - d1
        shot1 = (f"trim=0:{clean:.3f},setpts=PTS-STARTPTS,scale=960:540,setpts=PTS*{f:.4f},{smooth},"
                 f"scale={w}:{h}:flags=lanczos,fps={fps},format=yuv420p")
        if rest < 0.05:
            vf = f"[0:v]{shot1}[v]"
        else:
            last = max(0.0, clean - 1.5 / fps)
            hold = int(rest * fps) + 2
            vf = (f"[0:v]split[p][q];[p]{shot1}[s1];"
                  f"[q]trim={last:.3f}:{clean:.3f},setpts=PTS-STARTPTS,select='eq(n,0)',"
                  f"loop=loop={hold}:size=1:start=0,setpts=N/{fps}/TB,scale={w * 2}:{h * 2}:flags=lanczos,"
                  f"crop={int(w * 2 / 1.3)}:{int(h * 2 / 1.3)}:x='(iw-ow)/2+(t-{rest / 2:.3f})*24':"
                  f"y='(ih-oh)/2-(t-{rest / 2:.3f})*8',scale={w}:{h}:flags=lanczos,fps={fps},"
                  f"format=yuv420p[s2];[s1][s2]concat=n=2:v=1:a=0[v]")
    cmd = ["ffmpeg", "-y", "-i", str(anim), "-i", str(audio)]
    if sfx:
        sfx_file = out.with_suffix(".sfx.wav")
        make_sfx(sfx, target, sfx_file)
        cmd += ["-i", str(sfx_file), "-filter_complex",
                vf + ";[1:a]apad[vo];[2:a]volume=0.30[s];[vo][s]amix=inputs=2:duration=first:normalize=0[a]",
                "-map", "[v]", "-map", "[a]"]
    else:
        cmd += ["-filter_complex", vf + ";[1:a]apad[a]", "-map", "[v]", "-map", "[a]"]
    cmd += ["-t", f"{target:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-video_track_timescale", "24000", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"  AI-animated clip used ({clean:.1f}s clean), sound={sfx}", flush=True)
