"""Natural Hindi narration with Google Gemini TTS (free tier: ~10 requests/day).

The whole script is read in a few long requests (so one video uses ~4 requests),
then cut back into one audio file per scene at the natural pauses.
"""
import base64
import json
import re
import subprocess
import time
import urllib.request

API = "https://generativelanguage.googleapis.com/v1beta"


def _get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def pick_model(key):
    """Newest Flash TTS model this key can use (names change over time)."""
    names = []
    url = f"{API}/models?pageSize=1000&key={key}"
    for m in _get(url).get("models", []):
        n = m["name"].split("/")[-1]
        if "tts" in n and "generateContent" in m.get("supportedGenerationMethods", []):
            names.append(n)
    if not names:
        raise RuntimeError("No Gemini TTS model available for this key")

    def rank(n):
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", n)]
        return ("flash" in n and "lite" not in n, nums[0] if nums else 0, "preview" not in n)
    best = max(names, key=rank)
    print(f"Gemini voice model: {best}  (available: {', '.join(sorted(names))})", flush=True)
    return best


def tts_chunk(key, model, text, voice, style, out_wav):
    body = {
        "contents": [{"parts": [{"text": f"{style}\n\n{text}"}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    }
    req = urllib.request.Request(
        f"{API}/models/{model}:generateContent?key={key}",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                data = json.loads(r.read())
            part = data["candidates"][0]["content"]["parts"][0]["inlineData"]
            rate = int(re.search(r"rate=(\d+)", part.get("mimeType", "rate=24000")).group(1))
            pcm = base64.b64decode(part["data"])
            subprocess.run(["ffmpeg", "-y", "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "-",
                            "-ar", "48000", "-ac", "2", str(out_wav)],
                           input=pcm, check=True, capture_output=True)
            return
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")[:300]
            print(f"  Gemini HTTP {e.code}: {msg}", flush=True)
            if e.code in (400, 401, 403):
                raise
        except Exception as e:
            print(f"  Gemini retry {attempt + 1}: {e}", flush=True)
        time.sleep(30 * (attempt + 1))  # free tier allows ~3 requests per minute
    raise RuntimeError("Gemini voice failed")


def silences(wav):
    """Midpoints of pauses in the narration."""
    err = subprocess.run(["ffmpeg", "-i", str(wav), "-af", "silencedetect=noise=-38dB:d=0.12",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    return [(s + e) / 2 for s, e in zip(starts, ends)]


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return float(out)


def narrate(key, scenes, voice, style, work, chunk_scenes=30):
    """Writes work/voice/NNN.wav for every scene. Returns nothing."""
    model = pick_model(key)
    vdir = work / "voice"
    groups = [list(range(i, min(i + chunk_scenes, len(scenes))))
              for i in range(0, len(scenes), chunk_scenes)]
    for g_no, idx in enumerate(groups):
        if all((vdir / f"{i:03}.wav").exists() for i in idx):
            continue
        chunk = work / f"narration_{g_no}.wav"
        if not chunk.exists():
            text = "\n".join(scenes[i]["text"] for i in idx)
            print(f"Gemini voice part {g_no + 1}/{len(groups)} ({len(idx)} scenes)", flush=True)
            tts_chunk(key, model, text, voice, style, chunk)
            time.sleep(22)
        total = duration(chunk)
        pauses = silences(chunk)
        # Expected scene ends by text length, then snapped to the nearest real pause.
        lens = [len(scenes[i]["text"]) + 8 for i in idx]
        cum, s = [], 0
        for L in lens:
            s += L
            cum.append(s / sum(lens) * total)
        cuts, prev = [0.0], 0.0
        for k, guess in enumerate(cum[:-1]):
            near = [p for p in pauses if prev + 0.4 < p < total - 0.4 and abs(p - guess) < 1.5]
            cut = min(near, key=lambda p: abs(p - guess)) if near else max(guess, prev + 0.4)
            cuts.append(cut)
            prev = cut
        cuts.append(total)
        for k, i in enumerate(idx):
            subprocess.run(["ffmpeg", "-y", "-i", str(chunk), "-ss", f"{cuts[k]:.3f}",
                            "-to", f"{cuts[k + 1]:.3f}", "-ar", "48000", "-ac", "2",
                            str(vdir / f"{i:03}.wav")], check=True, capture_output=True)
