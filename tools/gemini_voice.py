"""Natural Hindi narration with Google Gemini TTS (free tier: ~10 requests/day).

The whole script is read in a few long requests (so one video uses ~4 requests),
then cut back into one audio file per scene at the natural pauses.
"""
import base64
import json
import re
import subprocess
import time
import urllib.error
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
    ranked = sorted(names, key=rank, reverse=True)
    print(f"Gemini voice models (best first): {', '.join(ranked)}", flush=True)
    return ranked


def _save_audio(part, out_wav):
    raw = base64.b64decode(part["data"])
    mime = part.get("mimeType", "")
    if raw[:4] == b"RIFF" or "wav" in mime:
        cmd = ["ffmpeg", "-y", "-i", "-"]
    else:
        m = re.search(r"rate=(\d+)", mime)
        cmd = ["ffmpeg", "-y", "-f", "s16le", "-ar", m.group(1) if m else "24000", "-ac", "1", "-i", "-"]
    subprocess.run(cmd + ["-ar", "48000", "-ac", "2", str(out_wav)], input=raw, check=True,
                   capture_output=True)


def tts_chunk(key, models, text, voice, style, out_wav):
    import hashlib
    h = hashlib.sha1(f"{voice}|{style}|{text}".encode()).hexdigest()[:16]
    resp_file = out_wav.parent / "voicecache" / f"{h}.json"
    resp_file.parent.mkdir(exist_ok=True)
    if resp_file.exists():  # never pay twice for the same audio
        _save_audio(json.loads(resp_file.read_text()), out_wav)
        return
    body = json.dumps({
        "contents": [{"parts": [{"text": f"{style}\n\n{text}"}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    }).encode()
    for model in models:
        for attempt in range(3):
            req = urllib.request.Request(f"{API}/models/{model}:generateContent?key={key}",
                                         data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=900) as r:
                    data = json.loads(r.read())
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="ignore")[:300]
                print(f"  {model}: HTTP {e.code} {msg}", flush=True)
                if e.code == 429 and "PerDay" in msg:
                    break                     # daily limit: try the next model
                if e.code in (400, 401, 403, 404):
                    break
                time.sleep(65)
                continue
            except Exception as e:
                print(f"  {model}: {e}", flush=True)
                time.sleep(30)
                continue
            part = data["candidates"][0]["content"]["parts"][0]["inlineData"]
            print(f"  voice from {model}, type {part.get('mimeType')}", flush=True)
            resp_file.write_text(json.dumps(part))
            _save_audio(part, out_wav)
            time.sleep(65)  # free tier: tokens per minute
            return
    raise RuntimeError("Gemini voice failed on every model (daily free limit reached?)")


def tts_styled(key, model, lines, voice, out_wav):
    """Gemini 3.8+ Interactions API: every line carries its own emotion (speech_metadata)."""
    import hashlib
    sig = json.dumps(lines, ensure_ascii=False) + voice + model
    resp_file = out_wav.parent / "voicecache" / (hashlib.sha1(sig.encode()).hexdigest()[:16] + ".json")
    resp_file.parent.mkdir(exist_ok=True)
    if resp_file.exists():
        _save_audio(json.loads(resp_file.read_text()), out_wav)
        return True
    body = {
        "model": model,
        "input": [{"type": "user_input", "content": [{
            "type": "text", "text": text,
            "annotations": [{"type": "speech_metadata", "style": style}]}]} for text, style in lines],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": [{"voice": voice}]},
    }
    req = urllib.request.Request(f"{API}/interactions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"  styled voice {model}: HTTP {e.code} {e.read().decode(errors='ignore')[:300]}", flush=True)
        return False
    except Exception as e:
        print(f"  styled voice {model}: {e}", flush=True)
        return False
    audio = [c for st in data.get("steps", []) if st.get("type") == "model_output"
             for c in st.get("content", []) if c.get("type") == "audio"]
    if not audio:
        print(f"  styled voice {model}: no audio in reply {str(data)[:200]}", flush=True)
        return False
    part = {"data": audio[-1]["data"], "mimeType": audio[-1].get("mime_type", "audio/wav")}
    resp_file.write_text(json.dumps(part))
    _save_audio(part, out_wav)
    time.sleep(65)
    return True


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


def _norm(t):
    return re.sub(r"[^\w]", "", t.lower().replace("\u093c", ""))  # drop spaces, punctuation, nukta


_WHISPER = None


def align(wav, texts):
    """Exact scene boundaries: Whisper hears the narration word by word, and the words
    are matched back to the script lines. Returns the start time of every line after the first."""
    global _WHISPER
    from difflib import SequenceMatcher
    from faster_whisper import WhisperModel
    if _WHISPER is None:
        _WHISPER = WhisperModel("small", device="cpu", compute_type="int8")
    import numpy as np
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-f", "s16le", "-ac", "1",
                          "-ar", "16000", "-"], check=True, capture_output=True).stdout
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0  # skip PyAV entirely
    segs, _ = _WHISPER.transcribe(audio, language="hi", word_timestamps=True, beam_size=1,
                                  vad_filter=False)
    heard, times = "", []
    for seg in segs:
        for w in seg.words:
            n = _norm(w.word)
            heard += n
            times += [(w.start, w.end)] * len(n)
    script, starts = "", []
    for t in texts:
        starts.append(len(script))
        script += _norm(t)
    sm = SequenceMatcher(None, script, heard, autojunk=False)
    pos = {}
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            pos[a + k] = b + k
    keys = sorted(pos)
    out = []
    for st in starts[1:]:
        nxt = next((k for k in keys if k >= st), None)  # first heard char of this line
        out.append(times[pos[nxt]][0] if nxt is not None else None)
    print(f"  aligned {sum(x is not None for x in out)}/{len(out)} line starts by listening", flush=True)
    return out


def narrate(key, scenes, voice, style, work, chunk_scenes=56):
    """Writes work/voice/NNN.wav for every scene. Returns nothing."""
    models = pick_model(key)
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
            done = False
            if all("emotion" in scenes[i] for i in idx):
                lines = [(scenes[i].get("tag", "") + scenes[i]["text"] + " " +
                          scenes[i].get("pause_after", "<short pause>"), scenes[i]["emotion"]) for i in idx]
                for m in [x for x in models if "3.8" in x or "4" in x.split("-")[1][:1]]:
                    if tts_styled(key, m, lines, voice, chunk):
                        expect = len(text) * 0.08  # rough seconds for this much Hindi
                        got = duration(chunk)
                        if got > 0.6 * expect:
                            print(f"  emotional voice from {m}: {got:.0f}s", flush=True)
                            done = True
                            break
                        print(f"  styled reply too short ({got:.0f}s of ~{expect:.0f}s); not using it", flush=True)
                        chunk.unlink()
            if not done:
                tts_chunk(key, models, text, voice, style, chunk)
        total = duration(chunk)
        pauses = silences(chunk)
        try:
            heard = align(chunk, [scenes[i]["text"] for i in idx])
        except Exception as e:
            print(f"  listening alignment failed ({e}); using pauses", flush=True)
            heard = [None] * (len(idx) - 1)
        # Keep only listening results that make sense, fill the rest by text length
        # between trusted points, then tidy every cut to the nearest real pause.
        n = len(idx)
        lens = [len(scenes[i]["text"]) + 8 for i in idx]
        rate = total / sum(lens)
        # Largest chain of listening results where every gap has a believable length.
        pts = [(0, 0.0)] + [(k, heard[k - 1]) for k in range(1, n) if heard[k - 1] is not None] + [(n, total)]

        def ok(a, b, loose=False):
            (ka, ta), (kb, tb) = a, b
            expect = sum(lens[ka:kb]) * rate
            return tb - ta > 0.3 and (loose or 0.5 * expect <= tb - ta <= 2.0 * expect)

        best = [None] * len(pts)  # (chain length, previous index)
        best[0] = (1, -1)
        for j in range(1, len(pts)):
            loose = j == len(pts) - 1
            for i in range(j):
                if best[i] and ok(pts[i], pts[j], loose) and (best[j] is None or best[i][0] + 1 > best[j][0]):
                    best[j] = (best[i][0] + 1, i)
        anchors, j = {}, len(pts) - 1
        while j >= 0 and best[j]:
            anchors[pts[j][0]] = pts[j][1]
            j = best[j][1]
        anchors.setdefault(0, 0.0)
        anchors[n] = total
        keys = sorted(anchors)
        starts = [0.0] * (n + 1)
        trusted = [False] * (n + 1)
        for a_k, b_k in zip(keys, keys[1:]):
            ta, tb = anchors[a_k], anchors[b_k]
            span = sum(lens[a_k:b_k])
            acc = 0
            for k in range(a_k, b_k):
                starts[k] = ta + (tb - ta) * acc / span
                acc += lens[k]
            trusted[a_k] = True
        starts[n] = total
        print(f"  trusted {sum(trusted[1:n])}/{n - 1} line starts, filled the rest", flush=True)
        cuts, prev = [0.0], 0.0
        for k in range(1, n):
            guess = starts[k]
            lo, hi = (guess - 0.45, guess + 0.1) if trusted[k] else (guess - 1.2, guess + 1.2)
            floor = prev + max(0.3, 0.5 * lens[k - 1] * rate)  # no line shorter than half its expected length
            near = [p for p in pauses if floor < p < total - 0.2 and lo < p < hi]
            cut = min(near, key=lambda p: abs(p - guess)) if near else max(guess - 0.05, floor)
            cut = min(cut, total - 0.3 * (n - k))   # always leave room for the remaining lines
            cut = max(cut, prev + 0.1)
            cuts.append(cut)
            prev = cut
        cuts.append(total)
        for k, i in enumerate(idx):
            subprocess.run(["ffmpeg", "-y", "-i", str(chunk), "-ss", f"{cuts[k]:.3f}",
                            "-to", f"{cuts[k + 1]:.3f}", "-ar", "48000", "-ac", "2",
                            str(vdir / f"{i:03}.wav")], check=True, capture_output=True)
