# Runs on Kaggle's free GPU. Turns still pictures into short, clean AI-animated clips.
#   1. LTX-Video makes a 3 s clip with calm, scene-appropriate motion
#   2. an AI checker (CLIP) compares every frame with the start; the clip is cut
#      before anything starts to morph, or made again with another seed
#   3. Real-ESRGAN sharpens every frame and the clip is saved at 1920x1080, 24 fps
# Input: /kaggle/input/<dataset>/jobs.json + pictures. Output: /kaggle/working/clips/*.mp4 + log.json
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

T_START = time.time()
# Same installs as the run that worked; spandrel without its dependencies so torch is never replaced.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers",
                "accelerate", "sentencepiece", "imageio", "imageio-ffmpeg"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "spandrel"], check=False)
subprocess.run(["nvidia-smi"], check=False)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

OUT = "/kaggle/working/clips"
os.makedirs(OUT, exist_ok=True)
log = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "clips": []}
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
dev = "cuda"

jobs_file = (glob.glob("/kaggle/input/**/jobs.json", recursive=True) or [None])[0]
base = os.path.dirname(jobs_file)
jobs = json.load(open(jobs_file))
S = jobs.get("settings", {})
FRAMES = S.get("frames", 73)          # 3 s at 24 fps (must be 8n+1)
STEPS = S.get("steps", 30)
CFG = S.get("guidance", 3.0)
KEEP_SIM = S.get("keep_similarity", 0.88)   # frames less similar than this to the start count as morphed
MIN_CLEAN = S.get("min_clean_frames", 36)   # need at least 1.5 s of clean motion
TRIES = S.get("tries", 2)
BUDGET_MIN = S.get("budget_minutes", 330)   # stop starting new clips after this, so the run always ends
NEG = ("morphing, warping, melting, deformed face, distorted body, extra limbs, mutated hands, "
       "flicker, blurry, low quality, jitter, shaky, sudden camera movement, text, watermark")
print(f"{len(jobs['clips'])} clips on {log['gpu']}", flush=True)

# ---- models ----
from diffusers import LTXConditionPipeline
from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
pipe = LTXConditionPipeline.from_pretrained("Lightricks/LTX-Video-0.9.5", torch_dtype=torch.float16)
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()
log["model"] = "Lightricks/LTX-Video-0.9.5"

from transformers import CLIPModel, CLIPProcessor
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).half().eval()
cproc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

esr = None
try:
    esr_path = "/tmp/realesr-general-x4v3.pth"
    urllib.request.urlretrieve(
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth", esr_path)
    from spandrel import ModelLoader
    esr = ModelLoader().load_from_file(esr_path).model.to(dev).half().eval()
    log["upscaler"] = "Real-ESRGAN general-x4v3"
except Exception as e:
    import traceback; traceback.print_exc()
    log["upscaler"] = f"none ({e})"
print("upscaler:", log["upscaler"], flush=True)


def embed(frames):
    with torch.no_grad():
        x = cproc(images=frames, return_tensors="pt")["pixel_values"].to(dev).half()
        e = clip.get_image_features(pixel_values=x)
        if not torch.is_tensor(e):  # newer transformers return an output object
            e = getattr(e, "image_embeds", None) if getattr(e, "image_embeds", None) is not None else e.pooler_output
        return F.normalize(e.float(), dim=-1)


def clean_length(frames):
    """How many frames from the start stay close to the first frame (no morphing)."""
    e = embed(frames)
    sims = (e @ e[0:1].T).squeeze(1).cpu().numpy()
    bad = np.where(sims < KEEP_SIM)[0]
    return (int(bad[0]) if len(bad) else len(frames)), [round(float(s), 3) for s in sims[::8]]


def upscale_and_save(frames, out):
    import imageio.v2 as iio
    w = iio.get_writer(out, fps=24, codec="libx264", quality=None,
                       ffmpeg_params=["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"])
    with torch.no_grad():
        for i in range(0, len(frames), 4):
            batch = np.stack([np.asarray(f) for f in frames[i:i + 4]])
            x = torch.from_numpy(batch).to(dev).permute(0, 3, 1, 2).half() / 255
            y = esr(x) if esr is not None else x
            y = F.interpolate(y.float(), size=(1080, 1920), mode="bicubic", antialias=True)
            y = (y.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
            for fr in y:
                w.append_data(fr)
    w.close()


for c in jobs["clips"]:
    out = os.path.join(OUT, c["name"] + ".mp4")
    if os.path.exists(out):
        continue
    if (time.time() - T_START) / 60 > BUDGET_MIN:
        log["stopped_early"] = f"time budget reached before {c['name']}"
        print(log["stopped_early"], flush=True)
        break
    img = Image.open(os.path.join(base, c["image"])).convert("RGB").resize((768, 448))
    t0 = time.time()
    best = None
    for k in range(TRIES):
        tg = time.time()
        try:
            frames = pipe(conditions=[LTXVideoCondition(image=img, frame_index=0)],
                          prompt=c["prompt"], negative_prompt=NEG, width=768, height=448,
                          num_frames=FRAMES, num_inference_steps=STEPS, guidance_scale=CFG,
                          generator=torch.Generator("cuda").manual_seed(c.get("seed", 0) * 7 + k)).frames[0]
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"{c['name']} try {k + 1} failed: {e}", flush=True)
            continue
        try:
            n, curve = clean_length(frames)
        except Exception as e:
            import traceback; traceback.print_exc()
            n, curve = len(frames) * 2 // 3, []   # checker broke: keep the safer first two-thirds
        print(f"{c['name']} try {k + 1}: {time.time() - tg:.0f}s, clean {n}/{len(frames)} frames, "
              f"similarity {curve}", flush=True)
        if best is None or n > best[0]:
            best = (n, frames, curve)
        if n >= len(frames) - 1:
            break
    entry = {"name": c["name"], "kind": c.get("kind"), "gen_seconds": round(time.time() - t0, 1)}
    if best is None or best[0] < MIN_CLEAN:
        entry["status"] = "unstable"  # the video builder will use motion graphics instead
        entry["clean_frames"] = best[0] if best else 0
    else:
        n, frames, curve = best
        tu = time.time()
        upscale_and_save(frames[:n], out)
        entry["upscale_seconds"] = round(time.time() - tu, 1)
        entry.update(status="ok", clean_frames=n, similarity=curve)
    log["clips"].append(entry)
    print(f"{c['name']}: {entry['status']} in {time.time() - t0:.0f}s", flush=True)
    json.dump(log, open("/kaggle/working/log.json", "w"), indent=1)

json.dump(log, open("/kaggle/working/log.json", "w"), indent=1)
print("DONE", flush=True)
