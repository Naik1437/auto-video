# Runs on Kaggle's free GPU. Turns still pictures into short AI-animated clips (LTX-Video).
# Input: /kaggle/input/<dataset>/jobs.json + pictures. Output: /kaggle/working/clips/*.mp4 + log.json
import glob
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers",
                "accelerate", "sentencepiece", "imageio", "imageio-ffmpeg"], check=False)
subprocess.run(["nvidia-smi"], check=False)

import torch
from diffusers.utils import export_to_video
from PIL import Image

OUT = "/kaggle/working/clips"
os.makedirs(OUT, exist_ok=True)
log = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "clips": []}

jobs_file = (glob.glob("/kaggle/input/**/jobs.json", recursive=True) or [None])[0]
base = os.path.dirname(jobs_file)
jobs = json.load(open(jobs_file))
print(f"{len(jobs['clips'])} clips to make on {log['gpu']}", flush=True)

# Try the fast distilled model first, then fall back.
CANDIDATES = jobs.get("models", [
    ("Lightricks/LTX-Video-0.9.6-distilled", "condition", 8, 1.0),
    ("Lightricks/LTX-Video-0.9.5", "condition", 30, 3.0),
    ("Lightricks/LTX-Video", "i2v", 40, 3.0),
])
pipe, used = None, None
for repo, kind, steps, cfg in CANDIDATES:
    try:
        t = time.time()
        if kind == "condition":
            from diffusers import LTXConditionPipeline as P
        else:
            from diffusers import LTXImageToVideoPipeline as P
        pipe = P.from_pretrained(repo, torch_dtype=torch.float16)
        pipe.enable_model_cpu_offload()
        pipe.vae.enable_tiling()
        used = (repo, kind, steps, cfg)
        print(f"loaded {repo} in {time.time() - t:.0f}s", flush=True)
        break
    except Exception as e:
        print(f"could not load {repo}: {e}", flush=True)
if pipe is None:
    raise SystemExit("no LTX model could be loaded")
log["model"] = used[0]
repo, kind, steps, cfg = used
NEG = "worst quality, inconsistent motion, blurry, jittery, distorted, text, watermark"

for c in jobs["clips"]:
    out = os.path.join(OUT, c["name"] + ".mp4")
    if os.path.exists(out):
        continue
    img = Image.open(os.path.join(base, c["image"])).convert("RGB").resize((768, 448))
    t = time.time()
    try:
        kw = dict(prompt=c["prompt"], negative_prompt=NEG, width=768, height=448,
                  num_frames=c.get("frames", 97), num_inference_steps=steps, guidance_scale=cfg,
                  generator=torch.Generator("cuda").manual_seed(c.get("seed", 0)))
        if kind == "condition":
            from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
            frames = pipe(conditions=[LTXVideoCondition(image=img, frame_index=0)], **kw).frames[0]
        else:
            frames = pipe(image=img, **kw).frames[0]
        export_to_video(frames, out, fps=24)
        secs = time.time() - t
        print(f"{c['name']}: {secs:.0f}s", flush=True)
        log["clips"].append({"name": c["name"], "seconds": round(secs, 1)})
    except Exception as e:
        print(f"{c['name']} failed: {e}", flush=True)
        log["clips"].append({"name": c["name"], "error": str(e)[:300]})
    json.dump(log, open("/kaggle/working/log.json", "w"), indent=1)

json.dump(log, open("/kaggle/working/log.json", "w"), indent=1)
print("DONE", json.dumps(log), flush=True)
