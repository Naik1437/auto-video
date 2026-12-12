"""Collect a project's pictures (from the picture cache) into a folder for Kaggle,
with jobs.json describing how each one should move.

Usage: python tools/kaggle/prepare.py projects/safed-sagar out_dir
"""
import hashlib
import json
import pathlib
import shutil
import sys

project, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
cfg = json.loads((project / "scenes.json").read_text(encoding="utf-8"))
out.mkdir(parents=True, exist_ok=True)
cache = project / "work" / "piccache"
jobs, missing = [], 0
for i, s in enumerate(cfg["scenes"]):
    prompt = f"{s['prompt']}, {cfg['style']}"
    name = hashlib.sha1(f"{prompt}|{cfg.get('seed', 42) + i}".encode()).hexdigest()[:16] + ".jpg"
    src = cache / name
    if not src.exists():
        missing += 1
        continue
    shutil.copy(src, out / f"{i:03}.jpg")
    jobs.append({"name": f"{i:03}", "image": f"{i:03}.jpg", "seed": i,
                 "prompt": f"{s['prompt']}, natural smooth movement, cinematic 3D animation, "
                           f"Pixar style, soft lighting"})
(out / "jobs.json").write_text(json.dumps({"clips": jobs}, indent=1))
print(f"{len(jobs)} pictures ready, {missing} missing")
if missing:
    sys.exit(1)
