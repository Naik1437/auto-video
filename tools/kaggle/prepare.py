"""Collect a project's pictures (from the picture cache) into a folder for Kaggle,
with jobs.json describing how each one should move.

Usage: python tools/kaggle/prepare.py projects/safed-sagar out_dir [scene numbers, e.g. 3,16,93]
"""
import hashlib
import json
import pathlib
import re
import shutil
import sys

project, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
only = {int(x) - 1 for x in sys.argv[3].split(",")} if len(sys.argv) > 3 and sys.argv[3] else None
cfg = json.loads((project / "scenes.json").read_text(encoding="utf-8"))
out.mkdir(parents=True, exist_ok=True)
cache = project / "work" / "piccache"


def kind(p):
    p = p.lower()
    has = lambda *w: any(re.search(rf"\b{x}", p) for x in w)
    head = " ".join(p.split()[:5])  # the subject comes first: "a large crowd of people watching jets"
    if any(re.search(rf"\b{x}", head) for x in ("crowd", "man", "men", "people", "soldier", "officer", "pilots",
                                                    "engineer", "crew", "shepherd", "instructor",
                                                    "teacher", "technician", "porters", "hand")):
        return "people"
    if has("parachute", "fighter jet", "jets", "helicopter", "delta-wing", "missile with",
           "bomb flying", "guided bomb flying") and not has("pilot in", "pilot's", "pilots in", "close-up"):
        return "vehicle"
    if has("man", "men", "soldier", "pilot", "officer", "crowd", "engineer", "crew", "shepherd",
           "instructor", "teacher", "technician", "porters", "people", "hand", "face"):
        return "people"
    return "scene"


STYLE = {
    "vehicle": "It moves smoothly and steadily across the frame and keeps exactly the same shape; "
               "the camera tracks it slowly. Stable, sharp, cinematic 3D animation.",
    "people": "Almost still: very subtle natural movement, gentle breathing, a slow camera push-in. "
              "Faces, helmets and bodies keep their exact shape. Stable, sharp, cinematic 3D animation.",
    "scene": "Slow cinematic camera drift; clouds, snow, smoke or light move gently while everything "
             "else stays still. Stable, sharp, cinematic 3D animation.",
}

jobs, missing = [], 0
for i, s in enumerate(cfg["scenes"]):
    if only is not None and i not in only:
        continue
    prompt = f"{s['prompt']}, {cfg['style']}"
    name = hashlib.sha1(f"{prompt}|{cfg.get('seed', 42) + i}".encode()).hexdigest()[:16] + ".jpg"
    src = cache / name
    if not src.exists():
        missing += 1
        continue
    shutil.copy(src, out / f"{i:03}.jpg")
    k = kind(s["prompt"])
    jobs.append({"name": f"{i:03}", "image": f"{i:03}.jpg", "seed": i, "kind": k,
                 "prompt": f"{s['prompt'][0].upper()}{s['prompt'][1:]}. {STYLE[k]}"})
settings = {"budget_minutes": 40 if only is not None else 330}
(out / "jobs.json").write_text(json.dumps({"settings": settings, "clips": jobs}, indent=1))
print(f"{len(jobs)} pictures ready, {missing} missing")
if missing:
    sys.exit(1)
