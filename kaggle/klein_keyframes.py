"""Kaggle notebook script: keyframes with FLUX.2 klein 4B, optionally conditioned on real photos.

UNTESTED DRAFT. First cell (Internet must be ON in the notebook settings):
    !pip install -q -U git+https://github.com/huggingface/diffusers transformers accelerate sentencepiece
Upload outputs/klein_job as a PRIVATE Kaggle dataset and attach it to the notebook.

Run with PROBE=1 first. The model card says klein supports multi-reference editing, but one tutorial
says the open-weight pipeline cannot take reference images (API only). The probe tries one photo and
then all of them on the first shot that has references, so you learn which mode works before spending
quota. Look at probe_single.jpg and probe_multi.jpg: is it the same person? Record the answer in
EXPERIMENTS.md. If neither works, set those shots to painted style (no refs) and log it in FAILURES.md.

Real run output (/kaggle/working/keyframes/): sNN.jpg, sNN.jpg.meta.json (cache key),
sNN.jpg.info.json (which reference mode was really used). Download all three kinds into
outputs/keyframes/. Existing up-to-date images are skipped, so a timeout loses at most one shot."""
import glob
import json
import os
import sys
import time

import torch
from PIL import Image
from diffusers import Flux2KleinPipeline

MODEL = "black-forest-labs/FLUX.2-klein-4B"
PROBE = os.environ.get("PROBE") == "1"
job_file = glob.glob("/kaggle/input/**/klein_job.json", recursive=True)[0]
base = os.path.dirname(job_file)
cfg = json.load(open(job_file))
SIZE, STEPS, GUIDANCE = cfg["size"], cfg["steps"], cfg["guidance"]
OUT = "/kaggle/working/keyframes"
os.makedirs(OUT, exist_ok=True)

pipe = Flux2KleinPipeline.from_pretrained(MODEL, torch_dtype=torch.float16)  # T4 has no bf16
pipe.enable_model_cpu_offload()


def call(prompt, seed, image=None):
    kw = dict(prompt=prompt, height=SIZE, width=SIZE, num_inference_steps=STEPS,
              guidance_scale=GUIDANCE, generator=torch.Generator("cpu").manual_seed(seed))
    if image is not None:
        kw["image"] = image
    return pipe(**kw).images[0]


def load_refs(job):
    return [Image.open(os.path.join(base, r)).convert("RGB") for r in job["refs"]]


def generate(job):
    refs = load_refs(job)
    if not refs:
        return call(job["prompt"], job["seed"]), "text_only", []
    errors = []
    attempts = [("multi_ref", refs)] if len(refs) > 1 else []
    attempts.append(("single_ref", refs[0]))
    for mode, image in attempts:
        try:
            return call(job["prompt"], job["seed"], image), mode, errors
        except Exception as e:  # unsupported argument, OOM, ...
            errors.append(f"{mode}: {repr(e)[:200]}")
    return call(job["prompt"], job["seed"]), "refs_ignored", errors


if PROBE:
    job = next((j for j in cfg["jobs"] if j["refs"]), None)
    if job is None:
        raise SystemExit("No job with reference photos in this bundle.")
    refs = load_refs(job)
    for name, image in (("single", refs[0]), ("multi", refs)):
        try:
            call(job["prompt"], job["seed"], image).save(f"/kaggle/working/probe_{name}.jpg")
            print("PROBE", name, "OK: no error. Check the picture: is it really the same person?")
        except Exception as e:
            print("PROBE", name, "FAILED:", repr(e)[:300])
    print("probe finished")
    sys.exit(0)  # exit code 0 so an automated Kaggle run is marked complete

for j in cfg["jobs"]:
    out = f"{OUT}/{j['id']}.jpg"
    meta = out + ".meta.json"
    if os.path.exists(out) and os.path.exists(meta) and json.load(open(meta)).get("key") == j["key"]:
        continue
    t0 = time.time()
    img, mode, errors = generate(j)
    img.save(out, quality=95)
    json.dump({"key": j["key"]}, open(meta, "w"))
    used = {"text_only": 0, "refs_ignored": 0, "single_ref": 1}.get(mode, len(j["refs"]))
    json.dump({"mode": mode, "refs_requested": len(j["refs"]), "refs_used": used, "errors": errors},
              open(out + ".info.json", "w"))
    dt = time.time() - t0
    with open("/kaggle/working/runs_kaggle.jsonl", "a") as f:
        f.write(json.dumps({"stage": "keyframes", "shot": j["id"], "model": MODEL, "seed": j["seed"],
                            "params": {"size": SIZE, "steps": STEPS, "mode": mode},
                            "latency_s": round(dt, 1), "gpu_minutes": round(dt / 60, 2),
                            "ok": True, "error": None, "cost_usd": 0.0, "list_price_usd": 0.0}) + "\n")
    print(j["id"], mode, f"{dt:.0f}s", errors[:1])
