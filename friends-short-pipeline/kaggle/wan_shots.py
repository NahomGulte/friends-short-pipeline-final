"""Kaggle notebook script: animate keyframes with Wan 2.2 TI2V-5B (image-to-video). UNTESTED DRAFT.

What was verified (Wan-AI model card): the official repo supports image-to-video with
  python generate.py --task ti2v-5B --size 704*1280 --ckpt_dir ./Wan2.2-TI2V-5B --offload_model True
         --convert_model_dtype --t5_cpu --image X.jpg --prompt "..."
and says it "can run on a GPU with at least 24GB VRAM". A Kaggle T4 has 16 GB, so expect an
out-of-memory error or a very slow run, and log it in FAILURES.md. The card's diffusers example is
text-to-video only (WanPipeline), so the diffusers image-to-video backend below is a guess that this
checkpoint works with WanImageToVideoPipeline; if it raises, switch backends.

WAN_BACKEND=diffusers (default): square drafts at cfg["size"]. Setup cell:
    !pip install -q -U git+https://github.com/huggingface/diffusers transformers accelerate
WAN_BACKEND=official: portrait 704*1280 only (the official CLI supports 1280*704 or 704*1280), so the
    16:9 export is cropped from a vertical clip. Setup cell:
    !git clone https://github.com/Wan-Video/Wan2.2 /kaggle/working/Wan2.2
    !pip install -q -r /kaggle/working/Wan2.2/requirements.txt   (flash-attn may fail on a T4)
    !huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir /kaggle/working/Wan2.2-TI2V-5B

Each clip is saved as it finishes with a .meta.json cache key, and finished clips are skipped, so a
timeout loses at most one shot. Download clips and .meta.json files into outputs/clips/.
If neither backend works, do nothing: assembly uses Ken Burns for every shot."""
import glob
import json
import os
import subprocess
import time

job_file = glob.glob("/kaggle/input/**/wan_job.json", recursive=True)[0]
base = os.path.dirname(job_file)
cfg = json.load(open(job_file))
SIZE, STEPS = cfg["size"], cfg["steps"]
BACKEND = os.environ.get("WAN_BACKEND", "diffusers")
OUT = "/kaggle/working/clips"
os.makedirs(OUT, exist_ok=True)

if BACKEND == "diffusers":
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from diffusers.utils import export_to_video, load_image

    MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=torch.float16)
    pipe.enable_model_cpu_offload()

    def render(j, out):
        img = load_image(os.path.join(base, j["image"])).resize((SIZE, SIZE))
        frames = pipe(image=img, prompt=j["prompt"], height=SIZE, width=SIZE,
                      num_frames=j["num_frames"], num_inference_steps=STEPS, guidance_scale=5.0,
                      generator=torch.Generator("cpu").manual_seed(j["seed"])).frames[0]
        export_to_video(frames, out, fps=24)
else:
    from PIL import Image, ImageOps

    MODEL = "Wan-AI/Wan2.2-TI2V-5B (official repo)"

    def render(j, out):
        src = os.path.join("/kaggle/working", f"in_{j['id']}.png")
        ImageOps.fit(Image.open(os.path.join(base, j["image"])).convert("RGB"), (704, 1280)).save(src)
        subprocess.run(["python", "generate.py", "--task", "ti2v-5B", "--size", "704*1280",
                        "--ckpt_dir", "/kaggle/working/Wan2.2-TI2V-5B", "--offload_model", "True",
                        "--convert_model_dtype", "--t5_cpu", "--image", src, "--prompt", j["prompt"],
                        "--base_seed", str(j["seed"]), "--frame_num", str(j["num_frames"]),
                        "--sample_steps", str(STEPS), "--save_file", out],
                       cwd="/kaggle/working/Wan2.2", check=True)

for j in cfg["jobs"]:
    out = f"{OUT}/{j['id']}.mp4"
    meta = out + ".meta.json"
    if os.path.exists(out) and os.path.exists(meta) and json.load(open(meta)).get("key") == j["key"]:
        continue
    t0 = time.time()
    try:
        render(j, out)
    except Exception as e:
        print(j["id"], "FAILED:", repr(e)[:300])
        with open("/kaggle/working/runs_kaggle.jsonl", "a") as f:
            f.write(json.dumps({"stage": "shots", "shot": j["id"], "model": MODEL, "seed": j["seed"],
                                "params": {"backend": BACKEND, "size": SIZE, "steps": STEPS},
                                "latency_s": round(time.time() - t0, 1), "ok": False,
                                "error": repr(e)[:300], "cost_usd": 0.0, "list_price_usd": 0.0}) + "\n")
        continue
    json.dump({"key": j["key"]}, open(meta, "w"))
    dt = time.time() - t0
    with open("/kaggle/working/runs_kaggle.jsonl", "a") as f:
        f.write(json.dumps({"stage": "shots", "shot": j["id"], "model": MODEL, "seed": j["seed"],
                            "params": {"backend": BACKEND, "size": SIZE, "steps": STEPS,
                                       "frames": j["num_frames"]},
                            "latency_s": round(dt, 1), "gpu_minutes": round(dt / 60, 2),
                            "ok": True, "error": None, "cost_usd": 0.0, "list_price_usd": 0.0}) + "\n")
    print(j["id"], f"{dt / 60:.1f} min")
