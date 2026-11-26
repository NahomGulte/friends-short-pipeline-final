"""Stage: moving shots. Wan 2.2 TI2V-5B needs a GPU, so it runs on Kaggle (kaggle/wan_shots.py).
This stage writes a job bundle for only the shots whose clip is missing or stale (outputs/wan_job/),
and reports which shots will use a Wan clip and which fall back to Ken Burns at assembly. A clip is
stale when its keyframe, motion prompt, seed, length, size or steps changed since it was made: the
Kaggle script stamps each clip with a .meta.json key and this stage compares it. A clip placed by
hand with no .meta.json is trusted. A missing clip never blocks the film: Ken Burns covers it."""
import json
import os
import shutil

from .common import FAKE, OUT, digest, file_digest, is_fresh, log_run


def _secs():
    return float(os.environ.get("WAN_SECONDS", "3"))


def frames_for(seconds):
    return 4 * round(seconds * 24 / 4) + 1  # Wan wants 4k+1 frames at 24 fps


def _size():
    return int(os.environ.get("WAN_SIZE", "704"))


def _steps():
    return int(os.environ.get("WAN_STEPS", "30"))


def wan_key(s):
    kf = OUT / "keyframes" / f"{s['id']}.jpg"
    return digest(file_digest(kf) if kf.exists() else None, s["motion"]["prompt"],
                  s["motion"].get("seed", s["keyframe"]["seed"]), frames_for(_secs()),
                  _size(), _steps(), "wan2.2-ti2v-5b")


def clip_ok(s):
    clip = OUT / "clips" / f"{s['id']}.mp4"
    if not clip.exists():
        return False
    if not clip.with_name(clip.name + ".meta.json").exists():
        return True  # placed by hand
    return is_fresh(clip, wan_key(s))


def run(sb, shot=None, force=False, _auto_done=False):
    job_dir = OUT / "wan_job"
    shutil.rmtree(job_dir, ignore_errors=True)
    (job_dir / "keyframes").mkdir(parents=True)
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    jobs, have, stale, no_kf = [], [], [], []
    for s in sb["shots"]:
        kf = OUT / "keyframes" / f"{s['id']}.jpg"
        if not kf.exists():
            no_kf.append(s["id"])
            continue
        if not force and clip_ok(s):
            have.append(s["id"])
            continue
        if shot not in (None, s["id"]):
            continue
        stale.append(s["id"])
        shutil.copy(kf, job_dir / "keyframes" / kf.name)
        jobs.append({"id": s["id"], "key": wan_key(s), "image": f"keyframes/{s['id']}.jpg",
                     "prompt": s["motion"]["prompt"],
                     "seed": s["motion"].get("seed", s["keyframe"]["seed"]),
                     "num_frames": frames_for(_secs())})
    (job_dir / "wan_job.json").write_text(json.dumps(
        {"size": _size(), "steps": _steps(), "jobs": jobs}, indent=2))
    fall = [s["id"] for s in sb["shots"] if s["id"] not in have]
    print(f"  Wan clips up to date: {have or 'none'}")
    print(f"  need a Wan clip (in {job_dir}): {stale or 'none'}")
    if no_kf:
        print(f"  no keyframe yet: {no_kf}")
    print(f"  Ken Burns fallback at assembly if not generated: {fall or 'none'}")
    if jobs and os.environ.get("KAGGLE_AUTO") == "1" and not FAKE and not _auto_done:
        from . import kaggle_run
        try:
            kaggle_run.run("wan", job_dir, env={"WAN_BACKEND": os.environ.get("WAN_BACKEND", "diffusers")})
        except Exception as e:  # a failed GPU job must never block the film: Ken Burns covers it
            print(f"  Wan job on Kaggle failed: {str(e)[:200]}\n  Falling back to Ken Burns for the missing shots.")
            log_run("shots", "kaggle-wan", 0, ok=False, error=str(e)[:300], note="fell back to ken_burns")
            return
        run(sb, shot, force, _auto_done=True)
