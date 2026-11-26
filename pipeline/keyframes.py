"""Stage: keyframes. Three backends, chosen per shot with keyframe.model (default flux-2-klein):

  flux-2-klein     FLUX.2 klein 4B on a Kaggle GPU (kaggle/klein_keyframes.py). With KAGGLE_AUTO=1 this
                   stage uploads, runs and downloads by itself (pipeline/kaggle_run.py). Without it, it
                   writes a bundle in outputs/klein_job/ and pauses (ManualStep) for a manual run.
                   Reference photos stay in your own Kaggle session.
  flux-2-klein-cf  FLUX.2 klein 4B on Cloudflare Workers AI: one API call per shot, fully automatic,
                   fast. Reference images are sent as multipart fields input_image_0.. (the field names
                   are UNVERIFIED: the model page does not list them; run `--probe-cf` once). Your photos
                   leave your machine, so read Cloudflare's data terms before sending faces.
  flux-1-schnell   FLUX.1 schnell on Cloudflare, text-only, a fast painted draft.

Cache key per shot = hash of full prompt, seed, backend, size, steps and the CONTENT of each reference photo.
`python -m pipeline.keyframes --refs` makes 4 painted character options via schnell.
`python -m pipeline.keyframes --probe-cf s02` tests klein-on-Cloudflare with 0, 1 and all reference photos."""
import base64
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .common import (FAKE, OUT, ROOT, LIST_PRICE_USD, ManualStep, consent_gate, digest,
                     file_digest, is_fresh, log_run, mark, post_json, post_multipart, require_env)

REFS_DIR = ROOT / "refs_private"  # git-ignored: real photos never enter the repository
KLEIN_SIZE = int(os.environ.get("KLEIN_SIZE", "1024"))
KLEIN_STEPS = 4
CF_KLEIN = "@cf/black-forest-labs/flux-2-klein-4b"
BACKENDS = ("flux-2-klein", "flux-2-klein-cf", "flux-1-schnell")


def cf_model():
    return os.environ.get("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")


def full_prompt(sb, s):
    chars = {c["id"]: c["description"] for c in sb["characters"]}
    parts = [s["keyframe"]["prompt"]]
    parts += [chars[c] for c in s.get("characters", [])]
    parts.append(sb["style_block"])
    return ", ".join(parts)


def backend(sb, s):
    """Per-shot keyframe.model, else meta.keyframe_model, else flux-2-klein (Kaggle)."""
    return s["keyframe"].get("model") or sb["meta"].get("keyframe_model") or "flux-2-klein"


def _photo_list(src):
    """Accept a list or a single string, with or without a leading 'refs_private/'."""
    v = src.get("reference_photos", src.get("photos", []))
    v = [v] if isinstance(v, str) else list(v)
    out = []
    for p in v:
        p = p.replace("\\", "/")
        out.append(p[len("refs_private/"):] if p.startswith("refs_private/") else p)
    return out


def ref_files(sb, s):
    """Reference photo names (relative to refs_private/) for this shot."""
    chars = {c["id"]: c for c in sb["characters"]}
    places = {p["id"]: p for p in sb.get("places", [])}
    ids = s["keyframe"].get("refs")
    if ids is None:
        ids = list(s.get("characters", []))
    names = []
    for i in ids:
        src = chars.get(i) or places.get(i)
        if src is None:
            raise ValueError(f"{s['id']}: unknown reference id {i!r}")
        names += _photo_list(src)
    missing = [n for n in names if not (REFS_DIR / n).exists()]
    if missing:
        raise FileNotFoundError(f"{s['id']}: reference photos missing in {REFS_DIR}: {missing}")
    return names


def key_for(sb, s):
    prompt, seed = full_prompt(sb, s), s["keyframe"]["seed"]
    if backend(sb, s) == "flux-1-schnell":
        return digest(prompt, seed, cf_model(), FAKE)
    refs = [file_digest(REFS_DIR / n) for n in ref_files(sb, s)]
    return digest(prompt, seed, backend(sb, s), KLEIN_SIZE, KLEIN_STEPS, refs, FAKE)


# ---------- Cloudflare ----------
def _cf_headers():
    return {"Authorization": "Bearer " + require_env("CF_API_TOKEN")}


def _cf_url(model):
    return f"https://api.cloudflare.com/client/v4/accounts/{require_env('CF_ACCOUNT_ID')}/ai/run/{model}"


def _flux(prompt, seed, model):
    body = {"prompt": prompt, "steps": 8, "seed": seed}
    try:
        r = post_json(_cf_url(model), body, _cf_headers())
    except RuntimeError as e:
        if "seed" in str(e).lower():  # some models reject seed; retry and note it
            body.pop("seed")
            r = post_json(_cf_url(model), body, _cf_headers())
        else:
            raise
    return base64.b64decode(r["result"]["image"])


def _small_jpeg(path, max_side=1024):
    """Shrink phone photos before upload (huge files are a common cause of rejected requests)."""
    try:
        from PIL import Image
        import io
        im = Image.open(path).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=92)
        return buf.getvalue()
    except Exception:
        return Path(path).read_bytes()


def _klein_cf(prompt, seed, ref_paths):
    fields = {"prompt": prompt, "width": str(KLEIN_SIZE), "height": str(KLEIN_SIZE), "seed": str(seed)}
    files = {f"input_image_{i}": (Path(p).name, _small_jpeg(p), "image/jpeg")
             for i, p in enumerate(list(ref_paths)[:4])}  # unverified field name and limit: see --probe-cf
    try:
        r = post_multipart(_cf_url(CF_KLEIN), fields, files, _cf_headers())
    except RuntimeError as e:
        if "seed" in str(e).lower():
            fields.pop("seed")
            r = post_multipart(_cf_url(CF_KLEIN), fields, files, _cf_headers())
        else:
            raise
    img = r.get("result", r).get("image")
    if not img:
        raise RuntimeError(f"no image in response: {str(r)[:200]}")
    return base64.b64decode(img)


def _fake(path, seed):
    color = "0x%06x" % ((seed * 2654435761) % 0xFFFFFF)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"color=c={color}:s=1024x1024", "-frames:v", "1", "-update", "1", str(path)], check=True)


def _gen(path, prompt, seed, model, stage, shot, refs=None):
    t0 = time.time()
    try:
        if FAKE:
            _fake(path, seed)
        elif "klein" in model:
            path.write_bytes(_klein_cf(prompt, seed, refs or []))
        else:
            path.write_bytes(_flux(prompt, seed, model))
    except Exception as e:
        log_run(stage, "fake" if FAKE else model, time.time() - t0, shot=shot, seed=seed,
                ok=False, error=str(e)[:300], params={"refs": len(refs or [])})
        raise
    log_run(stage, "fake" if FAKE else model, time.time() - t0, shot=shot, seed=seed,
            params={"prompt_chars": len(prompt), "refs": len(refs or []),
                    "steps": KLEIN_STEPS if "klein" in model else 8},
            list_price_usd=LIST_PRICE_USD["flux_schnell"])


# ---------- klein on Kaggle ----------
def _info(out):
    p = out.with_name(out.name + ".info.json")
    return json.loads(p.read_text()) if p.exists() else {}


def _write_bundle(pending):
    job_dir = OUT / "klein_job"
    shutil.rmtree(job_dir, ignore_errors=True)
    (job_dir / "refs").mkdir(parents=True)
    jobs = []
    for p in pending:
        names = []
        for n in p["refs"]:
            src = REFS_DIR / n
            dst = f"{file_digest(src)[:8]}_{Path(n).name}"
            shutil.copy(src, job_dir / "refs" / dst)
            names.append(f"refs/{dst}")
        jobs.append({"id": p["id"], "key": p["key"], "prompt": p["prompt"], "seed": p["seed"], "refs": names})
    (job_dir / "klein_job.json").write_text(json.dumps(
        {"size": KLEIN_SIZE, "steps": KLEIN_STEPS, "guidance": 1.0, "jobs": jobs}, indent=2))
    return job_dir


def run(sb, shot=None, force=False, _auto_done=False):
    consent_gate()
    d = OUT / "keyframes"
    d.mkdir(parents=True, exist_ok=True)
    pending = []
    for s in sb["shots"]:
        if shot not in (None, s["id"]):
            continue
        out = d / f"{s['id']}.jpg"
        key = key_for(sb, s)
        if not force and is_fresh(out, key):
            info = _info(out)
            warn = ""
            if info.get("refs_requested") and not info.get("refs_used"):
                warn = "  WARNING: reference photos were ignored by the model (see FAILURES.md)"
            print(f"  keyframe {s['id']}: cached{warn}")
            continue
        be = backend(sb, s)
        if FAKE or be in ("flux-1-schnell", "flux-2-klein-cf"):
            model = {"flux-1-schnell": cf_model(), "flux-2-klein-cf": CF_KLEIN}.get(be, "flux-2-klein")
            refs = [] if be == "flux-1-schnell" else [REFS_DIR / n for n in ref_files(sb, s)]
            used = len(refs)
            try:
                _gen(out, full_prompt(sb, s), s["keyframe"]["seed"], model, "keyframes", s["id"], refs)
            except RuntimeError as e:
                # a 4xx that is not a quota error usually means the reference fields or sizes were rejected:
                # keep the film moving with a text-only keyframe, and say so (it is evidence for FAILURES.md)
                if refs and "HTTP 4" in str(e) and "HTTP 429" not in str(e):
                    print(f"    {s['id']}: reference photos rejected ({str(e)[:90]}); retrying text-only")
                    _gen(out, full_prompt(sb, s), s["keyframe"]["seed"], model, "keyframes", s["id"], [])
                    used = 0
                else:
                    raise
            mark(out, key)
            out.with_name(out.name + ".info.json").write_text(json.dumps(
                {"mode": be, "refs_requested": len(refs), "refs_used": used}))
            print(f"  keyframe {s['id']}: generated ({be}, {used}/{len(refs)} reference photos)")
        else:
            pending.append({"id": s["id"], "key": key, "prompt": full_prompt(sb, s),
                            "seed": s["keyframe"]["seed"], "refs": ref_files(sb, s)})
    if not pending:
        return
    job_dir = _write_bundle(pending)
    ids = ", ".join(p["id"] for p in pending)
    if os.environ.get("KAGGLE_AUTO") == "1" and not FAKE:
        if _auto_done:
            raise RuntimeError(f"Kaggle finished but these keyframes are still missing or stale: {ids}. "
                               f"Check the kernel log and record it in FAILURES.md.")
        from . import kaggle_run
        print(f"  {len(pending)} keyframe(s) via klein on Kaggle: {ids}")
        kaggle_run.run("klein", job_dir, env={"PROBE": "1"} if os.environ.get("KAGGLE_PROBE") == "1" else {})
        if os.environ.get("KAGGLE_PROBE") == "1":
            raise ManualStep("Probe finished. Look at outputs/probe/probe_single.jpg and probe_multi.jpg: "
                             "is it really the same person? Log it in EXPERIMENTS.md, unset KAGGLE_PROBE and rerun.")
        return run(sb, shot, force, _auto_done=True)
    raise ManualStep(
        f"{len(pending)} keyframe(s) need FLUX.2 klein on a GPU: {ids}\n"
        f"  Easiest: set KAGGLE_AUTO=1 in .env (needs the kaggle CLI and credentials) and rerun.\n"
        f"  Or by hand: 1. Upload {job_dir} as a PRIVATE Kaggle dataset.\n"
        f"  2. Run kaggle/klein_keyframes.py in a Kaggle GPU notebook (PROBE=1 first; see kaggle/KAGGLE.md).\n"
        f"  3. Download keyframes into {d}/ : the .jpg AND its .meta.json and .info.json files.\n"
        f"  4. Rerun the pipeline. Only the shots listed above were regenerated.\n"
        f"  Or draft now without a GPU: set keyframe.model to flux-2-klein-cf or flux-1-schnell.")


def refs(sb, options=4):
    """Painted character options via Cloudflare schnell (text-only), to settle a look before
    spending GPU time. Pick the best, refine the description in storyboard.json, log it."""
    consent_gate()
    d = OUT / "refs"
    d.mkdir(parents=True, exist_ok=True)
    for c in sb["characters"]:
        for i in range(options):
            out = d / f"{c['id']}_{i}.jpg"
            prompt = (f"character reference sheet, full body, front view, plain background, "
                      f"{c['description']}, {sb['style_block']}")
            key = digest(prompt, 900 + i, cf_model(), FAKE)
            if not is_fresh(out, key):
                _gen(out, prompt, 900 + i, cf_model(), "refs", c["id"])
                mark(out, key)
                print(f"  ref {c['id']} option {i}: generated")


def probe_cf(sb, shot):
    """One real call each with 0, 1 and all reference photos on klein@Cloudflare. Look at the pictures
    in outputs/probe/ and read any error text: it tells you the real field names and limits."""
    consent_gate()
    s = next(x for x in sb["shots"] if x["id"] == shot)
    paths = [REFS_DIR / n for n in ref_files(sb, s)]
    d = OUT / "probe"
    d.mkdir(parents=True, exist_ok=True)
    for name, rs in (("none", []), ("one", paths[:1]), ("all", paths)):
        if name != "none" and not rs:
            print(f"  probe {name}: skipped (no reference photos for {shot})")
            continue
        try:
            _gen(d / f"cf_{shot}_{name}.jpg", full_prompt(sb, s), s["keyframe"]["seed"], CF_KLEIN,
                 "probe_cf", shot, rs)
            print(f"  probe {name}: OK -> {d}/cf_{shot}_{name}.jpg  (is it the same person?)")
        except Exception as e:
            print(f"  probe {name}: FAILED: {str(e)[:300]}")


if __name__ == "__main__":
    from .common import load_storyboard
    if "--refs" in sys.argv:
        refs(load_storyboard())
    elif "--probe-cf" in sys.argv:
        probe_cf(load_storyboard(), sys.argv[sys.argv.index("--probe-cf") + 1])
    else:
        run(load_storyboard())
