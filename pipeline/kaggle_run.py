"""Run a GPU job on Kaggle from code: upload the bundle as a PRIVATE dataset, push a GPU script kernel,
wait for it, download the results into outputs/. Uses the official `kaggle` CLI (`pip install kaggle`).
Credentials: ~/.kaggle/kaggle.json or the KAGGLE_USERNAME and KAGGLE_KEY environment variables
(in .env, git-ignored). Switch it on with KAGGLE_AUTO=1; without it the stages pause for a manual run.

UNTESTED against live Kaggle (the unit tests mock the CLI). Things that may differ on your account:
the status wording (we look for 'complete', 'error', 'cancel'), dataset processing time, and the
mount path of datasets (the scripts search /kaggle/input recursively to cope with that)."""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .common import FAKE, OUT, ROOT, RUNS, log_run

DIFFUSERS = "git+https://github.com/huggingface/diffusers"
JOBS = {
    "klein": {"slug": "heritage-klein-keyframes", "script": "klein_keyframes.py",
              "pip": [DIFFUSERS, "transformers", "accelerate", "sentencepiece"],
              "result_dir": "keyframes", "dest": "keyframes", "setup": []},
    "wan": {"slug": "heritage-wan-clips", "script": "wan_shots.py",
            "pip": [DIFFUSERS, "transformers", "accelerate"],
            "result_dir": "clips", "dest": "clips", "setup": []},
}
WAN_OFFICIAL_SETUP = [
    "git clone https://github.com/Wan-Video/Wan2.2 /kaggle/working/Wan2.2",
    "pip install -q -r /kaggle/working/Wan2.2/requirements.txt",
    "pip install -q -U huggingface_hub",
    "huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir /kaggle/working/Wan2.2-TI2V-5B",
]


def username():
    u = os.environ.get("KAGGLE_USERNAME")
    if u:
        return u
    p = Path.home() / ".kaggle" / "kaggle.json"
    if p.exists():
        try:
            return json.loads(p.read_text())["username"]
        except Exception:
            return None
    return None


def available():
    return shutil.which("kaggle") is not None and bool(username())


def _cli(*args, check=True):
    r = subprocess.run(["kaggle", *[str(a) for a in args]], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(str(a) for a in args[:2])} failed: {(r.stderr or r.stdout)[-400:]}")
    return r


def _push_dataset(user, slug, bundle):
    meta = {"title": slug.replace("-", " "), "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    (bundle / "dataset-metadata.json").write_text(json.dumps(meta))
    # new versions of an existing dataset; the first time it does not exist, so create it (private by default)
    r = _cli("datasets", "version", "-p", bundle, "-m", f"auto {time.strftime('%H:%M')}", "--dir-mode", "zip",
             check=False)
    if r.returncode != 0:
        _cli("datasets", "create", "-p", bundle, "--dir-mode", "zip")
    ref = f"{user}/{slug}"
    for _ in range(30):  # wait until Kaggle has processed the files
        if "ready" in (_cli("datasets", "status", ref, check=False).stdout or "").lower():
            return ref
        time.sleep(20)
    print("    dataset still not marked ready after 10 min; pushing the kernel anyway")
    return ref


def _push_kernel(user, slug, script_text, dataset_ref, work):
    d = work / "kernel"
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.py").write_text(script_text, encoding="utf-8")
    meta = {"id": f"{user}/{slug}", "title": slug.replace("-", " "), "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": True, "dataset_sources": [dataset_ref],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    _cli("kernels", "push", "-p", d)
    return f"{user}/{slug}"


def _wait(ref, timeout_min, poll=30):
    t0 = time.time()
    while True:
        out = (_cli("kernels", "status", ref).stdout or "").strip()
        low = out.lower()
        if "complete" in low:
            return
        if "error" in low or "cancel" in low or "fail" in low:
            raise RuntimeError(f"kernel {ref} ended badly: {out[-200:]}")
        if time.time() - t0 > timeout_min * 60:
            raise TimeoutError(f"kernel {ref} still running after {timeout_min} min: {out[-100:]}")
        print(f"    kaggle {ref}: {out[-70:]}", flush=True)
        time.sleep(poll)


def run(kind, bundle, env=None):
    """Upload `bundle`, run the GPU script for `kind` ('klein' or 'wan'), download results into outputs/."""
    if FAKE:
        raise RuntimeError("kaggle_run is not used in FAKE mode")
    cfg = JOBS[kind]
    user = username()
    if not user or not shutil.which("kaggle"):
        raise RuntimeError("KAGGLE_AUTO=1 needs the kaggle CLI (pip install kaggle) and credentials "
                           "(~/.kaggle/kaggle.json or KAGGLE_USERNAME and KAGGLE_KEY in .env)")
    env = dict(env or {})
    setup = list(cfg["setup"]) + (WAN_OFFICIAL_SETUP if kind == "wan" and env.get("WAN_BACKEND") == "official" else [])
    header = ("import os, subprocess, sys\n"
              + "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in env.items())
              + f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', *{cfg['pip']!r}], check=True)\n"
              + "".join(f"subprocess.run({c!r}, shell=True, check=True)\n" for c in setup))
    script = header + (ROOT / "kaggle" / cfg["script"]).read_text(encoding="utf-8")
    work = Path(tempfile.mkdtemp(prefix="kaggle_"))
    t0 = time.time()
    ok, err = True, None
    try:
        print(f"  kaggle: uploading {bundle.name} as a private dataset")
        ds = _push_dataset(user, cfg["slug"], Path(bundle))
        print("  kaggle: pushing GPU kernel (queue time varies)")
        ref = _push_kernel(user, cfg["slug"], script, ds, work)
        _wait(ref, int(os.environ.get("KAGGLE_TIMEOUT_MIN", "120")))
        res = work / "result"
        res.mkdir()
        _cli("kernels", "output", ref, "-p", res)
        src = res / cfg["result_dir"]
        dest = OUT / cfg["dest"]
        dest.mkdir(parents=True, exist_ok=True)
        n = 0
        if src.exists():
            for f in src.iterdir():
                if f.is_file():
                    shutil.copy(f, dest / f.name)
                    n += 1
        for f in res.glob("probe_*.jpg"):
            (OUT / "probe").mkdir(parents=True, exist_ok=True)
            shutil.copy(f, OUT / "probe" / f.name)
        rows = res / "runs_kaggle.jsonl"
        if rows.exists():  # per-shot latency and GPU minutes measured inside the kernel
            with open(RUNS, "a", encoding="utf-8") as out:
                out.write(rows.read_text(encoding="utf-8"))
        print(f"  kaggle: downloaded {n} file(s) into {dest}")
    except Exception as e:
        ok, err = False, str(e)[:300]
        raise
    finally:
        log_run("kaggle_orchestration", "kaggle-cli", time.time() - t0, ok=ok, error=err,
                params={"job": kind, "slug": cfg["slug"], "env": env},
                note="wall-clock including queue, model download and generation")
        shutil.rmtree(work, ignore_errors=True)
