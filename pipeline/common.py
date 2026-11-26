"""Shared helpers: env loading, storyboard validation, hash-based caching,
run logging (runs.jsonl) and HTTP with retries. Standard library + jsonschema only."""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_env():
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

# FAKE=1 runs the whole pipeline offline with synthetic media in outputs_fake/.
FAKE = os.environ.get("FAKE") == "1"
OUT = ROOT / ("outputs_fake" if FAKE else "outputs")
RUNS = ROOT / ("runs_fake.jsonl" if FAKE else "runs.jsonl")

# List-price equivalents in USD per call. Fill from each provider's pricing page
# and note the date in COSTS.md. Zero means "not filled in yet", not "free".
LIST_PRICE_USD = {"gemini_tts": 0.0, "flux_schnell": 0.0}


class ManualStep(Exception):
    """A stage that needs a human-run GPU job (Kaggle). The runner prints the message and stops."""


# ---------- storyboard ----------
def load_storyboard():
    import jsonschema

    sb = json.loads((ROOT / "storyboard.json").read_text(encoding="utf-8"))
    schema = json.loads((ROOT / "schema" / "storyboard.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(sb, schema)
    ids = {c["id"] for c in sb["characters"]}
    for s in sb["shots"]:
        unknown = set(s.get("characters", [])) - ids
        if unknown:
            raise ValueError(f"{s['id']}: unknown characters {unknown}")
    return sb


def consent_gate():
    """Stop before generating likeness if consent rows in ETHICS.md still contain TODOs."""
    p = ROOT / "ETHICS.md"
    if not p.exists():
        sys.exit("ETHICS.md missing. Record consent before generating anything of a real person.")
    bad = [l for l in p.read_text(encoding="utf-8").splitlines()
           if l.startswith("| consent-") and "TODO" in l]
    if bad and not FAKE and os.environ.get("SKIP_CONSENT_GATE") != "1":
        sys.exit("ETHICS.md consent rows still contain TODO. Fill in dates and evidence first.")


# ---------- caching ----------
def digest(*parts):
    raw = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _meta(out):
    return out.with_name(out.name + ".meta.json")


def is_fresh(out, key):
    m = _meta(out)
    if not (out.exists() and m.exists()):
        return False
    return json.loads(m.read_text()).get("key") == key


def mark(out, key):
    _meta(out).write_text(json.dumps({"key": key}))


# ---------- logging ----------
def log_run(stage, model, latency_s, shot=None, params=None, seed=None, ok=True,
            error=None, cost_usd=0.0, list_price_usd=0.0, gpu_minutes=None, note=None):
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stage": stage, "shot": shot, "model": model, "params": params or {},
        "seed": seed, "latency_s": round(latency_s, 3), "ok": ok, "error": error,
        "cost_usd": cost_usd, "list_price_usd": list_price_usd,
        "gpu_minutes": gpu_minutes, "note": note, "fake": FAKE,
    }
    with open(RUNS, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------- http with retries ----------
def post_json(url, body, headers, timeout=180, retries=4):
    data = json.dumps(body).encode("utf-8")
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data,
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"HTTP {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries:
                time.sleep(2 ** attempt * 2)
                continue
            raise


def multipart_body(fields, files):
    """fields: {name: str}; files: {name: (filename, bytes, mime)} -> (body bytes, content-type)."""
    boundary = "----heritage" + hashlib.sha256(repr(sorted(fields)).encode()).hexdigest()[:16]
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, (fn, data, mime) in files.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\n'
                     f'Content-Type: {mime}\r\n\r\n'.encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def post_multipart(url, fields, files, headers, timeout=240, retries=4):
    body, ctype = multipart_body(fields, files)
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype, **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"HTTP {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries:
                time.sleep(2 ** attempt * 2)
                continue
            raise


def require_env(name):
    v = os.environ.get(name)
    if not v:
        sys.exit(f"Missing {name}. Copy .env.example to .env and fill it in.")
    return v


# ---------- ffmpeg ----------
def ffmpeg(args):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + [str(a) for a in args]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + r.stderr[-800:])


def probe_duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    return float(r.stdout.strip())
