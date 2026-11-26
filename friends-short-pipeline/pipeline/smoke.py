"""Smoke test: call each provider once, log latency to runs.jsonl. Run first: `make smoke`."""
import os
import time

from .common import log_run, require_env
from .keyframes import _flux
from .narration import _gemini_pcm


def check(name, fn):
    t0 = time.time()
    try:
        fn()
        log_run("smoke", name, time.time() - t0)
        print(f"  OK   {name} ({time.time() - t0:.1f}s)")
    except SystemExit as e:
        print(f"  SKIP {name}: {e}")
    except Exception as e:
        log_run("smoke", name, time.time() - t0, ok=False, error=str(e)[:300])
        print(f"  FAIL {name}: {str(e)[:200]}")


if __name__ == "__main__":
    model = os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-preview-tts")
    check("gemini_tts_amharic", lambda: _gemini_pcm("ሰላም ወዳጆቼ።", "Say warmly", "Kore", model))
    check("cloudflare_flux", lambda: _flux("a red cup on a table, gouache painting", 1,
                                           os.environ.get("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")))
    print("Kaggle and Colab cannot be smoke-tested from here: open a notebook and check the GPU.")
