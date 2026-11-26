"""Measured comparisons that become EXPERIMENTS.md entries. Everything is logged to runs.jsonl.
  python -m pipeline.bench tts --shot s02 --voices Kore,Puck,Charon --styles "warm and calm,"
  python -m pipeline.bench tts --text "<a line in another language>" --voices Kore   (language test)
  python -m pipeline.bench keyframes --shot s02 --models @cf/black-forest-labs/flux-1-schnell --seeds 3
Change one thing per comparison and keep the other settings fixed."""
import argparse
import os
import time

from . import qa
from .common import FAKE, OUT, digest, is_fresh, load_storyboard, log_run, mark
from .keyframes import _gen, full_prompt
from .narration import _fake_pcm, _gemini_pcm, _write_wav


def tts(sb, shot, voices, styles, text=None):
    s = next(x for x in sb["shots"] if x["id"] == shot)
    text = text or s["narration"]["text"]
    model = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
    d = OUT / "bench"
    d.mkdir(parents=True, exist_ok=True)
    rows = ["| voice | style | latency (s) | CER |", "|---|---|---|---|"]
    for v in voices:
        for st in styles:
            out = d / f"tts_{shot}_{v}_{digest(st, text)[:6]}.wav"
            key = digest(text, st, v, model, FAKE)
            t0 = time.time()
            if not is_fresh(out, key):
                pcm = _fake_pcm(text) if FAKE else _gemini_pcm(text, st, v, model)
                _write_wav(out, pcm)
                mark(out, key)
                lat = time.time() - t0
                log_run("bench_tts", "fake" if FAKE else model, lat, shot=shot,
                        params={"voice": v, "style": st, "chars": len(text)})
            else:
                lat = float("nan")
            c = qa.transcribe_cer(text, out, shot)["cer"]
            rows.append(f"| {v} | {st or '(none)'} | {lat:.1f} | {c} |")
    table = "\n".join(rows)
    (d / f"tts_{shot}.md").write_text(table, encoding="utf-8")
    print(table)


def keyframes(sb, shot, models, seeds):
    s = next(x for x in sb["shots"] if x["id"] == shot)
    d = OUT / "bench"
    d.mkdir(parents=True, exist_ok=True)
    prompt = full_prompt(sb, s)
    rows = ["| model | seed | latency (s) | prompt match | hands ok | style |", "|---|---|---|---|---|---|"]
    for m in models:
        for i in range(seeds):
            seed = s["keyframe"]["seed"] + i
            slug = m.split("/")[-1]
            out = d / f"kf_{shot}_{slug}_{seed}.jpg"
            key = digest(prompt, seed, m, FAKE)
            t0 = time.time()
            if not is_fresh(out, key):
                _gen(out, prompt, seed, m, "bench_keyframes", shot)
                mark(out, key)
            lat = time.time() - t0
            r = qa.score_keyframe(sb, s, out)
            rows.append(f"| {slug} | {seed} | {lat:.1f} | {r.get('matches_prompt')} | {r.get('hands_ok')} | {r.get('style_consistent')} |")
    table = "\n".join(rows)
    (d / f"kf_{shot}.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tts", "keyframes"])
    ap.add_argument("--shot", default="s02")
    ap.add_argument("--voices", default="Kore")
    ap.add_argument("--styles", default="")
    ap.add_argument("--text")
    ap.add_argument("--models", default="@cf/black-forest-labs/flux-1-schnell")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    sb = load_storyboard()
    if a.what == "tts":
        tts(sb, a.shot, a.voices.split(","), a.styles.split(","), a.text)
    else:
        keyframes(sb, a.shot, a.models.split(","), a.seeds)
