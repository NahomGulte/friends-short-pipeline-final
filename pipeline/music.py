"""Stage: music. ACE-Step 1.5 runs on Kaggle/Colab, so this stage does not call a model.
It prints the caption, tempo and key from storyboard.json to paste into ACE-Step, and
uses outputs/music/chosen.(mp3|wav|flac|m4a) if you have placed one there. If not, it
makes a quiet placeholder pad so the rest of the pipeline can run.

Choose a candidate:  python -m pipeline.music --choose path/to/candidate_2.mp3"""
import shutil
import sys

from .common import OUT, ffmpeg, load_storyboard

EXTS = ("mp3", "wav", "flac", "m4a", "ogg", "aac", "opus")


def find_chosen():
    for e in EXTS:
        p = OUT / "music" / f"chosen.{e}"
        if p.exists():
            return p
    # fall back to any audio file dropped in outputs/music (e.g. candidate_2.mp3)
    d = OUT / "music"
    for p in sorted(d.glob("*")) if d.exists() else []:
        if p.suffix.lstrip(".").lower() in EXTS and p.stem != "placeholder" and p.stat().st_size > 1000:
            return p
    return None


def run(sb, shot=None, force=False):
    m = sb["music"]
    d = OUT / "music"
    d.mkdir(parents=True, exist_ok=True)
    import json
    (d / "music_job.json").write_text(json.dumps({
        "caption": m["caption"], "bpm": m["bpm"], "key": m["key"], "duration_s": m["duration_s"],
        "instrumental": m["instrumental"], "lyrics": "[Instrumental]",
        "seeds": [11, 22, 33, 44, 55, 66, 77, 88][:m["candidates"]]}, indent=2))
    print(f"  music_job.json written: use it in kaggle/ACE_STEP.md")
    print(f"  ACE-Step settings: caption={m['caption']!r}")
    print(f"  bpm={m['bpm']} key={m['key']} duration={m['duration_s']}s instrumental={m['instrumental']}"
          f" candidates={m['candidates']}")
    pad = d / "placeholder.wav"
    cur = d / "chosen.wav"
    if cur.exists() and pad.exists() and cur.read_bytes() == pad.read_bytes():
        cur.unlink()  # an old generated placeholder: rebuild it
    if find_chosen():
        print(f"  using {find_chosen().name}")
        return
    _synth_score(pad, m["bpm"], m["duration_s"])
    shutil.copy(pad, d / "chosen.wav")
    print("  no chosen track: generated a built-in acoustic-style score (replace with your ACE-Step pick)")


# G - D - Em - C, plucked arpeggios over a soft pad. Pure standard library, ~10 s to render.
_CHORDS = [[98.0, 246.94, 293.66, 392.0], [146.83, 220.0, 293.66, 369.99],
           [82.41, 246.94, 329.63, 392.0], [130.81, 261.63, 329.63, 392.0]]
_PATTERN = [0, 1, 2, 3, 2, 1, 3, 2]


def _synth_score(path, bpm, seconds, rate=24000):
    import math
    import wave
    from array import array
    beat = 60.0 / bpm
    bar = 4 * beat
    bars = max(int(seconds / bar), 4)
    n = int((bars * bar + 3) * rate)  # + ring-out
    buf = [0.0] * n
    cache = {}

    def pluck(f):
        if f not in cache:
            L = int(1.6 * rate)
            cache[f] = [sum(math.sin(2 * math.pi * k * f * i / rate) * math.exp(-i / rate * (2.2 + 3.0 * k)) / k
                            for k in (1, 2, 3)) * min(i / 300, 1) * min((L - i) / 2000, 1) for i in range(L)]
        return cache[f]

    for b in range(bars):
        ch = _CHORDS[b % 4]
        t0 = b * bar
        amp = 0.5 + 0.5 * math.sin(math.pi * min(b / (bars - 1), 1))  # swell in the middle, soft at the ends
        for e in range(8):
            f = ch[_PATTERN[e]]
            w = pluck(f)
            off = int((t0 + e * beat / 2) * rate)
            g = (0.30 if e == 0 else 0.20) * (0.6 + 0.4 * amp) * (1.15 if e % 2 == 0 else 0.9)
            for i, v in enumerate(w):
                if off + i < n:
                    buf[off + i] += v * g
        for f in ch[1:]:  # pad
            L = int((bar + 1.0) * rate)
            off = int(t0 * rate)
            for i in range(L):
                if off + i < n:
                    env = min(i / (0.8 * rate), 1) * min((L - i) / (1.0 * rate), 1)
                    buf[off + i] += 0.035 * amp * env * math.sin(2 * math.pi * f / 2 * i / rate)
    peak = max(abs(x) for x in buf) or 1
    fade = int(2.5 * rate)
    out = array("h")
    for i, x in enumerate(buf):
        g = min(1, (n - i) / fade)
        out.append(int(x / peak * 0.8 * 32767 * g))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(out.tobytes())


if __name__ == "__main__":
    if "--choose" in sys.argv:
        src = sys.argv[sys.argv.index("--choose") + 1]
        (OUT / "music").mkdir(parents=True, exist_ok=True)
        for e in EXTS:
            (OUT / "music" / f"chosen.{e}").unlink(missing_ok=True)
        ext = src.rsplit(".", 1)[-1]
        shutil.copy(src, OUT / "music" / f"chosen.{ext}")
        print("chosen track set. Write down why in EXPERIMENTS.md.")
    else:
        run(load_storyboard())
