"""Stage: narration. One wav per shot from Gemini TTS, cached by hash of its inputs.
Writes outputs/narration/sNN.wav and outputs/narration/timing.json (seconds per line)."""
import base64
import json
import math
import os
import struct
import time
import wave
from array import array

from .common import (FAKE, OUT, ROOT, LIST_PRICE_USD, digest, ffmpeg, file_digest, is_fresh,
                     log_run, mark, post_json, require_env)

RATE = 24000  # Gemini TTS returns 24 kHz, 16-bit mono PCM


def trim_tail(pcm, frame_ms=10, rel_db=-33.0, floor=30, gap_s=0.15, min_seg_s=0.25, pad_s=0.15):
    """Cut the junk Gemini TTS sometimes leaves after the last spoken word (a short crackle or hiss
    burst, often after a silent gap). Finds the speech segments by loudness, drops any short trailing
    segment that sits behind a gap, and ends the clip a little after the last real word.
    Idempotent: a clean clip comes back unchanged apart from the trailing pad."""
    a = array("h")
    a.frombytes(pcm[:len(pcm) // 2 * 2])
    n, fl = len(a), int(RATE * frame_ms / 1000)
    if n < fl * 4:
        return a.tobytes()
    nfr = n // fl
    rms = [math.sqrt(sum(x * x for x in a[i * fl:(i + 1) * fl]) / fl) for i in range(nfr)]
    thr = max(max(rms) * 10 ** (rel_db / 20), floor)
    gap_fr, min_fr = int(gap_s * 1000 / frame_ms), int(min_seg_s * 1000 / frame_ms)
    segs, start, last = [], None, None  # (start_frame, end_frame) of speech, small gaps merged
    for i, r in enumerate(rms):
        if r > thr:
            if start is None:
                start = i
            elif i - last > gap_fr:
                segs.append((start, last))
                start = i
            last = i
    if start is None:
        return a.tobytes()  # all silence, leave it alone
    segs.append((start, last))
    while len(segs) > 1 and segs[-1][1] - segs[-1][0] + 1 < min_fr:
        segs.pop()  # short burst behind a gap = artifact, not speech
    end = min(n, (segs[-1][1] + 1) * fl + int(pad_s * RATE))
    return a[:end].tobytes()


def _write_wav(path, pcm):
    pcm = trim_tail(pcm)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)


def wav_duration(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def _fake_pcm(text):
    secs = 0.55 * len(text.split()) + 0.5
    n = int(secs * RATE)
    return b"".join(struct.pack("<h", int(2500 * math.sin(2 * math.pi * 220 * i / RATE))) for i in range(n))


def _gemini_pcm(text, style, voice, model):
    # Gemini TTS reads any instruction text aloud, so by default only the transcript is sent and the
    # tone comes from the voice. Set TTS_STYLE=1 to prepend the style note anyway.
    prompt = f"{style}: {text}" if (style and os.environ.get("TTS_STYLE") == "1") else text
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    r = post_json(url, body, {"x-goog-api-key": require_env("GEMINI_API_KEY")})
    return base64.b64decode(r["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])


VOICE_DIR = ROOT / "voice"  # your own recordings: voice/s01.m4a, s02.wav ... (any ffmpeg-readable format)
VOICE_EXTS = ("wav", "m4a", "mp3", "ogg", "aac", "webm", "flac")


def find_recording(shot_id):
    for e in VOICE_EXTS:
        p = VOICE_DIR / f"{shot_id}.{e}"
        if p.exists():
            return p
    return None


def _import_recording(src, out):
    """Convert a phone recording to 24 kHz mono wav, trim silence at the edges, remove rumble,
    and bring each line to a similar loudness so the mix balance is a creative choice."""
    ffmpeg(["-i", src, "-af",
            "highpass=f=80,silenceremove=start_periods=1:start_threshold=-45dB:"
            "stop_periods=1:stop_threshold=-45dB:stop_duration=0.4,"
            "loudnorm=I=-18:TP=-2:LRA=7", "-ac", 1, "-ar", RATE, out])


def run(sb, shot=None, force=False):
    d = OUT / "narration"
    d.mkdir(parents=True, exist_ok=True)
    model = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
    voice = os.environ.get("GEMINI_TTS_VOICE", "Kore")
    timing = {}
    for s in sb["shots"]:
        n = s["narration"]
        out = d / f"{s['id']}.wav"
        rec = find_recording(s["id"])
        wanted = shot in (None, s["id"])
        if rec:  # a human recording always wins over TTS; cached by the recording's content hash
            key = digest("human", file_digest(rec))
            if wanted and (force or not is_fresh(out, key)):
                t0 = time.time()
                try:
                    _import_recording(rec, out)
                except Exception as e:
                    log_run("narration", "human-recording", time.time() - t0, shot=s["id"],
                            ok=False, error=str(e)[:300])
                    raise
                mark(out, key)
                log_run("narration", "human-recording", time.time() - t0, shot=s["id"],
                        params={"source": rec.name}, note="own voice, consent: self")
                print(f"  narration {s['id']}: own recording ({wav_duration(out):.1f}s)")
            else:
                print(f"  narration {s['id']}: own recording, cached")
            timing[s["id"]] = wav_duration(out)
            continue
        key = digest(n["text"], n.get("style", ""), voice, model, FAKE, "prompt-v3", os.environ.get("TTS_STYLE"))
        if wanted and (force or not is_fresh(out, key)):
            t0 = time.time()
            try:
                pcm = _fake_pcm(n["text"]) if FAKE else _gemini_pcm(n["text"], n.get("style", ""), voice, model)
            except Exception as e:
                log_run("narration", "fake" if FAKE else model, time.time() - t0, shot=s["id"],
                        ok=False, error=str(e)[:300])
                raise
            _write_wav(out, pcm)
            mark(out, key)
            log_run("narration", "fake" if FAKE else model, time.time() - t0, shot=s["id"],
                    params={"voice": voice, "chars": len(n["text"])},
                    list_price_usd=LIST_PRICE_USD["gemini_tts"])
            print(f"  narration {s['id']}: generated ({wav_duration(out):.1f}s)")
        else:
            print(f"  narration {s['id']}: cached")
        timing[s["id"]] = wav_duration(out) if out.exists() else None
    (d / "timing.json").write_text(json.dumps(timing, indent=2))
    words = sum(len(s["narration"]["text"].split()) for s in sb["shots"])
    total = sum(v for v in timing.values() if v)
    print(f"  total narration {total:.1f}s for {words} words")
