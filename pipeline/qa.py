"""Stage: qa. Automatic, logged checks that give you evidence for EXPERIMENTS.md and DESIGN.md:
  subtitles : Flash-Lite back-translates the Amharic line and scores it against subtitle_en
  keyframes : Flash vision rates each keyframe (prompt match, characters, hands, faces, garbled text)
  narration : Gemini transcribes the TTS audio; character error rate (CER) vs the script text
These are indicators, not truth. A native speaker's ear and your own eyes decide."""
import json
import re

from . import llm
from .common import FAKE, OUT, digest, file_digest, is_fresh, mark
from .keyframes import full_prompt


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _norm(t):
    return re.sub(r"[\s\W_]+", "", t, flags=re.UNICODE)


def cer(ref, hyp):
    r, h = _norm(ref), _norm(hyp)
    return round(lev(r, h) / max(len(r), 1), 3)


def check_subtitle(s):
    if FAKE:
        return {"fake": True, "match_score": 5, "back_translation": s["narration"]["subtitle_en"], "issues": []}
    p = (f"Amharic narration: {s['narration']['text']}\nEnglish subtitle: {s['narration']['subtitle_en']}\n"
         "Translate the Amharic faithfully into English, then compare with the subtitle. Return JSON: "
         '{"back_translation": str, "match_score": integer 1-5 (5 = same meaning), "issues": [str]}')
    return llm.parse_json(llm.generate("qa_subtitle", p, lite=True, json_mode=True, shot=s["id"]))


def score_keyframe(sb, s, path):
    if FAKE:
        return {"fake": True, "matches_prompt": 5, "style_consistent": 5, "hands_ok": True,
                "face_distortion": False, "garbled_text": False, "characters_visible": [], "notes": "fake"}
    p = (f"This is a keyframe for a short film. Intended content: {full_prompt(sb, s)}\n"
         "Rate it. Return JSON: "
         '{"matches_prompt": 1-5, "style_consistent": 1-5 (hand-painted gouache, warm amber and teal), '
         '"characters_visible": [str], "hands_ok": bool, "face_distortion": bool, '
         '"garbled_text": bool, "notes": str (one sentence)}')
    return llm.parse_json(llm.generate("qa_keyframe", p, json_mode=True, shot=s["id"],
                                       extra_parts=[llm.image_part(path)]))


def transcribe_cer(text, wav, shot=None):
    if FAKE:
        return {"fake": True, "transcript": text, "cer": 0.0}
    t = llm.generate("qa_narration", "Transcribe this Amharic speech exactly, in Ge'ez script. "
                     "Output only the transcript, no commentary.", json_mode=False, shot=shot,
                     extra_parts=[llm.audio_part(wav)], temperature=0.0)
    return {"transcript": t.strip(), "cer": cer(text, t)}


def _cached(path, key, fn, force):
    if not force and is_fresh(path, key):
        return json.loads(path.read_text(encoding="utf-8"))
    res = fn()
    path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    mark(path, key)
    return res


def run(sb, shot=None, force=False):
    d = OUT / "qa"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in sb["shots"]:
        if shot not in (None, s["id"]):
            continue
        n = s["narration"]
        sub = _cached(d / f"subtitle_{s['id']}.json", digest(n["text"], n["subtitle_en"], llm.model_name(True), FAKE),
                      lambda: check_subtitle(s), force)
        row = {"shot": s["id"], "subtitle": sub.get("match_score"), "kf": None, "hands": None, "cer": None}
        kf = OUT / "keyframes" / f"{s['id']}.jpg"
        if kf.exists():
            k = _cached(d / f"keyframe_{s['id']}.json", digest(file_digest(kf), full_prompt(sb, s), FAKE),
                        lambda: score_keyframe(sb, s, kf), force)
            row.update(kf=k.get("matches_prompt"), hands=k.get("hands_ok"))
        wav = OUT / "narration" / f"{s['id']}.wav"
        if wav.exists():
            t = _cached(d / f"narration_{s['id']}.json", digest(file_digest(wav), n["text"], FAKE),
                        lambda: transcribe_cer(n["text"], wav, s["id"]), force)
            row["cer"] = t.get("cer")
        rows.append(row)
    lines = ["| shot | subtitle match (1-5) | keyframe match (1-5) | hands ok | TTS CER |", "|---|---|---|---|---|"]
    lines += [f"| {r['shot']} | {r['subtitle']} | {r['kf']} | {r['hands']} | {r['cer']} |" for r in rows]
    (d / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join("  " + l for l in lines))
    print("  (indicators only: confirm by eye and by a native ear; paste notable findings into EXPERIMENTS.md)")
