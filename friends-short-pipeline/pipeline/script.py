"""Stage 0: script. Gemini drafts storyboard.draft.json from brief.md, validated against the
schema; on a validation error the error is fed back and the call is retried (max 3 attempts).
It never overwrites storyboard.json: you review the draft, edit by hand, then copy it over.
Usage: python -m pipeline.script   (reads brief.md)"""
import json
import shutil
import sys

import jsonschema

from . import llm
from .common import FAKE, ROOT

SYSTEM = ("You are a storyboard writer for a 60-90 second short film. You output only JSON that "
          "validates against the given JSON Schema. One idea and one gentle movement per shot. "
          "Narration is short spoken sentences in the target language, roughly 2 words per second. "
          "Never put words or lettering inside images. Describe characters by 2-3 items, not faces. "
          "Style: describe qualities (warm, grainy, hand-painted), never living artists.")


def run(sb=None, shot=None, force=False):
    brief = (ROOT / "brief.md").read_text(encoding="utf-8") if (ROOT / "brief.md").exists() else ""
    if not brief:
        sys.exit("Write brief.md first: story notes, audience, characters, inside joke, language.")
    out = ROOT / "storyboard.draft.json"
    if FAKE:
        shutil.copy(ROOT / "storyboard.json", out)
        print("  [fake] copied storyboard.json to storyboard.draft.json")
        return
    schema = json.loads((ROOT / "schema" / "storyboard.schema.json").read_text(encoding="utf-8"))
    prompt = f"BRIEF:\n{brief}\n\nJSON SCHEMA:\n{json.dumps(schema)}\n\nReturn the storyboard JSON."
    err = ""
    for attempt in range(1, 4):
        text = llm.generate("script", prompt + (f"\n\nYour previous answer was invalid: {err}\nFix it." if err else ""),
                            json_mode=True, system=SYSTEM, temperature=0.7)
        try:
            draft = llm.parse_json(text)
            jsonschema.validate(draft, schema)
            out.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  draft valid after {attempt} attempt(s): {out.name}. Review every field by hand.")
            return
        except (ValueError, jsonschema.ValidationError) as e:
            err = str(e)[:400]
            print(f"  attempt {attempt} invalid: {err[:120]}")
    sys.exit("Could not get a valid draft in 3 attempts. Log it in FAILURES.md.")


if __name__ == "__main__":
    run()
