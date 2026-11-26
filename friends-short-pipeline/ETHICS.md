# ETHICS.md

## Consent record (completed before any generation of likeness)

| id | Person | What they agreed to | How | Date | Evidence |
|----|--------|---------------------|-----|------|----------|
| self | Me | Being depicted and voiced | I am the author | 2026-11-25 | n/a |
| consent-001 | Friend A (Joo) | An AI-generated stylised film about our friendship, possibly showing a stylised version of them, posted publicly | WhatsApp text message | 25/11/2026| Screenshot kept privately, message wording quoted below |
| consent-002 | Friend B (Eyoba) | Same as above | WhatsApp text message |24/11/2026| Screenshot kept privately, message wording quoted below |

**Message wording (paste what was asked and what they replied):** _TODO_

Notes:
- No real face or voice is cloned. Characters are stylised paintings. Narration uses a stock Gemini TTS voice, not anyone's real voice.
- The words in the narration were shown to both friends and they agreed to them: _TODO confirm_.
- Screenshots contain private chats, so they are not committed to the repository. Only the wording and dates are recorded here.

## Licences (fill as models are chosen)

| Model | Use | Licence | Output terms |
|-------|-----|---------|--------------|
| Gemini TTS | Narration | Google API terms | _check_ |
| FLUX.1 schnell / FLUX.2 klein 4B | Keyframes | Apache 2.0 (check which) | _check_ |
| Wan 2.2 TI2V-5B | Moving shots | Apache 2.0 | permissive |
| ACE-Step 1.5 | Score | MIT | commercial use allowed |
| FFmpeg | Assembly | LGPL/GPL (build dependent) | n/a |

## Labelling plan
- AI end card on both exports.
- Platform AI-disclosure switch on at posting.
- SynthID / C2PA metadata left intact where present.

## Privacy
Friends' full names and private details are kept out of prompts sent to free endpoints.
