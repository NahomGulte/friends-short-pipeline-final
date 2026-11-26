# FAILURES.md

Record real blockers as they happen (quota, memory, consistency, language, API changes), what you
tried, and what worked. Add with:
`python -m pipeline.note fail --what ... --tried ... --fix ...`
Notes you jot while working go to `notes.log` first; turn the important ones into entries here.
Do not invent failures. An empty log is better than a made-up one. A model that handles Amharic
badly is a valid entry, with the evidence (CER table, listener comment).

Likely trouble spots to watch for: Gemini TTS model id or quota; Cloudflare daily allowance and
whether `seed` is accepted; Kaggle phone verification, session timeouts and T4 memory with Wan;
fp16 on T4 giving black or NaN frames; identity drift between keyframes; TTS pronunciation of names.

## Log


## FAIL-01:  i kept encountering the api key  expiry or limit reach but
- When: 2026-11-25 15:55
- What I tried:  i  tried to create a new project and created a new key then save those keys in an env variable file for the code to access
- What fixed or worked around it:  the key limit reach and i was able to continue running
