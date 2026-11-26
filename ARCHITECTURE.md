# ARCHITECTURE.md

## Shape

```
brief.md ──script──▶ storyboard.draft.json ─(human review)─▶ storyboard.json ◀── schema/
                                                                  │  (the contract)
        ┌──────────┬────────────┬───────────┬──────────┬──────────┘
     narration  keyframes      shots       music      qa
     (TTS)      (FLUX)     (Wan/KenBurns)  (ACE-Step) (checks)
        └──────────┴────────────┴───────────┴──────────┘
                              assemble (FFmpeg) ──▶ film_9x16.mp4, film_16x9.mp4
every model call ──▶ runs.jsonl
```

## Contracts

- **Input of every stage:** `storyboard.json`, validated against `schema/storyboard.schema.json` and
  extra rules (shot characters must exist; every character needs a `consent_ref`) before anything runs.
- **Outputs** are files under `outputs/<stage>/` named by shot id (`s01.wav`, `s01.jpg`, `s01.mp4`).
  Stages communicate only through the storyboard and these files, never through shared memory.
- Prompts, seeds, motion, camera and narration text live in the storyboard, not in code, so a run is
  reproducible and explainable.

## Caching

Each output has a `.meta.json` next to it holding a key = hash of the inputs that produced it:
narration: text, style, voice, model; keyframe: full prompt (shot + character descriptions + style
block), seed, model; assembly segment: content hash of the source clip or image, duration, aspect,
camera. A stage regenerates an output only when its key changes (or `--force`). So changing one
narration line re-calls TTS for that one shot, then re-cuts only the segments whose duration or
source changed. `tests/test_pipeline.py` checks that a second run makes zero new model calls.

## Human-in-the-loop GPU stages

Keyframes (klein) and moving shots (Wan) need a GPU. Three ways to run them, chosen by `meta.keyframe_model`
in the storyboard, or per shot with `keyframe.model`: `flux-2-klein-cf` (one API call per shot on Cloudflare, fully automatic),
`flux-2-klein` with `KAGGLE_AUTO=1` (`pipeline/kaggle_run.py` drives the Kaggle CLI: private dataset, GPU
script kernel, status polling, download), or `flux-2-klein` by hand (the stage pauses). Wan clips use the same
Kaggle automation and a failed job falls back to Ken Burns, so the film never waits on a GPU.
Manual route in detail: each GPU stage writes a bundle and pauses.
Each stage compares cache keys, writes a bundle (`outputs/klein_job/`, `outputs/wan_job/`) containing
only stale shots, and raises `ManualStep`; the runner prints the instructions and exits with code 2.
The Kaggle scripts stamp each result with a `.meta.json` holding the same key, so after you copy the
results back the next run sees them as fresh. Clips and keyframes also carry the key of their inputs:
a Wan clip whose keyframe changed is ignored and Ken Burns covers the shot. `.info.json` records which
reference mode klein actually used, and the stage warns if reference photos were ignored.

## Failure handling

- **Retries:** `common.post_json` retries 429/5xx and network errors with exponential backoff (2, 4, 8, 16 s). API keys travel in headers, never in URLs or logs.
- **Every failure is logged** with `ok: false` and a truncated error, then raised, so a stage never half-succeeds silently.
- **Quota or GPU failure:** each shot has a `motion.fallback`. A shot without a Wan clip is cut as a Ken Burns pan/zoom over its keyframe, so a finished film never depends on the GPU queue.
- **Kaggle sessions time out:** `kaggle/wan_shots.py` saves each clip as it finishes and skips existing ones.
- **Consent gate:** image generation refuses to run while the consent rows in ETHICS.md contain TODO.
- **Validation retry:** `pipeline/script.py` feeds schema errors back to the model for up to 3 attempts, and never overwrites the contract.

## Decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Square 1024 keyframes, centre-cropped to 9:16 and 16:9 | One generation serves both exports; subjects are composed in the centre | Wide crops lose edges; 640 px Wan drafts are soft when upscaled |
| Image-to-video, motion prompts only | The image already holds the subject; far more consistent than text-to-video | Needs a good keyframe first |
| Ken Burns as a first-class fallback | A film must ship even if the GPU does not | Less motion |
| Subtitles and end card via the same libass path | One mechanism, no font/Remotion dependency | Plain styling (Remotion left as an upgrade) |
| `FAKE=1` mode | Test plumbing, cache and assembly without keys or quota | Proves nothing about model quality |
| QA with LLM judges | Cheap, logged indicators for experiments | Judges can be wrong, especially for Amharic; a native listener has the final say |
| FLUX schnell is text-only | Free and fast | No reference-image conditioning, so consistency comes from repeating the character description and style block; klein (which can take reference images) is the planned comparison |

## Models and why each

Gemini Flash (script), Flash-Lite (bulk: subtitle checks), Gemini TTS (130+ languages, Amharic, free),
Gemini audio understanding (round-trip transcription to measure TTS intelligibility), FLUX.1 schnell
or FLUX.2 klein (fast keyframes), Wan 2.2 TI2V-5B (open image-to-video; HunyuanVideo 1.5 is the
alternative if Wan fails on a shot), ACE-Step 1.5 (open music, candidates by seed), FFmpeg (deterministic assembly).
