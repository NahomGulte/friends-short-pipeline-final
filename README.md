# Pick Up Where We Left Off: an AI-made short, and the pipeline that makes it

A 70-second film about three college friends, narrated in Amharic with English subtitles, with an
original score. The film is the output. The pipeline is the product: `storyboard.json` is the
contract, and every stage reads it and writes its own output on runs.jsonl.

## One command

```bash
git clone <this repo> && cd <this repo>
pip install -r requirements.txt          # jsonschema only; needs ffmpeg and python3.10+
make film                                # narration, keyframes, shots, music, assemble
```
Outputs: `outputs/film_9x16.mp4`, `outputs/film_16x9.mp4`, every intermediate file, and `runs.jsonl`.

No keys yet? `make fake` runs the whole pipeline offline with synthetic media in `outputs_fake/`.
It proves the plumbing, the cache and the assembly, but not the models.

## Stages

| Stage | Command | Model / tool | Where it runs |
|---|---|---|---|
| script (optional) | `make script` | Gemini Flash drafts `storyboard.draft.json` from `brief.md`, validated and retried | API |
| narration | `python -m pipeline.run narration` | Gemini TTS, one wav per shot | API |
| radio cut | `make radio` | narration over placeholder music on black (first user test) | FFmpeg |
| keyframes | `python -m pipeline.run keyframes` + `kaggle/klein_keyframes.py` | FLUX.2 klein 4B on Kaggle, optionally conditioned on real reference photos; FLUX.1 schnell via Cloudflare as a per-shot draft | Kaggle GPU / API |
| shots | `python -m pipeline.run shots` + `kaggle/wan_shots.py` | Wan 2.2 TI2V-5B image-to-video, Ken Burns fallback | Kaggle GPU / FFmpeg |

GPU stages pause the run (exit code 2) and tell you what to upload and download; see `kaggle/KAGGLE.md`.
Only stale shots go into each job bundle, so changing one prompt regenerates one shot.
| music | `python -m pipeline.run music` + `kaggle/ACE_STEP.md` | ACE-Step 1.5, 3 candidates, one chosen | Kaggle GPU |
| qa | `make qa` | Flash-Lite back-translation, Flash vision check, TTS round-trip CER | API |
| assemble | `python -m pipeline.run assemble` | FFmpeg: cut to voice, duck, subtitles, -14 LUFS, end card, 2 ratios | local |

Change one keyframe prompt or one narration line in `storyboard.json`, rerun `make film`, and only
that shot regenerates (see ARCHITECTURE.md, "Caching"). Add `--shot s03` to limit work, `--force` to ignore the cache.

## Working order (approval step between stages)

1. `make smoke` (keys work) then `make radio`, test with 3+ people, record in DESIGN.md.
2. `make refs`, pick the look, then `python -m pipeline.run keyframes`, then `make qa`.
3. `python -m pipeline.run shots`, upload `outputs/kaggle_job` to Kaggle, run `kaggle/wan_shots.py`,
   download clips into `outputs/clips/`. Any shot without a clip uses Ken Burns.
4. Music per `kaggle/ACE_STEP.md`, then `make film`, second user test.
5. Record as you go: `python -m pipeline.note exp|fail|log ...`; `make costs` for COSTS.md.

## Evidence map (where a reviewer finds what)

| Claim | Where |
|---|---|
| Validated contract | `schema/storyboard.schema.json`, `pipeline/common.py::load_storyboard`, `tests/` |
| Retries and caching | `common.post_json`, `common.is_fresh`, ARCHITECTURE.md, `tests/test_pipeline.py` |
| Every call logged | `runs.jsonl` (model, params, seed, latency, ok/error, cost, list price, GPU minutes) |
| No secrets | `.env` git-ignored, `.env.example`, test scans the repo for key patterns |
| Audience and tests | DESIGN.md |
| Experiments, failures | EXPERIMENTS.md, FAILURES.md |
| Measurements | COSTS.md, `make costs` |
| Consent, licences, labelling | ETHICS.md |

## Honest status

Written and tested offline (fake mode, unit tests): validation, caching, logging, retries, assembly,
both exports, loudness. Written but **not yet tested against the live APIs or GPUs**: Gemini TTS,
Cloudflare FLUX, the Kaggle Wan script, ACE-Step. Model ids are configurable in `.env` because free
tiers and names change; wherever a default fails, the fix goes in FAILURES.md.

## Licences and labelling
See ETHICS.md. The film carries an AI end card, an AI disclosure on posting, and file metadata noting it is AI-generated.
