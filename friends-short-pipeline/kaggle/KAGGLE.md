# Kaggle runbook (klein keyframes, then Wan clips)

## Automatic (recommended): no uploading or downloading by hand
`pip install kaggle`, create an API token in your Kaggle account settings, then put `KAGGLE_USERNAME`,
`KAGGLE_KEY` and `KAGGLE_AUTO=1` in `.env` (never commit it). `python -m pipeline.run keyframes` then uploads
the bundle as a private dataset, pushes a GPU script, waits, and downloads the results by itself. Set
`KAGGLE_PROBE=1` for the first run to test reference photos only. The manual steps below are the fallback.
Waiting time includes Kaggle's queue and model download (minutes to an hour): run it in a second terminal
and keep working. The scripts are untested on live Kaggle; a failure is an entry for FAILURES.md.

Both scripts are untested drafts. Their first run is an experiment: log what happens in
FAILURES.md (errors, out-of-memory, black frames) and EXPERIMENTS.md (what worked).

## One-time
1. Kaggle account with phone verification (this also unlocks Internet and GPUs in notebooks).
2. New notebook, Settings: Accelerator = GPU T4 (a single T4 is enough; the pipelines do not span two), Internet = On.
3. Put your reference photos in `refs_private/` on your computer (git-ignored) and list them in
   `storyboard.json`: `characters[].reference_photos` and `places[].photos`.

## Keyframes (FLUX.2 klein 4B)
1. `python -m pipeline.run keyframes`. It writes `outputs/klein_job/` and pauses (exit code 2).
2. Upload `outputs/klein_job` as a **private** dataset and attach it to the notebook.
3. Cell 1: `!pip install -q -U git+https://github.com/huggingface/diffusers transformers accelerate sentencepiece`
4. Cell 2: paste `kaggle/klein_keyframes.py` with `PROBE=1` (`%env PROBE=1`). Look at `probe_single.jpg` and `probe_multi.jpg`.
   Is it the same person? Log the answer as an experiment. If reference photos are ignored, use painted keyframes for those shots.
5. Run it again without PROBE. Download `/kaggle/working/keyframes/*` (jpg, .meta.json, .info.json) into `outputs/keyframes/`.
6. Rerun `python -m pipeline.run keyframes`: it now reports everything cached. Run `make qa` to check hands, faces and prompt match.

## Wan clips
1. `python -m pipeline.run shots` writes `outputs/wan_job/` with only the shots that need a clip.
2. Upload it as a dataset, paste `kaggle/wan_shots.py`, follow its docstring for the setup cell and backend.
3. Download `/kaggle/working/clips/*` (mp4 and .meta.json) into `outputs/clips/`.
4. Anything missing or stale falls back to Ken Burns at assembly. Rerun `make film`.

## Afterwards
`cat runs_kaggle.jsonl >> runs.jsonl` (download it from `/kaggle/working/`), then `make costs` for COSTS.md.
Weekly GPU quota is limited and sessions time out: batch the jobs, draft small, and keep a 3-attempt
limit per shot before accepting Ken Burns.
