# COSTS.md

Free tiers change often. Record what you actually found on the date you checked.

## Free-tier limits found (fill in)

| Service | Limit seen | Date checked | Where |
|---|---|---|---|
| Gemini API (text, TTS) | _TODO_ | _TODO_ | AI Studio |
| Cloudflare Workers AI | _TODO neurons/day_ | _TODO_ | dashboard |
| Kaggle GPU | _TODO hours/week_ | _TODO_ | account page |

## Measured per stage

Generate with `make costs` after your runs (append Kaggle's `runs_kaggle.jsonl` to `runs.jsonl` first:
`cat runs_kaggle.jsonl >> runs.jsonl`). Paste the table here.

_TODO: paste `make costs` output_

## List-price equivalent

Fill `LIST_PRICE_USD` in `pipeline/common.py` from each provider's pricing page (note the date and
URL here), rerun `make costs`. Where there is a paid frontier equivalent (Omni Flash, Nano Banana,
Lyria 3.5) and you have access, add its latency and cost for the same shot as a comparison row.

_TODO: pricing sources and dates_
