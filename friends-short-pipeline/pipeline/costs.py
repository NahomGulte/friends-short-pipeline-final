"""Summarise runs.jsonl per stage as a markdown table to paste into COSTS.md.
Kaggle runs: append outputs from runs_kaggle.jsonl to runs.jsonl first (cat >> runs.jsonl)."""
import json
from collections import defaultdict

from .common import RUNS

rows = [json.loads(l) for l in open(RUNS, encoding="utf-8") if l.strip()]
agg = defaultdict(lambda: {"calls": 0, "fail": 0, "lat": 0.0, "gpu": 0.0, "list": 0.0})
for r in rows:
    a = agg[r["stage"]]
    a["calls"] += 1
    a["fail"] += 0 if r.get("ok", True) else 1
    a["lat"] += r.get("latency_s") or 0
    a["gpu"] += r.get("gpu_minutes") or 0
    a["list"] += r.get("list_price_usd") or 0
print("| stage | calls | failed | avg latency (s) | GPU minutes | list-price USD |")
print("|---|---|---|---|---|---|")
for st, a in agg.items():
    print(f"| {st} | {a['calls']} | {a['fail']} | {a['lat'] / a['calls']:.1f} | {a['gpu']:.1f} | {a['list']:.2f} |")
