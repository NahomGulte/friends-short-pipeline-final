"""Append evidence as you work, so the documents write themselves.
  python -m pipeline.note log "tried 480p, s03 came out black"            -> notes.log
  python -m pipeline.note exp --title T --hypothesis H --change C --result R --decision D
  python -m pipeline.note fail --what W --tried T --fix F
Experiments go to EXPERIMENTS.md as EXP-NN, failures to FAILURES.md as FAIL-NN."""
import argparse
import time

from .common import ROOT


def _count(path, prefix):
    return sum(1 for l in path.read_text(encoding="utf-8").splitlines() if l.startswith(prefix)) if path.exists() else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="kind", required=True)
    sub.add_parser("log").add_argument("text")
    e = sub.add_parser("exp")
    for f in ("title", "hypothesis", "change", "result", "decision"):
        e.add_argument(f"--{f}", required=True)
    e.add_argument("--runs", default="see runs.jsonl (filter by stage/shot/seed)")
    f = sub.add_parser("fail")
    for k in ("what", "tried", "fix"):
        f.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    ts = time.strftime("%Y-%m-%d %H:%M")
    if a.kind == "log":
        with open(ROOT / "notes.log", "a", encoding="utf-8") as fh:
            fh.write(f"{ts}  {a.text}\n")
    elif a.kind == "exp":
        p = ROOT / "EXPERIMENTS.md"
        n = _count(p, "## EXP-") + 1
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(f"\n## EXP-{n:02}: {a.title}\n- When: {ts}\n- Hypothesis: {a.hypothesis}\n- Change (one thing): {a.change}\n"
                     f"- Result: {a.result}\n- Decision and why: {a.decision}\n- Evidence: {a.runs}\n")
        print(f"EXP-{n:02} recorded")
    else:
        p = ROOT / "FAILURES.md"
        n = _count(p, "## FAIL-") + 1
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(f"\n## FAIL-{n:02}: {a.what}\n- When: {ts}\n- What I tried: {a.tried}\n- What fixed or worked around it: {a.fix}\n")
        print(f"FAIL-{n:02} recorded")


if __name__ == "__main__":
    main()
