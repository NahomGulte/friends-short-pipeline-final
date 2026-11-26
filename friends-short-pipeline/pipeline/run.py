"""Runner. Usage:
  python -m pipeline.run narration radio          # radio cut
  python -m pipeline.run narration keyframes shots music assemble
  python -m pipeline.run keyframes --shot s03     # regenerate only one shot (cache does the rest)
Flags: --shot sNN  limit to one shot   --force  ignore the cache"""
import argparse
import importlib

from .common import FAKE, ManualStep, load_storyboard

ORDER = ["narration", "keyframes", "shots", "music", "assemble"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="*", default=ORDER)
    ap.add_argument("--shot")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sb = load_storyboard()
    print(f"storyboard valid: {len(sb['shots'])} shots" + (" [FAKE mode]" if FAKE else ""))
    for st in a.stages:
        print(f"== {st}")
        try:
            if st == "radio":
                importlib.import_module("pipeline.assemble").run(sb, radio=True)
            else:
                importlib.import_module(f"pipeline.{st}").run(sb, shot=a.shot, force=a.force)
        except ManualStep as e:
            print(f"\nPAUSED at '{st}': a GPU step is needed.\n{e}")
            raise SystemExit(2)


if __name__ == "__main__":
    main()
