# Making the score with ACE-Step 1.5 (Kaggle or Colab)

I could not check ACE-Step's exact command line from here, so follow its own README for the
install and run commands: https://github.com/ACE-Step/ACE-Step-1.5 (report: arXiv 2602.00744).

1. Run `make fake` or `python -m pipeline.run music` locally. It writes `outputs/music_job.json`
   with the caption, tempo, key, duration, `[Instrumental]` lyrics and one seed per candidate.
2. In a Kaggle or Colab GPU notebook, install ACE-Step per its README and generate **3 candidates**
   (one per seed) with those settings. Put tempo and key in the metadata fields, not in the caption.
3. Download the candidates and listen **under the narration at low volume** (radio cut first).
4. Pick one: `python -m pipeline.music --choose path/to/candidate_2.mp3`
5. Record why in EXPERIMENTS.md:
   `python -m pipeline.note exp --title "ACE-Step caption audition" ...`
6. Log GPU time: append a line to runs.jsonl with `"stage": "music"`, model `ACE-Step 1.5`,
   `latency_s`, `gpu_minutes`, `seed`. `python -m pipeline.costs` then includes it.

Licence: ACE-Step 1.5 is MIT, output usable commercially. Put it in ETHICS.md.

Song instead of score (ceiling idea): write lyrics in Amharic in `lyrics`, generate, and judge
pronunciation with a native listener. Document exactly where it fails.
