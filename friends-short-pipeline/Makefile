PY ?= python3

film:        ## full pipeline from storyboard.json to both exports
	$(PY) -m pipeline.run narration keyframes shots music assemble

radio:       ## narration over placeholder music on black: first user test
	$(PY) -m pipeline.run narration radio

smoke:       ## call each provider once and log latency
	$(PY) -m pipeline.smoke

refs:        ## 4 reference options per character
	$(PY) -m pipeline.keyframes --refs

fake:        ## whole pipeline offline with synthetic media in outputs_fake/
	FAKE=1 $(PY) -m pipeline.run narration keyframes shots music assemble

costs:       ## markdown table for COSTS.md
	$(PY) -m pipeline.costs

script:      ## Gemini drafts storyboard.draft.json from brief.md (review by hand, then copy over)
	$(PY) -m pipeline.script

qa:          ## subtitle back-translation, keyframe vision check, TTS round-trip CER
	$(PY) -m pipeline.run qa

bench-tts:   ## compare voices/styles on one line: make bench-tts SHOT=s02 VOICES=Kore,Puck
	$(PY) -m pipeline.bench tts --shot $(or $(SHOT),s02) --voices $(or $(VOICES),Kore) --styles "$(STYLES)"

bench-kf:    ## compare image models/seeds on one shot
	$(PY) -m pipeline.bench keyframes --shot $(or $(SHOT),s02) --seeds 3

test:        ## unit tests (schema, caching, retries, log fields, secrets scan)
	$(PY) -m unittest discover -s tests -v

showcase:    ## copy the exports next to showcase/index.html for a Hugging Face Space or static host
	cp outputs/film_9x16.mp4 outputs/film_16x9.mp4 showcase/

keyframes:   ## klein job bundle for Kaggle (pauses until you copy results back)
	$(PY) -m pipeline.run keyframes

shots:       ## Wan job bundle for Kaggle (missing clips fall back to Ken Burns)
	$(PY) -m pipeline.run shots

.PHONY: film radio smoke refs fake costs script qa bench-tts bench-kf test showcase keyframes shots
