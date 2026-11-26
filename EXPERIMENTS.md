# EXPERIMENTS.md

Format: hypothesis, one change, result, decision and why. Record each with
`python -m pipeline.note exp --title ... --hypothesis ... --change ... --result ... --decision ...`
(appends numbered EXP entries below). Keep seeds fixed when comparing prompts. Numbers must come from
`runs.jsonl` or `outputs/qa/` or `outputs/bench/`, not memory.

## Planned experiments (hypotheses to test; delete or move into the log when run)

1. **TTS style instruction.** H: a short style instruction lowers Amharic CER and sounds warmer. Change: style on/off. Tool: `make bench-tts STYLES=",warm and calm"`.
2. **TTS voice.** H: voices differ in Amharic intelligibility more than in speed. Change: voice only. Tool: `make bench-tts VOICES=Kore,Puck,Charon`. Add a native listener's ranking.
3. **Names and places.** H: names and the cafe's name are the lines with the highest CER. Change: line text. Tool: `bench tts --text`.
4. **Other languages (ceiling).** H: Afaan Oromo, Tigrinya and Somali have higher CER than Amharic. Change: language only. Tool: `bench tts --text "<line>"`. Document exactly where each fails.
5. **Image model.** H: FLUX.2 klein beats schnell on prompt match at similar latency. Change: `CF_IMAGE_MODEL`. Tool: `make bench-kf`.
6. **Seed variance.** H: three seeds on one prompt vary enough that picking the best is worth the quota. Tool: `make bench-kf` (3 seeds).
7. **Style block.** H: with the style block, `style_consistent` across keyframes is higher. Change: block on/off over three shots.
8. **Character description repeated.** H: repeating the 2-3 item description in every prompt keeps characters recognisable. Change: description on/off; read `characters_visible` in QA.
9. **Motion prompt on Wan.** H: "camera static" plus one gentle motion produces fewer artifacts than a camera move. Change: camera instruction only. Judge by eye on 3 shots.
10. **Draft quality.** H: 480-640 px, 20-30 steps is good enough to keep. Change: size/steps. Record GPU minutes per clip.
11. **Wan vs Ken Burns.** H: viewers prefer Wan for emotional shots and cannot tell on establishing shots. Blind preference test with 5+ people.
12. **ACE-Step caption.** H: a detailed caption (style, mood, instruments, texture) beats a one-line caption. Change: caption only, 3 candidates each. Write why you chose one.
13. **Ducking.** H: release 1500 ms sounds more natural than 500 ms. Change: release only; check LUFS stays near -14; listen on a phone speaker.

14. **Klein reference conditioning.** H: klein with one photo keeps a face recognisable and with several photos does better. Change: 0, 1, then all reference photos on one shot, same seed. Tool: `PROBE=1` in kaggle/klein_keyframes.py, then ask the person in the photo. Report which mode the open-weight pipeline really supports.
15. **Painted vs realistic.** H: viewers from my group prefer realistic keyframes for the café laugh but painted for the rest. Change: `keyframe.refs` on or off for the same shot. Blind preference test with 5+ people.
16. **Wan backends on a T4.** H: the official CLI with offloading fits a T4 where diffusers does not (or the reverse). Change: `WAN_BACKEND`. Record GPU minutes per clip and every error in FAILURES.md.
17. **Own voice vs TTS.** H: my own recording lowers viewers' confusion about the narration compared with Gemini TTS. Change: `voice/sNN` recording on or off for 2 shots. Test with 3+ listeners.

## Log

