"""Stage: assembly, all FFmpeg, deterministic. Cuts to the narration, burns English subtitles,
ducks the score under the voice (sidechaincompress), normalises to -14 LUFS, adds the AI end
card and exports 9:16 and 16:9. Uses a Wan clip if outputs/clips/sNN.mp4 exists, otherwise a
Ken Burns pan/zoom over the keyframe. Segments are cached by input hash.
`radio=True` makes the black-screen narration-only cut instead."""
import json
import os
import textwrap
import wave
from array import array

from .common import OUT, ROOT, digest, ffmpeg, file_digest, is_fresh, mark
from .music import find_chosen
from .narration import RATE, trim_tail, wav_duration
from .shots import clip_ok

FPS = 24
SIZES = {"9x16": (1080, 1920), "16x9": (1920, 1080)}
LEAD, TAIL = 0.3, 0.6  # seconds of air before and after each narration line


def timeline(sb):
    timing = json.loads((OUT / "narration" / "timing.json").read_text())
    starts, durs, t = [], [], 0.0
    for s in sb["shots"]:
        n = timing[s["id"]]
        d = max(s["duration_s"], n + LEAD + TAIL)
        starts.append(t)
        durs.append(d)
        t += d
    return starts, durs, t, timing


def _ts(x):
    ms = int(round(x * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def _chunks(text, width=40, lines=2):
    """Wrap to ~40 chars and group into 2-line chunks so long English subtitles stay readable."""
    w = textwrap.wrap(text, width) or [""]
    return ["\n".join(w[i:i + lines]) for i in range(0, len(w), lines)]


def write_srt(sb, starts, timing, total, end_dur):
    cues = []
    for i, s in enumerate(sb["shots"]):
        a = starts[i] + LEAD
        dur = timing[s["id"]]
        chunks = _chunks(s["narration"]["subtitle_en"])
        weights = [max(len(c.replace("\n", " ")), 1) for c in chunks]
        t = a
        for c, wt in zip(chunks, weights):
            d = dur * wt / sum(weights)
            cues.append((t, t + d - 0.05, c))
            t += d
    lines = [f"{n}\n{_ts(a)} --> {_ts(b)}\n{c}\n" for n, (a, b, c) in enumerate(cues, 1)]
    lines.append(f"{len(lines) + 1}\n{_ts(total + 0.2)} --> {_ts(total + end_dur - 0.1)}\n"
                 f"{{\\an5}}{sb['end_card']['text']}\n")
    p = OUT / "subs.srt"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def _declick(pcm, fade_in=0.04, fade_out=0.12):
    """Fade each narration clip in and out and remove DC offset, so the hard edges where one line
    starts or stops (the 'scratch' between shots) are silent."""
    a = array("h")
    a.frombytes(trim_tail(pcm))  # drop the crackle Gemini TTS leaves after the last word (works on cached wavs too)
    n = len(a)
    if n == 0:
        return pcm
    mean = sum(a) // n
    fi, fo = min(int(fade_in * RATE), n // 2), min(int(fade_out * RATE), n // 2)
    for i in range(n):
        v = a[i] - mean
        if i < fi:
            v = v * i // fi
        elif i >= n - fo:
            v = v * (n - 1 - i) // fo
        a[i] = max(-32768, min(32767, v))
    return a.tobytes()


def build_audio(sb, starts, timing, total, with_music=True, length=None):
    """Narration track placed at exact offsets, then music ducked under it, then loudnorm."""
    L = length or total + 1  # audio must outlast the picture, including the end card
    n = int(L * RATE)
    track = bytearray(n * 2)
    for i, s in enumerate(sb["shots"]):
        with wave.open(str(OUT / "narration" / f"{s['id']}.wav"), "rb") as w:
            pcm = _declick(w.readframes(w.getnframes()))
        off = int((starts[i] + LEAD) * RATE) * 2
        track[off:off + len(pcm)] = pcm
    narr = OUT / "audio" / "narration_track.wav"
    narr.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(narr), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(bytes(track))
    mix = OUT / "audio" / "mix.wav"
    music = find_chosen() if (with_music and os.environ.get("MUSIC") != "0") else None
    fmt = "aformat=sample_rates=48000:channel_layouts=stereo"
    plain = ["-i", narr, "-af", f"{fmt},loudnorm=I=-14:TP=-1:LRA=11", "-ar", 48000, mix]
    if not music:
        ffmpeg(plain)
        return mix
    # Step 1: decode whatever the music file is (mp3 with cover art, m4a, flac...) into a clean
    # 48 kHz stereo wav, audio stream only. Looped and trimmed to the film length.
    clean = OUT / "audio" / "music_clean.wav"
    try:
        ffmpeg(["-stream_loop", -1, "-i", music, "-map", "0:a:0", "-vn", "-t", L,
                "-af", f"{fmt},lowpass=f=4000,volume=0.9,afade=t=in:d=1.5,afade=t=out:st={max(L - 3.5, 0)}:d=3",
                "-ar", 48000, clean])
    except Exception as e:
        print(f"  WARNING: music file unreadable ({str(e)[:160]}); using narration only")
        ffmpeg(plain)
        return mix
    # Step 2: duck under the voice. If sidechain fails on this ffmpeg build, use a plain mix.
    duck = (f"[0:a]{fmt},highpass=f=70,asplit=2[n1][n2];[1:a]{fmt}[m];"
            f"[m][n2]sidechaincompress=threshold=0.02:ratio=3:attack=200:release=1200[d];"
            f"[n1][d]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1:LRA=11:linear=true[out]")
    simple = (f"[0:a]{fmt},highpass=f=70[n];[1:a]{fmt},volume=0.6[m];"
              f"[n][m]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1:LRA=11:linear=true[out]")
    for fc in (duck, simple, simple.replace(":normalize=0", "")):
        try:
            ffmpeg(["-i", narr, "-i", clean, "-filter_complex", fc, "-map", "[out]", "-ar", 48000, mix])
            return mix
        except Exception as e:
            print(f"  WARNING: music mix variant failed ({str(e)[:120]}); trying simpler mix")
    print("  WARNING: music could not be mixed; using narration only")
    ffmpeg(plain)
    return mix


def _kb(camera, n):
    mid_x, mid_y = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    if camera == "pull_out":
        return f"1.15-0.15*on/{n}", mid_x, mid_y
    if camera == "pan_right":
        return "1.1", f"(iw-iw/zoom)*on/{n}", mid_y
    if camera == "pan_left":
        return "1.1", f"(iw-iw/zoom)*(1-on/{n})", mid_y
    if camera == "tilt_up":
        return "1.1", mid_x, f"(ih-ih/zoom)*(1-on/{n})"
    if camera == "tilt_down":
        return "1.1", mid_x, f"(ih-ih/zoom)*on/{n}"
    if camera == "static":
        return f"1+0.04*on/{n}", mid_x, mid_y
    return f"1+0.15*on/{n}", mid_x, mid_y  # push_in


def segment(s, d, aspect):
    w, h = SIZES[aspect]
    aw, ah = (9, 16) if aspect == "9x16" else (16, 9)
    clip, img = OUT / "clips" / f"{s['id']}.mp4", OUT / "keyframes" / f"{s['id']}.jpg"
    src = clip if clip_ok(s) else img  # a stale clip (keyframe or prompt changed) falls back to Ken Burns
    out = OUT / "seg" / f"{s['id']}_{aspect}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    key = digest(file_digest(src), round(d, 3), aspect, s["motion"]["camera"], "v1")
    if is_fresh(out, key):
        return out, "cached"
    crop = f"crop=w='min(iw,ih*{aw}/{ah})':h='min(ih,iw*{ah}/{aw})'"
    nfr = int(round(d * FPS))
    enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", 20, "-pix_fmt", "yuv420p", "-r", FPS]
    if src == clip:
        vf = (f"{crop},scale={w}:{h}:flags=lanczos,fps={FPS},"
              f"tpad=stop_mode=clone:stop_duration={d}")
        ffmpeg(["-ss", 0.15, "-i", src, "-vf", vf, "-t", d] + enc + [out])
        kind = "wan"
    else:
        z, x, y = _kb(s["motion"]["camera"], nfr)
        vf = (f"{crop},scale={int(w * 1.5)}:{int(h * 1.5)},"
              f"zoompan=z='{z}':x='{x}':y='{y}':d={nfr}:s={w}x{h}:fps={FPS},format=yuv420p")
        ffmpeg(["-i", src, "-vf", vf, "-frames:v", nfr] + enc + [out])
        kind = "kenburns"
    mark(out, key)
    return out, kind


def _concat(paths, out):
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in paths))
    ffmpeg(["-f", "concat", "-safe", 0, "-i", lst, "-c", "copy", out])


def run(sb, shot=None, force=False, radio=False):
    starts, durs, total, timing = timeline(sb)
    if radio:
        mix = build_audio(sb, starts, timing, total, with_music=True)
        out = OUT / "radio_cut.mp4"
        ffmpeg(["-f", "lavfi", "-i", f"color=c=black:s=720x1280:r=24:d={total + 1}", "-i", mix,
                "-c:v", "libx264", "-c:a", "aac", "-shortest", out])
        print(f"  radio cut: {out} ({total:.1f}s)")
        return
    end_dur = sb["end_card"]["duration_s"]
    srt = write_srt(sb, starts, timing, total, end_dur)
    mix = build_audio(sb, starts, timing, total, length=total + end_dur + 0.5)
    for aspect, (w, h) in SIZES.items():
        segs = []
        for s, d in zip(sb["shots"], durs):
            p, kind = segment(s, d, aspect)
            segs.append(p)
            print(f"  {aspect} {s['id']}: {kind}")
        card = OUT / "seg" / f"endcard_{aspect}.mp4"
        ffmpeg(["-f", "lavfi", "-i", f"color=c=0x1b1713:s={w}x{h}:r={FPS}:d={end_dur}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", card])
        silent = OUT / "seg" / f"all_{aspect}.mp4"
        _concat(segs + [card], silent)
        style = ("FontSize=12,Outline=1.5,Alignment=2,MarginV=70" if aspect == "9x16"
                 else "FontSize=14,Outline=1.5,Alignment=2,MarginV=36")
        final = OUT / f"film_{aspect}.mp4"
        rel = srt.relative_to(ROOT).as_posix()
        ffmpeg(["-i", silent, "-i", mix, "-vf", f"subtitles='{rel}':force_style='{style}'",
                "-c:v", "libx264", "-preset", "medium", "-crf", 18, "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
                "-metadata", f"title={sb['meta']['title']}",
                "-metadata", "comment=AI-generated film. Narration: Gemini TTS. Images: FLUX. Motion: Wan 2.2 or Ken Burns. Music: ACE-Step.",
                final])
        print(f"  wrote {final} ({total + end_dur:.1f}s)")
