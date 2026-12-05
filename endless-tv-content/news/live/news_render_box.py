#!/usr/bin/env python3
"""Riverside News, one day's segment, rendered with the live channel's real-time settings (WanGP feature/endless-tv,
plugins/h3_live) and checked clip by clip before anything leaves the box.

Settings: MiniMax H3 FL2VA Pruned pi-H3 DWD 2-Step (MODEL), 832x480, 124-frame clips (5.17 s at 24 fps), every clip starting
and ending on an anchor frame, image encodes cached, steady VRAM preload, NVENC.

Tone (issue #21): every line of the script carries a tone (`tones` in news_lines.json, one per line of the airing: the Today
opening, the body, the Today sign-off), and the anchor's face follows it:
   - serious (deaths, disasters, war, crime): a serious, composed expression, never smiling;
   - neutral (politics, business, courts, most news): a calm, neutral expression, not smiling;
   - light (the welcome, light stories, the sign-off): a warm, friendly smile.
   Clips start and end on one of two anchor stills: the warm one (news_anchor_832x480.png, a closed smile) only where both clips
   meeting there are light, the neutral one (news_anchor_neutral_832x480.png) everywhere else, so a serious story never begins
   or ends on a smile. A lines file without tones is refused (LEGACY=1 renders it the old way: one still, one expression).

Rotating anchor frames (issue #23, ROTATE=1, a trial): instead of every boundary being an anchor still, boundaries follow
A, A, A, B, B, C, C, D, D (then A again, a 9-clip cycle of about 46 s): each clip k = 1, 2, ... ends on letter k of the cycle.
A is the anchor still the tones call for; B, C and D are frames taken from the middle of a clip two clips back (B from clip 1,
C from clip 3, D from clip 5 of the cycle), picked by pick_frame.py: lips closed, eyes open, not smiling, head near where it
is in the still, background as in the still. The source clip must have passed review and must not be a light one (its frame
would carry a smile); failing that, the clip before it, up to three back; failing that, the still. Where both clips meeting at
a boundary are light, the warm still is used instead. The clips are rendered two at a time, each pair reviewed (and retaken)
before the next, so a frame is only ever taken from a clip that has passed.

1. Warm-up: one clip, to load the model.
2. Sessions: the clips in order (seed 42), consecutive clips with the same start and end frames in one live session.
3. Review of every clip:
   - background: everything but the anchor (the video wall, the skyline, the studio lights, the desk) should stay still. In
     16x16 blocks: `drift` = the largest mean change from the clip's first frame (a zoom, things floating across, the
     background sliding), `flash` = the 99.9th percentile of frame-to-frame change (blinking, flashes), `spot` = the largest
     change of any one block from the first frame (a small thing appearing or crossing: a boat on the river, a blob in the
     sky), leaving out the desk in front of her, where her hands move;
   - speech: Whisper (small.en) transcribes the clip, and `wer` is its word error rate against the line, both normalised
     by Whisper's English normaliser.
   badness = max(drift / DRIFT_MAX, flash / FLASH_MAX, spot / SPOT_MAX, wer / WER_MAX); a clip passes at badness <= 1.
4. Retakes: the clips that fail are rendered again with another seed, up to RETRIES times; each clip keeps its best take.
5. The chosen takes are copied to /root/report/news_NNN.mp4 (all at the end, so nothing is fetched twice), with
   results.json (every take's scores, every clip's tone and start and end frames, and where each rotating frame came from);
   the pod serves /root/report over HTTPS.

ONLY (comma-separated clip names, e.g. news_005,news_013) renders just those clips of the segment, under their own names; their
stills follow the tones of the clips around them in the airing, so a retake joins its neighbours. (With ROTATE, ONLY must be a
run of clips: the cycle starts at its first clip.)

    python news_render_box.py --attention sage2 --profile 1 --verbose 1"""
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT, REPORT = "/root/Wan2GP", "/root/report"
TAKES, FRAMES = os.path.join(REPORT, "takes"), os.path.join(REPORT, "frames")
CLI = sys.argv[1:]
MODEL = os.environ.get("MODEL", "minimax_h3_fl2va_pruned_pi_dwd_2step")
NEWS = os.path.join(ROOT, "endless-tv-content", "news")  # checked out from feature/endless-tv-content (PIH3_FILES_FROM)
WARM_STILL = os.path.join(NEWS, "live", "news_anchor_832x480.png")  # a closed smile
NEUTRAL_STILL = os.path.join(NEWS, "live", "news_anchor_neutral_832x480.png")  # lips closed, no smile (a Dec 4 frame)
PICK = os.path.join(NEWS, "live", "pick_frame.py")
PICK_PYTHON = "/root/mpvenv/bin/python"  # MediaPipe's own environment (numpy < 2)
LINES = json.load(open(os.path.join(NEWS, os.environ.get("LINES", "2026-11-30/news_lines.json"))))
LEGACY = os.environ.get("LEGACY", "0") == "1"
ROTATE = os.environ.get("ROTATE", "0") == "1"
RETRIES = int(os.environ.get("RETRIES", "2"))
DRIFT_MAX, FLASH_MAX, WER_MAX = float(os.environ.get("DRIFT_MAX", "9")), float(os.environ.get("FLASH_MAX", "30")), float(os.environ.get("WER_MAX", "0.25"))
SPOT_MAX = float(os.environ.get("SPOT_MAX", "40"))  # clean Nov 30 clips peak at 25-27 outside the desk; boats and blobs at 47-115
ONLY = [name for name in os.environ.get("ONLY", "").split(",") if name]
CYCLE = "AAABBCCDD"  # boundary b of a run ends clip b; B, C, D first appear at b = 3, 5, 7, each taken from clip b - 2
TONES = ("serious", "neutral", "light")
FACE = {"serious": "a serious, composed expression, never smiling",
        "neutral": "a calm, neutral expression, without smiling",
        "light": "a warm, friendly smile"}
END_S = "5.17"
ANCHORS = ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n"
           f"For the target video, at {END_S} seconds into the target video, <Picture 2> (from [Shot 1]) is fully referenced.\n")
KEEP = ("Continue directly from <Picture 1>, preserving the news anchor, her shoulder-length natural curls, the emerald green blazer "
        "over a cream blouse, the small pearl earrings, the papers on the anchor desk and the studio behind her with the city skyline "
        "on the video wall.")
STILL_SET = ("The camera never moves or zooms, and nothing in the background moves: the video wall behind her shows a still photograph "
             "of the river, the bridge and the city skyline at dusk.")
SOUND = "overall_soundscape: Quiet television studio room tone and her clear, close-miked voice.\nnon_diegetic_music: N/A"
RESULTS = {"settings": {"model": MODEL, "legacy": LEGACY, "rotate": ROTATE, "drift_max": DRIFT_MAX, "flash_max": FLASH_MAX, "spot_max": SPOT_MAX,
                        "wer_max": WER_MAX, "retries": RETRIES, "only": ONLY}, "clips": {}, "boundaries": [], "sessions": []}
W, H, B = 832, 480, 16
MASK = np.ones((H // B, W // B), bool)
MASK[64 // B:(420 + B - 1) // B, 240 // B:(600 + B - 1) // B] = False  # the anchor's box; the rest is background
SPOT_MASK = MASK.copy()
SPOT_MASK[420 // B:, 240 // B:(600 + B - 1) // B] = False  # and the desk in front of her, where her hands move


def prompt(line, tone=None, end_warm=True):
    """The clip's prompt. tone None: the old prompt (LEGACY). end_warm: the clip ends on the warm still (a closed smile)."""
    if tone is None:
        return (ANCHORS + f"integrated_multimodal_description: [Shot 1] {KEEP} In a static medium shot from a locked-off camera on a tripod, "
                f"she looks straight into the camera with a calm, composed expression and says (S1) <d>[English] {line}</d> She then settles "
                f"back into the same composed pose, matching <Picture 2> at the end. {STILL_SET}\n{SOUND}")
    rest = "a gentle closed-mouth smile" if end_warm else "a calm, composed face, her lips closed and not smiling"
    return (ANCHORS + f"integrated_multimodal_description: [Shot 1] {KEEP} In a static medium shot from a locked-off camera on a tripod, "
            f"she looks straight into the camera with {FACE[tone]}, and says (S1) <d>[English] {line}</d> She then settles back into the "
            f"same pose with {rest}, matching <Picture 2> at the end. {STILL_SET}\n{SOUND}")


def r3(x):
    return round(x, 3) if isinstance(x, (int, float)) else x


def say(tag, payload):
    print("RESULT " + tag + " " + json.dumps(payload)[:3500], flush=True)


def save():
    json.dump(RESULTS, open(os.path.join(REPORT, "results.json"), "w"), indent=1)


def task(text, seed, start, end):
    return {"model_type": MODEL, "prompt": text, "resolution": "832x480", "video_length": 124, "seed": seed, "prompt_enhancer": "",
            "image_prompt_type": "SE", "image_start": start, "image_end": end, "video_prompt_type": "", "audio_prompt_type": ""}


def background(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
    blocks = lambda a: a.reshape(H // B, B, W // B, B).mean(axis=(1, 3))
    step = np.stack([blocks(np.abs(f[t] - f[t - 1]))[MASK] for t in range(1, len(f))])
    change = np.stack([blocks(np.abs(f[t] - f[0])) for t in range(len(f))])
    return float(change[:, MASK].mean(axis=1).max()), float(np.percentile(step, 99.9)), float(change[:, SPOT_MASK].max())


class Speech:
    """Whisper small.en on the CPU (on the GPU it took the memory the video model's VRAM manager had counted on, and the next
    session ran out of memory); None if it can't be set up."""

    def __init__(self):
        self.model = None
        try:
            import whisper
            from whisper.normalizers import EnglishTextNormalizer
            self.model, self.norm = whisper.load_model("small.en", device="cpu"), EnglishTextNormalizer()
        except Exception as error:  # noqa: BLE001 - the speech check is skipped, the background check still runs
            RESULTS["speech_error"] = repr(error)[:300]
            say("speech_unavailable", {"error": repr(error)[:300]})

    def wer(self, path, line):
        if self.model is None:
            return None, None
        heard = self.model.transcribe(path, language="en", fp16=False, temperature=0.0)["text"].strip()
        ref, hyp = self.norm(line).split(), self.norm(heard).split()
        d = list(range(len(hyp) + 1))  # word-level edit distance
        for i, rw in enumerate(ref, 1):
            prev, d[0] = d[0], i
            for j, hw in enumerate(hyp, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
        return d[len(hyp)] / max(1, len(ref)), heard


def review(path, line, speech):
    drift, flash, spot = background(path)
    wer, heard = speech.wer(path, line)
    bad = max(drift / DRIFT_MAX, flash / FLASH_MAX, spot / SPOT_MAX, (wer or 0) / WER_MAX)
    return {"drift": r3(drift), "flash": r3(flash), "spot": r3(spot), "wer": r3(wer), "heard": heard, "badness": r3(bad), "ok": bad <= 1}


def airing():
    """[(name, line, tone)] for the whole airing; tone None for a LEGACY lines file."""
    lines = LINES["opening"]["Today"] + LINES["body"] + LINES["signoff"]["Today"]
    tones = LINES.get("tones")
    if tones is None and not LEGACY:
        raise SystemExit("news_lines.json has no tones (issue #21): tag every line serious, neutral or light, or set LEGACY=1")
    if tones is not None and (len(tones) != len(lines) or any(t not in TONES for t in tones)):
        raise SystemExit(f"tones: {len(tones)} for {len(lines)} lines, each one of {', '.join(TONES)}")
    return [(f"news_{i:03d}", line, None if LEGACY else tones[i - 1]) for i, line in enumerate(lines, 1)]


def still_at(clips, j):
    """The anchor still at airing boundary j (before airing clip j, 0-based; j = len(clips) is the end): the warm still where
    every clip meeting there is light, the neutral one elsewhere (and the warm one throughout for LEGACY)."""
    if LEGACY:
        return WARM_STILL
    near = [clips[i][2] for i in (j - 1, j) if 0 <= i < len(clips)]
    return WARM_STILL if all(t == "light" for t in near) else NEUTRAL_STILL


class Frames:
    """The start and end frame of every clip of the run (items: consecutive airing clips): bound[b] is the frame clip b - 1 of
    the run ends on and clip b starts on."""

    def __init__(self, clips, items, first):
        self.clips, self.items, self.first = clips, items, first  # first: the airing index of items[0]
        self.bound = {}
        self.picker = None  # the background install of pick_frame.py's environment

    def still(self, b):
        return still_at(self.clips, self.first + b)

    def warm_boundary(self, b):
        return self.still(b) == WARM_STILL and not LEGACY

    def resolve(self, b, best):
        """bound[b]; best: the chosen take of each clip reviewed so far."""
        if b in self.bound:
            return self.bound[b]
        letter = CYCLE[b % len(CYCLE)] if ROTATE else "A"
        info = {"boundary": b, "letter": letter, "after": self.items[b - 1][0] if b else None}
        if letter == "A" or self.warm_boundary(b):
            path = self.still(b)
            info["frame"] = os.path.basename(path)
        elif CYCLE[(b - 1) % len(CYCLE)] == letter and self.bound[b - 1] not in (WARM_STILL, NEUTRAL_STILL):
            prev = self.bound[b - 1]  # the letter's second boundary: the frame its first was given
            path, info["frame"] = prev, os.path.basename(prev)
        else:
            path = self.pick(b, best, info)
        self.bound[b] = path
        RESULTS["boundaries"].append(info)
        say("boundary", info)
        return path

    def pick(self, b, best, info):
        """A frame from the middle of a reviewed, non-light clip two to four clips back; the still if there is none."""
        if self.picker is not None:
            self.picker.wait()
            info["picker_install"] = self.picker.returncode
            self.picker = None
        tried = []
        for source in range(b - 3, max(-1, b - 6), -1):  # boundary b ends run clip b - 1; two clips back is b - 3
            name, _, tone = self.items[source]
            score = best.get(name)
            if tone == "light" or not score or not score["ok"]:
                tried.append({"clip": name, "skipped": "light" if tone == "light" else "not passed"})
                continue
            out = os.path.join(FRAMES, f"b{b:03d}_{info['letter']}_{name}.png")
            try:
                found = json.loads(subprocess.run([PICK_PYTHON, PICK, os.path.join(TAKES, score["path"]), WARM_STILL, out],
                                                  capture_output=True, text=True, timeout=300, check=False).stdout.strip().splitlines()[-1])
            except Exception as error:  # noqa: BLE001 - no picker: the still
                found = {"frame": None, "why": repr(error)[:200]}
            tried.append({"clip": name, **found})
            if found.get("frame") is not None:
                info.update(frame=os.path.basename(out), source=name, source_frame=found["frame"], tried=tried)
                return out
        path = self.still(b)
        info.update(frame=os.path.basename(path), fallback="no frame passed", tried=tried)
        return path


def run_session(session, live, group, seed, take):
    """Renders a group of clips that share their start and end frames in one live session; returns {name: path of this take}."""
    prompts = [item["prompt"] for item in group]
    live.configure(live.LiveSettings(enabled=True, prompts=prompts, clips=len(prompts), encoder="auto", pre_encode_prompts=False,
                                     steady_vram_preload=True, cache_image_encodes=True))
    t0 = time.monotonic()
    result = session.submit_task(task(prompts[0], seed, group[0]["start"], group[0]["end"])).result()
    wall = time.monotonic() - t0
    live.configure(None)
    st = live.STATE["last_session"]
    summary = st.summary()
    out = {}
    for record in st.records:
        i = record.get("clip")
        if i is None or i >= len(group) or record.get("error") or not record.get("mp4"):
            continue
        name = group[i]["name"]
        dst = os.path.join(TAKES, f"{name}_t{take}.mp4")
        shutil.copyfile(os.path.join(st.dir, record["mp4"]), dst)
        out[name] = dst
    info = {"take": take, "seed": seed, "clips": [item["name"] for item in group], "rendered": len(out), "ok": result.success,
            "wall_s": r3(wall), **{k: summary.get(k) for k in ("cycle_s", "realtime_x", "generate_s", "encoder")}}
    RESULTS["sessions"].append(info)
    say("session", info)
    return out


def render(session, live, speech, batch, best):
    """Renders, reviews and retakes a batch of clips ({name, line, tone, prompt, start, end, position}); updates best."""
    todo = list(batch)
    for take in range(RETRIES + 1):
        if not todo:
            break
        groups = []
        for item in todo:  # consecutive clips with the same start and end frames share a session
            if groups and (groups[-1][-1]["start"], groups[-1][-1]["end"], groups[-1][-1]["position"] + 1) == (item["start"], item["end"], item["position"]):
                groups[-1].append(item)
            else:
                groups.append([item])
        for group in groups:
            takes = run_session(session, live, group, seed=42 + 1000 * take + group[0]["position"], take=take)
            for item in group:
                name = item["name"]
                if name not in takes:
                    continue
                score = review(takes[name], item["line"], speech)
                score.update(take=take, path=os.path.basename(takes[name]))
                RESULTS["clips"][name]["takes"].append(score)
                if name not in best or score["badness"] < best[name]["badness"]:
                    best[name] = score
        todo = [item for item in batch if item["name"] not in best or not best[item["name"]]["ok"]]
        say("review", {"take": take, "failing": len(todo), "names": [item["name"] for item in todo][:40]})
        save()


def main():
    os.makedirs(TAKES, exist_ok=True)
    os.makedirs(FRAMES, exist_ok=True)
    os.chdir(ROOT)
    clips = airing()
    items = [clip for clip in clips if not ONLY or clip[0] in ONLY]
    first = clips.index(items[0])
    if ROTATE and [c[0] for c in clips[first:first + len(items)]] != [c[0] for c in items]:
        raise SystemExit("ROTATE needs ONLY to be a run of consecutive clips")
    pip = subprocess.Popen(["uv", "pip", "install", "-q", "--python", sys.executable, "openai-whisper"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)  # in the background, while the model loads
    frames = Frames(clips, items, first)
    if ROTATE:  # MediaPipe in its own environment, also in the background
        install = ("uv venv -q -p 3.11 /root/mpvenv && uv pip install -q --python /root/mpvenv/bin/python "
                   "'mediapipe<0.10.22' opencv-python-headless 'numpy<2'")
        frames.picker = subprocess.Popen(["bash", "-c", install], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    sys.path[:0] = [ROOT, os.path.join(ROOT, "plugins")]
    from shared.api import init

    session = init(root=ROOT, output_dir=os.path.join(ROOT, "outputs", "news"), cli_args=CLI, console_output=False)
    session._ensure_runtime()
    from models.minimax_h3.pipeline import MiniMaxH3Pipeline
    from h3_live import live

    RESULTS["install_problems"] = live.install(MiniMaxH3Pipeline)
    say("plan", {"clips": len(items), "date": LINES.get("date"), "rotate": ROTATE, "legacy": LEGACY,
                 "tones": {t: sum(1 for c in items if c[2] == t) for t in TONES}})

    original = MiniMaxH3Pipeline._encode_prompt

    def encode(self, text, presentation):  # a text encoder cache that holds every prompt of the run, for the retakes
        self.text_encoder_cache.max_size_bytes = max(self.text_encoder_cache.max_size_bytes, 24 << 30)
        return original(self, text, presentation)

    MiniMaxH3Pipeline._encode_prompt = encode

    # 1. warm-up
    live.configure(None)
    t0 = time.monotonic()
    result = session.submit_task(task(prompt(items[0][1], items[0][2]), 1, WARM_STILL, WARM_STILL)).result()
    RESULTS["warmup"] = {"ok": result.success, "wall_s": r3(time.monotonic() - t0)}
    say("warmup", RESULTS["warmup"])
    pip.wait()
    speech = Speech()
    save()

    # 2.-4. the sessions, the review, the retakes: all at once, or two clips at a time when frames come from earlier clips
    best = {}

    def entry(position):
        name, line, tone = items[position]
        start, end = frames.resolve(position, best), frames.resolve(position + 1, best)
        RESULTS["clips"][name] = {"line": line, "tone": tone, "start": os.path.basename(start), "end": os.path.basename(end), "takes": []}
        return {"name": name, "line": line, "tone": tone, "position": position, "start": start, "end": end,
                "prompt": prompt(line, tone, end_warm=end == WARM_STILL)}

    try:
        batches = [list(range(k, min(k + 2, len(items)))) for k in range(0, len(items), 2)] if ROTATE else [list(range(len(items)))]
        for batch in batches:
            render(session, live, speech, [entry(position) for position in batch], best)
    except Exception as error:  # noqa: BLE001 - the takes reviewed so far are still delivered
        traceback.print_exc()
        RESULTS["retake_error"] = repr(error)[:400]
        say("retake_error", {"error": repr(error)[:300]})

    # 5. the chosen takes
    for name, _, _ in items:
        if name in best:
            RESULTS["clips"][name]["chosen"] = best[name]
            shutil.copyfile(os.path.join(TAKES, best[name]["path"]), os.path.join(REPORT, f"{name}.mp4.tmp"))
            os.replace(os.path.join(REPORT, f"{name}.mp4.tmp"), os.path.join(REPORT, f"{name}.mp4"))
    RESULTS["summary"] = {"clips": len(items), "chosen": len(best), "still_failing": [n for n, _, _ in items if n not in best or not best[n]["ok"]],
                          "rotating_frames": sum(1 for b in RESULTS["boundaries"] if b.get("source"))}
    save()
    say("summary", RESULTS["summary"])


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - reported
        traceback.print_exc()
        RESULTS["error"] = repr(error)[:400]
        save()
    print("RESULT DONE " + json.dumps({"error": RESULTS.get("error")}), flush=True)
