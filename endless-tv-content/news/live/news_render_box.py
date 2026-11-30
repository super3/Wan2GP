#!/usr/bin/env python3
"""Riverside News, one day's segment, rendered with the live channel's real-time settings (WanGP feature/endless-tv,
plugins/h3_live) and checked clip by clip before anything leaves the box.

Settings: MiniMax H3 FL2VA Pruned pi-H3 DWD 2-Step, 832x480, 124-frame clips (5.17 s at 24 fps), every clip starting and
ending on the anchor still, image encodes cached, steady VRAM preload, NVENC, every prompt encoded before the first session.

1. Warm-up: one clip whose prompt encoding also encodes every line of the segment with the anchor still.
2. Session: every line in order (seed 42).
3. Review of every clip:
   - background: everything but the anchor (the video wall, the skyline, the studio lights, the desk) should stay still. In
     16x16 blocks: `drift` = the largest mean change from the clip's first frame (a zoom, things floating across, the
     background sliding), `flash` = the 99.9th percentile of frame-to-frame change (blinking, flashes), `spot` = the largest
     change of any one block from the first frame (a small thing appearing or crossing: a boat on the river, a blob in the
     sky), leaving out the desk in front of her, where her hands move;
   - speech: Whisper (small.en) transcribes the clip, and `wer` is its word error rate against the line, both normalised
     by Whisper's English normaliser.
   badness = max(drift / DRIFT_MAX, flash / FLASH_MAX, spot / SPOT_MAX, wer / WER_MAX); a clip passes at badness <= 1.
4. Retakes: the clips that fail are rendered again in a new session with another seed, up to RETRIES times; each clip keeps
   its best take.
5. The chosen takes are copied to /root/report/news_NNN.mp4 (all at the end, so nothing is fetched twice), with
   results.json (every take's scores); the pod serves /root/report over HTTPS.

ONLY (comma-separated clip names, e.g. news_005,news_013) renders just those clips of the segment, under their own names.

    python news_render_box.py --attention sage2 --profile 1 --verbose 1"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT, REPORT = "/root/Wan2GP", "/root/report"
TAKES = os.path.join(REPORT, "takes")
CLI = sys.argv[1:]
MODEL = "minimax_h3_fl2va_pruned_pi_dwd_2step"
NEWS = os.path.join(ROOT, "endless-tv-content", "news")  # checked out from feature/endless-tv-content (PIH3_FILES_FROM)
IMAGE = os.path.join(NEWS, "live", "news_anchor_832x480.png")
LINES = json.load(open(os.path.join(NEWS, os.environ.get("LINES", "2026-11-30/news_lines.json"))))
RETRIES = int(os.environ.get("RETRIES", "2"))
DRIFT_MAX, FLASH_MAX, WER_MAX = float(os.environ.get("DRIFT_MAX", "9")), float(os.environ.get("FLASH_MAX", "30")), float(os.environ.get("WER_MAX", "0.25"))
SPOT_MAX = float(os.environ.get("SPOT_MAX", "40"))  # clean Nov 30 clips peak at 25-27 outside the desk; boats and blobs at 47-115
ONLY = [name for name in os.environ.get("ONLY", "").split(",") if name]
END_S = "5.17"
ANCHORS = ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n"
           f"For the target video, at {END_S} seconds into the target video, <Picture 2> (from [Shot 1]) is fully referenced.\n")
KEEP = ("Continue directly from <Picture 1>, preserving the news anchor, her shoulder-length natural curls, the emerald green blazer "
        "over a cream blouse, the small pearl earrings, the papers on the anchor desk and the studio behind her with the city skyline "
        "on the video wall.")
SOUND = "overall_soundscape: Quiet television studio room tone and her clear, close-miked voice.\nnon_diegetic_music: N/A"
RESULTS = {"settings": {"drift_max": DRIFT_MAX, "flash_max": FLASH_MAX, "spot_max": SPOT_MAX, "wer_max": WER_MAX, "retries": RETRIES, "only": ONLY}, "clips": {}, "sessions": []}
W, H, B = 832, 480, 16
MASK = np.ones((H // B, W // B), bool)
MASK[64 // B:(420 + B - 1) // B, 240 // B:(600 + B - 1) // B] = False  # the anchor's box; the rest is background
SPOT_MASK = MASK.copy()
SPOT_MASK[420 // B:, 240 // B:(600 + B - 1) // B] = False  # and the desk in front of her, where her hands move


def prompt(line):
    return (ANCHORS + f"integrated_multimodal_description: [Shot 1] {KEEP} In a static medium shot from a locked-off camera on a tripod, "
            f"she looks straight into the camera with a calm, composed expression and says (S1) <d>[English] {line}</d> She then settles "
            f"back into the same composed pose, matching <Picture 2> at the end. The camera never moves or zooms, and nothing in the "
            f"background moves: the video wall behind her shows a still photograph of the river, the bridge and the city skyline at dusk.\n{SOUND}")


def r3(x):
    return round(x, 3) if isinstance(x, (int, float)) else x


def say(tag, payload):
    print("RESULT " + tag + " " + json.dumps(payload)[:3500], flush=True)


def save():
    json.dump(RESULTS, open(os.path.join(REPORT, "results.json"), "w"), indent=1)


def task(text, seed):
    return {"model_type": MODEL, "prompt": text, "resolution": "832x480", "video_length": 124, "seed": seed, "prompt_enhancer": "",
            "image_prompt_type": "SE", "image_start": IMAGE, "image_end": IMAGE, "video_prompt_type": "", "audio_prompt_type": ""}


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


def run_session(session, live, items, seed, take):
    """Renders (name, line) items in one live session; returns {name: path of this take}."""
    prompts = [prompt(line) for _, line in items]
    live.configure(live.LiveSettings(enabled=True, prompts=prompts, clips=len(prompts), encoder="auto", pre_encode_prompts=False,
                                     steady_vram_preload=True, cache_image_encodes=True))
    t0 = time.monotonic()
    result = session.submit_task(task(prompts[0], seed=seed)).result()
    wall = time.monotonic() - t0
    live.configure(None)
    st = live.STATE["last_session"]
    summary = st.summary()
    out = {}
    for record in st.records:
        i = record.get("clip")
        if i is None or i >= len(items) or record.get("error") or not record.get("mp4"):
            continue
        name = items[i][0]
        dst = os.path.join(TAKES, f"{name}_t{take}.mp4")
        shutil.copyfile(os.path.join(st.dir, record["mp4"]), dst)
        out[name] = dst
    info = {"take": take, "seed": seed, "clips": len(items), "rendered": len(out), "ok": result.success, "wall_s": r3(wall),
            **{k: summary.get(k) for k in ("cycle_s", "realtime_x", "generate_s", "encoder")}}
    RESULTS["sessions"].append(info)
    say("session", info)
    return out


def main():
    os.makedirs(TAKES, exist_ok=True)
    os.chdir(ROOT)
    pip = subprocess.Popen(["uv", "pip", "install", "-q", "--python", sys.executable, "openai-whisper"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)  # in the background, while the model loads
    sys.path[:0] = [ROOT, os.path.join(ROOT, "plugins")]
    from shared.api import init

    session = init(root=ROOT, output_dir=os.path.join(ROOT, "outputs", "news"), cli_args=CLI, console_output=False)
    session._ensure_runtime()
    from models.minimax_h3.pipeline import MiniMaxH3Pipeline
    from h3_live import live

    RESULTS["install_problems"] = live.install(MiniMaxH3Pipeline)
    airing = LINES["opening"]["Today"] + LINES["body"] + LINES["signoff"]["Today"]
    items = [(f"news_{i:03d}", line) for i, line in enumerate(airing, 1)]
    if ONLY:
        items = [item for item in items if item[0] in ONLY]
    lines = dict(items)
    say("plan", {"clips": len(items), "date": LINES.get("date")})

    # 1. warm-up: the first encoding shown the anchor still also encodes every line with it
    original = MiniMaxH3Pipeline._encode_prompt
    pending, pre = [prompt(line) for _, line in items], {}

    def encode(self, text, presentation):
        started = time.monotonic()
        if presentation and pending:
            self.text_encoder_cache.max_size_bytes = max(self.text_encoder_cache.max_size_bytes, 24 << 30)
            for other in list(dict.fromkeys(pending)):
                original(self, other, presentation)
            pre.update(prompts=len(set(pending)), s=r3(time.monotonic() - started))
            pending.clear()
        return original(self, text, presentation)

    MiniMaxH3Pipeline._encode_prompt = encode
    live.configure(None)
    t0 = time.monotonic()
    result = session.submit_task(task(prompt(items[0][1]), seed=1)).result()
    RESULTS["warmup"] = {"ok": result.success, "wall_s": r3(time.monotonic() - t0), "pre_encode": dict(pre)}
    say("warmup", RESULTS["warmup"])
    pip.wait()
    speech = Speech()
    save()

    # 2.-4. the session, the review, the retakes; a failure in a retake keeps every take reviewed so far
    best, todo = {}, list(items)
    try:
        for take in range(RETRIES + 1):
            if not todo:
                break
            takes = run_session(session, live, todo, seed=42 + 1000 * take, take=take)
            for name, path in takes.items():
                score = review(path, lines[name], speech)
                score.update(take=take, path=os.path.basename(path))
                RESULTS["clips"].setdefault(name, {"line": lines[name], "takes": []})["takes"].append(score)
                if name not in best or score["badness"] < best[name]["badness"]:
                    best[name] = score
            todo = [(n, l) for n, l in items if n not in best or not best[n]["ok"]]
            say("review", {"take": take, "failing": len(todo), "names": [n for n, _ in todo][:40]})
            save()
    except Exception as error:  # noqa: BLE001 - the takes reviewed so far are still delivered
        traceback.print_exc()
        RESULTS["retake_error"] = repr(error)[:400]
        say("retake_error", {"error": repr(error)[:300]})

    # 5. the chosen takes
    for name, _ in items:
        if name in best:
            RESULTS["clips"][name]["chosen"] = best[name]
            shutil.copyfile(os.path.join(TAKES, best[name]["path"]), os.path.join(REPORT, f"{name}.mp4.tmp"))
            os.replace(os.path.join(REPORT, f"{name}.mp4.tmp"), os.path.join(REPORT, f"{name}.mp4"))
    RESULTS["summary"] = {"clips": len(items), "chosen": len(best), "still_failing": [n for n, _ in items if n not in best or not best[n]["ok"]]}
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
