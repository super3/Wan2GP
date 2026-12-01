#!/usr/bin/env python3
"""Drift for December: the woodland Christmas fireplace as a looping clip, made the way the Thanksgiving hearth was (Nov 24,
drift_steer_box.py "clips"): MiniMax H3 FL2VA 33B, 1920x1088, 30 Euler steps, guidance 1, flow shift 12, BF16 weights, text
encoders and VAE, sdpa, no LoRA, no step skipping; 362 frames (15.08 s at 24 fps) that start and end on the still
(endless-tv-content/drift/christmas/drift_christmas_3_woodland.png), so the clip loops.
Seeds in order; each finished clip is /root/report/clip_woodland_<seed>_362.mp4 (libx264 crf 14, the sound copied).
Prints RESULT lines; writes /root/report/results.json.

    python drift_woodland_box.py --attention sdpa --profile 2 --verbose 1"""
import json
import os
import subprocess
import sys
import threading
import time
import traceback

ROOT, REPORT = "/root/Wan2GP", "/root/report"
CLI = sys.argv[1:]
ANCHOR = os.path.join(ROOT, "endless-tv-content", "drift", "christmas", "drift_christmas_3_woodland.png")
SEEDS = [int(s) for s in os.environ.get("DRIFT_SEEDS", "1001,1002").split(",")]
FRAMES = 362
OVERRIDES = "attention_mode='sdpa', transformer_quantization='bf16', text_encoder_quantization='bf16'"
CLIP_BASE = {"model_type": "minimax_h3_fl2va", "resolution": "1920x1088", "num_inference_steps": 30, "guidance_scale": 1.0,
             "guidance_phases": 1, "flow_shift": 12.0, "sample_solver": "euler", "skip_steps_cache_type": "", "activated_loras": [],
             "loras_multipliers": "", "prompt_enhancer": "", "video_prompt_type": "", "audio_prompt_type": "", "denoising_strength": 1.0,
             "sliding_window_size": 481, "sliding_window_overlap": 18, "sliding_window_discard_last_frames": 0,
             "overrides": OVERRIDES, "config": ",bf16"}  # Video VAE: BF16 (the full H3 VAE)

SCENE = ("a cozy cabin living room on a snowy Christmas-week evening, a stone fireplace with a lively fire on the left, its mantel "
         "dressed with pine boughs, pinecones, dried orange slices, a red and green plaid bow and two small wooden reindeer, a basket of "
         "birch logs and three black iron lanterns with lit candles on the hearth, an empty armchair with a cream knitted throw and a "
         "plaid blanket, a bowl of red berries and pinecones on a side table, a dim lamp, and a tall window on the right with "
         "snow-covered pine trees outside; lit only by the fire, the lantern candles and the dim lamps, with deep warm shadows, keeping "
         "exactly the low-key exposure and darkness of <Picture 1> the whole time, never brighter; the garland, the reindeer, the "
         "lanterns, the logs, the berries and the throws stay perfectly still; the fire sounds soft and warm: a gentle low roar with "
         "rounded, woody crackles, never sharp, hissing or fizzing")
SOUND = ("overall_soundscape: The warm, full sound of a wood fire in a quiet room, close and soft: the low, steady roar and flutter of "
         "the flames, with gentle, rounded wood crackles and soft pops that have a warm, woody body, spaced out and never sharp. Behind "
         "it, the deep, muffled hush of a snowy night. Everything stays at the same calm, even level from start to finish. No hiss, no "
         "fizz, no white noise or static, no wind, no bells, no music, no voices, no speech, no whispering, no breathing and no "
         "footsteps.\n"
         "non_diegetic_music: N/A")
RESULTS = {"clip_settings": dict(CLIP_BASE), "anchor": ANCHOR, "scene": SCENE, "sound": SOUND, "clips": {}}
r3 = lambda v: None if v is None else round(float(v), 3)  # noqa: E731


def clip_prompt(frames):
    end_s = f"{frames / 24:.2f}"
    return ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n"
            f"For the target video, at {end_s} seconds into the target video, <Picture 2> (from [Shot 1]) is fully referenced.\n"
            f"integrated_multimodal_description: [Shot 1] Continue directly from <Picture 1>, preserving everything in it: {SCENE}; "
            "the same warm, low-key lighting and exposure, and the exact framing. In the same static shot, the fire burns steadily the "
            "whole time: the flames sway and flicker continuously over glowing embers, firelight dances softly across the room, the "
            "small candle flames in the lanterns flicker gently, and snow keeps falling softly past the window onto the pine trees. "
            "The logs stay in place and nothing else in the room moves. The room stays empty: no people appear and no one speaks. "
            "The scene ends matching <Picture 2>. The camera does not move.\n" + SOUND)


def say(tag, payload):
    print("RESULT " + tag + " " + json.dumps(payload)[:3000], flush=True)


def save():
    json.dump(RESULTS, open(os.path.join(REPORT, "results.json"), "w"), indent=1)


def generate(session, settings, label=""):
    """Run one task; (result, wall seconds, seconds per denoising step). Prints a RESULT progress line at every denoising
    step (step, seconds per step, minutes left), so a long render shows where it is."""
    job = session.submit_task(settings)
    t0, marks, last = time.monotonic(), {}, [None]
    total = int(settings.get("num_inference_steps") or 0)

    def watch():
        for event in job.events.iter(timeout=2):
            data = event.data
            step, phase = getattr(data, "current_step", None), getattr(data, "phase", None)
            if step is None or (phase, step) == last[0]:
                continue
            last[0] = (phase, step)
            elapsed = time.monotonic() - t0
            marks.setdefault(phase, []).append((step, elapsed))
            points = marks[phase]
            if total and step and len(points) > 1 and points[-1][0] > points[0][0]:
                per = (points[-1][1] - points[0][1]) / (points[-1][0] - points[0][0])
                say("progress", {"clip": label, "phase": str(phase), "step": step, "of": total, "s_per_step": round(per, 1),
                                 "minutes_left": round(per * max(total - step, 0) / 60, 1), "elapsed_min": round(elapsed / 60, 1)})

    threading.Thread(target=watch, daemon=True).start()
    result = job.result()
    wall = time.monotonic() - t0
    denoise = max(marks.values(), key=len, default=[])
    per_step = (denoise[-1][1] - denoise[0][1]) / (denoise[-1][0] - denoise[0][0]) if len(denoise) > 1 and denoise[-1][0] > denoise[0][0] else None
    return result, wall, per_step


def main():
    os.makedirs(REPORT, exist_ok=True)
    os.chdir(ROOT)
    sys.path[:0] = [ROOT]
    if not os.path.isfile(ANCHOR):
        raise FileNotFoundError(ANCHOR)
    from shared.api import init

    session = init(root=ROOT, output_dir=os.path.join(ROOT, "outputs", "drift_woodland"), cli_args=CLI, console_output=False)
    session._ensure_runtime().module.server_config["audio_output_codec"] = "aac_320"
    RESULTS["prompt"] = clip_prompt(FRAMES)
    for seed in SEEDS:
        key = f"woodland_{seed}_{FRAMES}"
        record = RESULTS["clips"][key] = {"seed": seed}
        try:
            result, wall, per_step = generate(session, {**CLIP_BASE, "prompt": clip_prompt(FRAMES), "video_length": FRAMES, "seed": seed,
                                                       "image_prompt_type": "SE", "image_start": ANCHOR, "image_end": ANCHOR}, key)
            record.update(ok=result.success, wall_s=r3(wall), step_s=r3(per_step), errors=[str(e)[:300] for e in result.errors][:2])
            if result.success:
                out = os.path.join(REPORT, f"clip_{key}.mp4")
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", result.generated_files[-1], "-c:v", "libx264", "-crf", "14",
                                "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", out + ".tmp.mp4"],
                               capture_output=True, text=True, check=True)
                os.replace(out + ".tmp.mp4", out)
                record["bytes"] = os.path.getsize(out)
        except Exception as error:  # noqa: BLE001 - one seed failing leaves the next
            traceback.print_exc()
            record["error"] = repr(error)[:400]
        say(f"clip.{key}", record)
        save()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - reported
        traceback.print_exc()
        RESULTS["error"] = repr(error)[:400]
        save()
    print("RESULT DONE " + json.dumps({"error": RESULTS.get("error")}), flush=True)
