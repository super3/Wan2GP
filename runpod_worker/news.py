"""Riverside Today on the serverless worker: one day's news segment as one job.

The same render the pod script does (``endless-tv-content/news/live/news_render_box.py`` on
``feature/endless-tv-content``), so the two must not drift apart:

* **Tones (issue #21).** Every line carries a tone (``lines.tones``, one per line of the airing: the Today
  opening, the body, the Today sign-off), and the anchor's face follows it: ``serious`` never smiles,
  ``neutral`` is calm and does not smile, ``light`` smiles. Clips start and end on the warm still (a
  closed smile) only where every clip meeting there is light, on the neutral still everywhere else. A
  lines file without tones is refused unless ``options.legacy`` is set.
* **Rotating frames (issue #23, ``options.rotate``).** Boundaries follow the 9-clip cycle A A A B B C C D D,
  where A is the still the tones call for and B, C and D are the resting frames ``rest_b`` / ``rest_c`` /
  ``rest_d``; where every clip meeting at a boundary is light, the warm still wins.
* **Sessions.** Consecutive clips with the same start and end frames render in one H3 Live session
  (``plugins/h3_live``), seed ``seed + 1000 * take + position``.
* **Review.** Every clip is scored: background drift, flashes and spots in 16x16 blocks outside the anchor,
  and the word error rate of a Whisper (small.en, on the CPU) transcript against the line. A clip passes at
  ``badness <= 1``; the ones that fail are rendered again, up to ``options.retries`` times, and each clip
  keeps its best take.

Request (``input``)::

    {"workflow": "news",
     "lines":   {"date": "2026-12-04", "opening": {"Today": [...]}, "body": [...], "signoff": {"Today": [...]},
                 "tones": ["light", ...]},                         # news_lines.json, as it is
     "stills":  {"warm": <media>, "neutral": <media>,              # rest_b / rest_c / rest_d with rotate
                 "rest_b": <media>, "rest_c": <media>, "rest_d": <media>},
     "options": {"rotate": false, "only": ["news_005"], "retries": 2, "seed": 42, "legacy": false,
                 "drift_max": 9, "flash_max": 30, "spot_max": 40, "wer_max": 0.25, "require_speech": false},
     "output":  {"mode": "volume"},                                # or rp_bucket; one object per clip
     "runtime": {"timeout_s": 3600}}

``<media>`` is any media spec ``input.media`` takes (``{"b64": ...}``, ``{"volume": "news/anchor.png"}``).
Nothing here imports torch, wgp or whisper at import time: the planning and the retake loop are CPU-tested."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from runpod_worker.errors import BACKEND_FATAL, BAD_REQUEST, WorkerError

TONES = ("serious", "neutral", "light")
FACE = {"serious": "a serious, composed expression, never smiling",
        "neutral": "a calm, neutral expression, without smiling",
        "light": "a warm, friendly smile"}
CYCLE = "AAABBCCDD"  # the frame at boundary b of a run (the end of its clip b, the start of clip b + 1)
REST = {"B": "rest_b", "C": "rest_c", "D": "rest_d"}
FRAMES, RESOLUTION, FPS = 124, "832x480", 24
END_S = f"{FRAMES / FPS:.2f}"  # 5.17
ANCHORS = ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n"
           f"For the target video, at {END_S} seconds into the target video, <Picture 2> (from [Shot 1]) is fully referenced.\n")
KEEP = ("Continue directly from <Picture 1>, preserving the news anchor, her shoulder-length natural curls, the emerald green blazer "
        "over a cream blouse, the small pearl earrings, the papers on the anchor desk and the studio behind her with the city skyline "
        "on the video wall.")
STILL_SET = ("The camera never moves or zooms, and nothing in the background moves: the video wall behind her shows a still photograph "
             "of the river, the bridge and the city skyline at dusk.")
SOUND = "overall_soundscape: Quiet television studio room tone and her clear, close-miked voice.\nnon_diegetic_music: N/A"
DEFAULTS = {"rotate": False, "only": [], "retries": 2, "seed": 42, "legacy": False, "drift_max": 9.0, "flash_max": 30.0,
            "spot_max": 40.0, "wer_max": 0.25, "require_speech": False}
MAX_CLIPS = 400


def prompt(line: str, tone: str | None = None, end_warm: bool = True) -> str:
    """A clip's prompt. tone None: the old prompt (legacy). end_warm: the clip ends on the warm still."""
    if tone is None:
        return (ANCHORS + f"integrated_multimodal_description: [Shot 1] {KEEP} In a static medium shot from a locked-off camera on a tripod, "
                f"she looks straight into the camera with a calm, composed expression and says (S1) <d>[English] {line}</d> She then settles "
                f"back into the same composed pose, matching <Picture 2> at the end. {STILL_SET}\n{SOUND}")
    rest = "a gentle closed-mouth smile" if end_warm else "a calm, composed face, her lips closed and not smiling"
    return (ANCHORS + f"integrated_multimodal_description: [Shot 1] {KEEP} In a static medium shot from a locked-off camera on a tripod, "
            f"she looks straight into the camera with {FACE[tone]}, and says (S1) <d>[English] {line}</d> She then settles back into the "
            f"same pose with {rest}, matching <Picture 2> at the end. {STILL_SET}\n{SOUND}")


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------


@dataclass
class NewsRequest:
    clips: list[tuple[str, str, str | None]]  # the whole airing: (name, line, tone)
    items: list[tuple[str, str, str | None]]  # the clips to render (all, or options.only)
    first: int  # the airing index of items[0]
    stills: dict[str, Any]  # name -> media spec
    options: dict[str, Any]
    output: dict[str, Any] = field(default_factory=dict)
    date: str | None = None
    warnings: list[str] = field(default_factory=list)


def _bad(message: str, *details: str) -> WorkerError:
    return WorkerError(BAD_REQUEST, message, details=list(details))


def _text_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise _bad(f"lines.{label} must be a list of non-empty strings")
    return [v.strip() for v in value]


def parse_request(job_input: Mapping[str, Any]) -> NewsRequest:
    """Validate a news job on the CPU, before anything loads. Raises bad_request."""
    lines = job_input.get("lines")
    if not isinstance(lines, Mapping):
        raise _bad("input.lines must be the day's news_lines.json object")
    try:
        airing = (_text_list(lines["opening"]["Today"], "opening.Today") + _text_list(lines["body"], "body")
                  + _text_list(lines["signoff"]["Today"], "signoff.Today"))
    except (KeyError, TypeError):
        raise _bad("input.lines needs opening.Today, body and signoff.Today") from None
    if not airing or len(airing) > MAX_CLIPS:
        raise _bad(f"an airing has 1 to {MAX_CLIPS} lines, got {len(airing)}")

    raw = job_input.get("options") or {}
    if not isinstance(raw, Mapping):
        raise _bad("input.options must be an object")
    unknown = sorted(set(raw) - set(DEFAULTS))
    if unknown:
        raise _bad(f"unknown options {unknown}", f"known: {sorted(DEFAULTS)}")
    options = dict(DEFAULTS)
    for key, value in raw.items():
        default = DEFAULTS[key]
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise _bad(f"options.{key} must be true or false")
        elif isinstance(default, int):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= (10 if key == "retries" else 999_999_999):
                raise _bad(f"options.{key} must be a whole number in range")
        elif isinstance(default, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise _bad(f"options.{key} must be a positive number")
            value = float(value)
        elif not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise _bad(f"options.{key} must be a list of clip names")
        options[key] = value

    tones = lines.get("tones")
    if tones is None and not options["legacy"]:
        raise _bad("lines has no tones (issue #21): tag every line serious, neutral or light, or set options.legacy")
    if tones is not None:
        if not isinstance(tones, list) or len(tones) != len(airing) or any(t not in TONES for t in tones):
            raise _bad(f"lines.tones must give one of {list(TONES)} for each of the {len(airing)} lines",
                       f"got {len(tones) if isinstance(tones, list) else type(tones).__name__}")
    clips = [(f"news_{i:03d}", line, None if options["legacy"] else tones[i - 1]) for i, line in enumerate(airing, 1)]

    only = options["only"]
    missing = sorted(set(only) - {name for name, _, _ in clips})
    if missing:
        raise _bad(f"options.only names clips this airing does not have: {missing[:10]}")
    items = [clip for clip in clips if not only or clip[0] in only]
    first = clips.index(items[0])
    if options["rotate"] and clips[first:first + len(items)] != items:
        raise _bad("options.rotate needs options.only to be a run of consecutive clips (the cycle starts at its first clip)")

    stills = job_input.get("stills")
    if not isinstance(stills, Mapping):
        raise _bad("input.stills must name the anchor stills: warm and neutral (and rest_b, rest_c, rest_d with rotate)")
    need = {"warm"} | ({"neutral"} if not options["legacy"] else set()) | (set(REST.values()) if options["rotate"] else set())
    absent = sorted(need - {k for k, v in stills.items() if v})
    if absent:
        raise _bad(f"input.stills is missing {absent}")
    extra = sorted(set(stills) - {"warm", "neutral", *REST.values()})
    if extra:
        raise _bad(f"unknown stills {extra}")

    output = job_input.get("output") or {}
    if not isinstance(output, Mapping):
        raise _bad("input.output must be an object")
    mode = str(output.get("mode") or "auto").lower()
    if mode in ("base64", "b64", "inline", "presigned", "put", "presigned_url"):
        raise _bad(f"output mode {mode!r} carries one file; a news job delivers one object per clip",
                   "use volume or rp_bucket (or auto with one of them in WANGP_OUTPUT_CHAIN)")
    return NewsRequest(clips=clips, items=items, first=first, stills={k: v for k, v in stills.items() if k in need},
                       options=options, output=dict(output), date=lines.get("date") if isinstance(lines.get("date"), str) else None)


# ---------------------------------------------------------------------------
# The plan: every clip's start and end frame and prompt
# ---------------------------------------------------------------------------


def still_at(clips: Sequence[tuple[str, str, str | None]], j: int, legacy: bool) -> str:
    """The still at airing boundary j (before airing clip j, 0-based; len(clips) is the end): warm where every clip
    meeting there is light, neutral elsewhere (warm throughout for legacy)."""
    if legacy:
        return "warm"
    near = [clips[i][2] for i in (j - 1, j) if 0 <= i < len(clips)]
    return "warm" if all(t == "light" for t in near) else "neutral"


def boundary_frames(req: NewsRequest) -> list[str]:
    """The still name at each boundary of the run (len(items) + 1 of them)."""
    out = []
    for b in range(len(req.items) + 1):
        still = still_at(req.clips, req.first + b, req.options["legacy"])
        letter = CYCLE[b % len(CYCLE)] if req.options["rotate"] else "A"
        out.append(REST[letter] if letter != "A" and still != "warm" else still)  # the warm still wins where both are light
    return out


def plan(req: NewsRequest, paths: Mapping[str, str]) -> list[dict[str, Any]]:
    """[{name, line, tone, position, start, end, start_still, end_still, prompt}] in airing order."""
    bounds = boundary_frames(req)
    items = []
    for position, (name, line, tone) in enumerate(req.items):
        start, end = bounds[position], bounds[position + 1]
        items.append({"name": name, "line": line, "tone": tone, "position": position, "start_still": start, "end_still": end,
                      "start": paths[start], "end": paths[end], "prompt": prompt(line, tone, end_warm=end == "warm")})
    return items


def sessions(todo: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """Consecutive clips with the same start and end frames share a live session."""
    groups: list[list[Mapping[str, Any]]] = []
    for item in todo:
        last = groups[-1][-1] if groups else None
        if last is not None and (last["start"], last["end"], last["position"] + 1) == (item["start"], item["end"], item["position"]):
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def task(model_type: str, text: str, seed: int, start: str, end: str) -> dict[str, Any]:
    return {"model_type": model_type, "prompt": text, "resolution": RESOLUTION, "video_length": FRAMES, "seed": seed,
            "image_prompt_type": "SE", "image_start": start, "image_end": end, "video_prompt_type": "", "audio_prompt_type": "",
            "batch_size": 1, "repeat_generation": 1, "image_mode": 0}


# ---------------------------------------------------------------------------
# Review
# ---------------------------------------------------------------------------

W, H, B = 832, 480, 16


def _masks():
    import numpy as np

    mask = np.ones((H // B, W // B), bool)
    mask[64 // B:(420 + B - 1) // B, 240 // B:(600 + B - 1) // B] = False  # the anchor's box; the rest is background
    spot = mask.copy()
    spot[420 // B:, 240 // B:(600 + B - 1) // B] = False  # and the desk in front of her, where her hands move
    return mask, spot


def background_scores(frames) -> tuple[float, float, float]:
    """(drift, flash, spot) of grey frames [t, H, W]: the largest mean change of the background from the first frame,
    the 99.9th percentile of frame-to-frame change, the largest change of one block outside the desk."""
    import numpy as np

    mask, spot_mask = _masks()
    f = np.asarray(frames, np.float32)

    def blocks(a):
        return a.reshape(H // B, B, W // B, B).mean(axis=(1, 3))

    step = np.stack([blocks(np.abs(f[t] - f[t - 1]))[mask] for t in range(1, len(f))])
    change = np.stack([blocks(np.abs(f[t] - f[0])) for t in range(len(f))])
    return float(change[:, mask].mean(axis=1).max()), float(np.percentile(step, 99.9)), float(change[:, spot_mask].max())


def background(path: str) -> tuple[float, float, float]:
    import numpy as np

    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return background_scores(np.frombuffer(raw, np.uint8).reshape(-1, H, W))


def word_error_rate(ref: Sequence[str], hyp: Sequence[str]) -> float:
    d = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(hyp)] / max(1, len(ref))


class Speech:
    """Whisper small.en on the CPU (on the GPU it takes memory the video model's VRAM manager counted on); one per
    process. ``error`` says why it is unavailable (the background check still runs)."""

    _shared: "Speech | None" = None

    def __init__(self) -> None:
        self.model, self.error = None, None
        try:
            import whisper
            from whisper.normalizers import EnglishTextNormalizer

            self.model = whisper.load_model(os.environ.get("NEWS_WHISPER_MODEL", "small.en"), device="cpu",
                                            download_root=os.environ.get("NEWS_WHISPER_DIR") or None)
            self.norm = EnglishTextNormalizer()
        except Exception as error:  # noqa: BLE001 - reported, and the review goes on without speech
            self.error = f"{type(error).__name__}: {error}"[:300]

    @classmethod
    def shared(cls) -> "Speech":
        if cls._shared is None or cls._shared.model is None:
            cls._shared = cls()
        return cls._shared

    def wer(self, path: str, line: str) -> tuple[float | None, str | None]:
        if self.model is None:
            return None, None
        heard = self.model.transcribe(path, language="en", fp16=False, temperature=0.0)["text"].strip()
        return word_error_rate(self.norm(line).split(), self.norm(heard).split()), heard


def _r3(x: Any) -> Any:
    return round(x, 3) if isinstance(x, float) else x


def score(drift: float, flash: float, spot: float, wer: float | None, options: Mapping[str, Any]) -> dict[str, Any]:
    bad = max(drift / options["drift_max"], flash / options["flash_max"], spot / options["spot_max"], (wer or 0) / options["wer_max"])
    return {"drift": _r3(drift), "flash": _r3(flash), "spot": _r3(spot), "wer": _r3(wer), "badness": _r3(bad), "ok": bad <= 1}


# ---------------------------------------------------------------------------
# Render, review, retake
# ---------------------------------------------------------------------------

RunSession = Callable[[list[Mapping[str, Any]], int, int], dict[str, str]]  # (group, seed, take) -> {name: clip path}
Review = Callable[[str, Mapping[str, Any]], dict[str, Any]]  # (clip path, item) -> score


def render(items: Sequence[Mapping[str, Any]], run_session: RunSession, review: Review, options: Mapping[str, Any],
           results: dict[str, Any], *, out_of_time: Callable[[], bool] = lambda: False,
           progress: Callable[[dict[str, Any]], None] = lambda _: None) -> dict[str, dict[str, Any]]:
    """Renders, reviews and retakes; returns each clip's best take ({..score, take, path}). Stops early (keeping what
    it has) when out_of_time() says so before a session."""
    best: dict[str, dict[str, Any]] = {}
    todo = list(items)
    for take in range(options["retries"] + 1):
        if not todo:
            break
        for group in sessions(todo):
            if out_of_time():
                results["stopped"] = "out of time"
                return best
            seed = options["seed"] + 1000 * take + group[0]["position"]
            takes = run_session(list(group), seed, take)
            for item in group:
                name = item["name"]
                if name not in takes:
                    continue
                result = review(takes[name], item)
                result.update(take=take, path=takes[name])
                results["clips"][name]["takes"].append({k: v for k, v in result.items() if k != "path"})
                if name not in best or result["badness"] < best[name]["badness"]:
                    best[name] = result
            progress({"phase": "news", "take": take, "rendered": len(best), "clips": len(items),
                      "passing": sum(1 for r in best.values() if r["ok"])})
        todo = [item for item in items if item["name"] not in best or not best[item["name"]]["ok"]]
        results["reviews"].append({"take": take, "failing": [item["name"] for item in todo]})
    return best


def new_results(req: NewsRequest, items: Sequence[Mapping[str, Any]], model_type: str) -> dict[str, Any]:
    return {"date": req.date, "model_type": model_type, "options": dict(req.options), "sessions": [], "reviews": [],
            "boundaries": [items[0]["start_still"]] + [item["end_still"] for item in items] if items else [],
            "clips": {item["name"]: {"line": item["line"], "tone": item["tone"], "start": item["start_still"], "end": item["end_still"],
                                     "takes": []} for item in items}}


# ---------------------------------------------------------------------------
# On the GPU: H3 Live sessions through engine.run
# ---------------------------------------------------------------------------

_INSTALLED: dict[str, Any] = {}


def live_module(root: str | None = None):
    """plugins/h3_live's live module, installed on the H3 pipeline once per process, with a text-encoder cache that
    holds every prompt of a segment (the retakes reuse them)."""
    if "live" in _INSTALLED:
        return _INSTALLED["live"]
    root = root or os.environ.get("WANGP_ROOT") or str(Path(__file__).resolve().parents[1])
    plugins = os.path.join(root, "plugins")
    if plugins not in sys.path:
        sys.path.insert(0, plugins)
    from h3_live import live  # noqa: PLC0415 - needs WanGP loaded
    from models.minimax_h3.pipeline import MiniMaxH3Pipeline  # noqa: PLC0415

    problems = live.install(MiniMaxH3Pipeline)
    if problems:
        raise RuntimeError(f"H3 Live did not install on this WanGP: {problems}")
    original = MiniMaxH3Pipeline._encode_prompt

    def encode(self, text, presentation):
        self.text_encoder_cache.max_size_bytes = max(self.text_encoder_cache.max_size_bytes, 24 << 30)
        return original(self, text, presentation)

    MiniMaxH3Pipeline._encode_prompt = encode
    _INSTALLED["live"] = live
    return live


def session_runner(live: Any, run: Callable[..., Any], model_type: str, takes_dir: Path, results: dict[str, Any],
                   budget_left: Callable[[], float], **run_kwargs: Any) -> RunSession:
    """A RunSession on WanGP: one live session per group, run through ``run`` (engine.run: the job lock, the budget,
    cancellation), the clips copied to takes_dir as <name>_t<take>.mp4."""

    def run_session(group: list[Mapping[str, Any]], seed: int, take: int) -> dict[str, str]:
        prompts = [item["prompt"] for item in group]
        live.configure(live.LiveSettings(enabled=True, prompts=prompts, clips=len(prompts), encoder="auto", pre_encode_prompts=False,
                                         steady_vram_preload=True, cache_image_encodes=True))
        t0 = time.monotonic()
        try:
            outcome = run(task(model_type, prompts[0], seed, group[0]["start"], group[0]["end"]), budget_s=max(60.0, budget_left()),
                          **run_kwargs)
        finally:
            live.configure(None)
        st = live.STATE.get("last_session")
        out: dict[str, str] = {}
        summary: dict[str, Any] = {}
        if st is not None:
            summary = st.summary()
            for record in st.records:
                i = record.get("clip")
                if i is None or i >= len(group) or record.get("error") or not record.get("mp4"):
                    continue
                dst = takes_dir / f"{group[i]['name']}_t{take}.mp4"
                shutil.copyfile(os.path.join(st.dir, record["mp4"]), dst)
                out[group[i]["name"]] = str(dst)
            shutil.rmtree(st.dir, ignore_errors=True)
        if getattr(outcome, "poisoned", False):
            raise WorkerError(BACKEND_FATAL, "WanGP did not stop after a cancel; the worker must be replaced",
                              retryable=True, recycle=True)
        for path in getattr(outcome, "files", None) or []:
            try:
                os.unlink(path)
            except OSError:
                pass
        info = {"take": take, "seed": seed, "clips": [item["name"] for item in group], "rendered": len(out),
                "ok": bool(getattr(outcome, "success", False)), "wall_s": round(time.monotonic() - t0, 3),
                **{k: summary.get(k) for k in ("cycle_s", "realtime_x", "encoder")}}
        if getattr(outcome, "timed_out", False) or getattr(outcome, "cancelled", False):
            info["stopped"] = "timed out" if getattr(outcome, "timed_out", False) else "cancelled"
        results["sessions"].append(info)
        return out

    return run_session


def run_job(req: NewsRequest, stills: Mapping[str, str], *, model_type: str, run: Callable[..., Any], work_dir: Path,
            budget_s: float, progress: Callable[[dict[str, Any]], None] = lambda _: None,
            cancelled: Callable[[], bool] = lambda: False, speech: Speech | None = None, live: Any = None,
            **run_kwargs: Any) -> tuple[dict[str, Any], dict[str, str]]:
    """Render a segment. Returns (results, {name: chosen clip path}); the paths are under work_dir."""
    started = time.monotonic()
    takes_dir = work_dir / "takes"
    takes_dir.mkdir(parents=True, exist_ok=True)
    items = plan(req, stills)
    results = new_results(req, items, model_type)
    live = live if live is not None else live_module()
    speech = speech if speech is not None else Speech.shared()
    if speech.model is None:
        results["speech_error"] = speech.error
        if req.options["require_speech"]:
            raise WorkerError(BAD_REQUEST, "the speech check is unavailable and options.require_speech is set",
                              details=[str(speech.error)])

    def review(path: str, item: Mapping[str, Any]) -> dict[str, Any]:
        drift, flash, spot = background(path)
        wer, heard = speech.wer(path, item["line"])
        return {**score(drift, flash, spot, wer, req.options), "heard": heard}

    def budget_left() -> float:
        return budget_s - (time.monotonic() - started)

    def out_of_time() -> bool:
        return cancelled() or budget_left() < 60

    runner = session_runner(live, run, model_type, takes_dir, results, budget_left, **run_kwargs)
    best = render(items, runner, review, req.options, results, out_of_time=out_of_time, progress=progress)
    chosen = {}
    for item in items:
        name = item["name"]
        if name in best:
            results["clips"][name]["chosen"] = {k: v for k, v in best[name].items() if k != "path"}
            chosen[name] = best[name]["path"]
    results["summary"] = {"clips": len(items), "chosen": len(chosen),
                          "still_failing": [i["name"] for i in items if i["name"] not in best or not best[i["name"]]["ok"]],
                          "rest_frames": sum(1 for b in results["boundaries"] if b.startswith("rest_")),
                          "wall_s": round(time.monotonic() - started, 1)}
    (work_dir / "results.json").write_text(json.dumps(results, indent=1))
    return results, chosen
