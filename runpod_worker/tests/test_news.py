"""The news workflow (``runpod_worker/news.py``) on the CPU: validation, the plan (tones, stills,
rotating frames), the retake loop, the review maths, and a whole job through ``handler.run_job``
with a fake H3 Live and a fake engine."""
# ruff: noqa: F811 - the handler harness fixture is a parameter here
from __future__ import annotations

import base64
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from runpod_worker import engine, news
from runpod_worker.errors import BAD_REQUEST, WorkerError
from runpod_worker.tests.test_handler import MP4_BYTES, PNG_BYTES, h  # noqa: F401

# The first 12 clips of the Dec 4 airing: their tones, as tagged in news_lines.json.
DEC4_TONES = ["light", "light", "neutral", "neutral", "serious", "serious", "neutral", "light", "neutral", "neutral", "neutral", "neutral"]
PNG = {"b64": base64.b64encode(PNG_BYTES).decode()}


def lines(tones=DEC4_TONES, extra=("neutral",)):
    """An airing: 2 opening lines, the body, 1 sign-off line (the tones cover all of them)."""
    tones = list(tones) + list(extra)
    n = len(tones)
    texts = [f"Line number {i}." for i in range(1, n + 1)]
    return {"date": "2026-12-04", "opening": {"Today": texts[:2]}, "body": texts[2:-1], "signoff": {"Today": texts[-1:]}, "tones": tones}


def news_input(**options):
    stills = {"warm": PNG, "neutral": PNG}
    return {"workflow": "news", "lines": lines(), "stills": stills, "options": options, "output": {"mode": "volume"}}


def paths():
    return {name: f"/stills/{name}.png" for name in ("warm", "neutral")}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_a_valid_request():
    req = news.parse_request(news_input())
    assert len(req.clips) == 13 and req.items == req.clips
    assert req.clips[0] == ("news_001", "Line number 1.", "light")
    assert req.options["retries"] == 2
    assert set(req.stills) == {"warm", "neutral"}


@pytest.mark.parametrize("change, words", [
    (lambda r: r["lines"].pop("tones"), "no tones"),
    (lambda r: r["lines"]["tones"].pop(), "one of"),
    (lambda r: r["lines"]["tones"].__setitem__(0, "happy"), "one of"),
    (lambda r: r["lines"].pop("body"), "opening.Today, body"),
    (lambda r: r["stills"].pop("neutral"), "missing ['neutral']"),
    (lambda r: r["stills"].__setitem__("extra", PNG), "unknown stills"),
    (lambda r: r["options"].__setitem__("speed", 2), "unknown options"),
    (lambda r: r["options"].__setitem__("retries", 11), "retries"),
    (lambda r: r["options"].__setitem__("legacy", "yes"), "true or false"),
    (lambda r: r["options"].__setitem__("only", ["news_099"]), "does not have"),
    (lambda r: r.__setitem__("output", {"mode": "presigned"}), "one object per clip"),
    (lambda r: r.__setitem__("output", {"mode": "base64"}), "at most 4 clips a job"),
])
def test_bad_requests_are_refused(change, words):
    request = news_input()
    change(request)
    with pytest.raises(WorkerError) as excinfo:
        news.parse_request(request)
    assert excinfo.value.code == BAD_REQUEST
    assert words in excinfo.value.message


def test_base64_carries_a_few_clips():
    """With no volume and no bucket, a segment goes as several small jobs whose clips ride inside the result."""
    request = news_input(only=["news_002", "news_003", "news_004"])
    request["output"] = {"mode": "base64"}
    req = news.parse_request(request)
    assert [name for name, _, _ in req.items] == ["news_002", "news_003", "news_004"]
    bounds = news.clip_stills(req)  # the stills still follow each clip's place in the whole airing
    assert bounds == [news.still_at(req.clips, j, False) and (news.still_at(req.clips, j, False), news.still_at(req.clips, j + 1, False))
                      for j in (1, 2, 3)]


def test_legacy_needs_no_tones_and_no_neutral_still():
    request = news_input(legacy=True)
    request["lines"].pop("tones")
    request["stills"].pop("neutral")
    req = news.parse_request(request)
    assert all(tone is None for _, _, tone in req.clips)
    assert "Line number 3." in news.plan(req, paths())[2]["prompt"]


def test_rotate_is_gone():
    """The rotating frames trial (issue #23) was dropped: the option and the resting stills are refused."""
    with pytest.raises(WorkerError, match="unknown options"):
        news.parse_request(news_input(rotate=True))
    request = news_input()
    request["stills"]["rest_b"] = PNG
    with pytest.raises(WorkerError, match="unknown stills"):
        news.parse_request(request)


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


def test_tones_choose_the_stills():
    """The warm still only where every clip meeting there is light (issue #21)."""
    req = news.parse_request(news_input())
    assert news.clip_stills(req) == [("warm", "warm"), ("warm", "neutral")] + [("neutral", "neutral")] * 11


def test_a_retake_of_some_clips_joins_its_neighbours():
    req = news.parse_request(news_input(only=["news_002", "news_008"]))
    items = news.plan(req, paths())
    assert [(i["name"], i["start_still"], i["end_still"]) for i in items] == [
        ("news_002", "warm", "neutral"), ("news_008", "neutral", "neutral")]


def test_prompts_follow_the_tone():
    items = {i["name"]: i for i in news.plan(news.parse_request(news_input()), paths())}
    assert "a warm, friendly smile" in items["news_001"]["prompt"]
    assert "a gentle closed-mouth smile" in items["news_001"]["prompt"]  # ends on the warm still
    assert "never smiling" in items["news_005"]["prompt"]
    assert "her lips closed and not smiling" in items["news_005"]["prompt"]
    assert "without smiling" in items["news_003"]["prompt"]
    assert "<d>[English] Line number 5.</d>" in items["news_005"]["prompt"]
    assert items["news_001"]["start"] == "/stills/warm.png" and items["news_005"]["end"] == "/stills/neutral.png"


def test_sessions_group_runs_with_the_same_frames():
    items = news.plan(news.parse_request(news_input()), paths())
    groups = news.sessions(items)
    assert [[i["name"] for i in g] for g in groups] == [["news_001"], ["news_002"], [f"news_{i:03d}" for i in range(3, 14)]]
    assert [[i["name"] for i in g] for g in news.sessions([items[3], items[5], items[6]])] == [["news_004"], ["news_006", "news_007"]]


# ---------------------------------------------------------------------------
# Review maths
# ---------------------------------------------------------------------------


BACKGROUND_CHECK = """
import numpy as np
from runpod_worker import news
still = np.zeros((10, news.H, news.W), np.uint8)
assert news.background_scores(still) == (0.0, 0.0, 0.0)
anchor = still.copy(); anchor[5:, 100:300, 300:500] = 200             # inside her box
assert news.background_scores(anchor) == (0.0, 0.0, 0.0)
boat = still.copy(); boat[5:, 16:32, 16:32] = 160                     # one block of the sky
drift, flash, spot = news.background_scores(boat)
assert spot == 160.0 and 0 < drift < 1 and flash == 0, (drift, flash, spot)   # one change, not a flashing light
blink = still.copy(); blink[::2, 0:64, 0:64] = 160                    # a 4x4-block light, on and off
assert news.background_scores(blink)[1] == 160.0
print("ok")
"""


def test_background_scores_see_motion_outside_the_anchor_only():
    """In a subprocess: this test session must stay numpy-free (test_config_module_is_cpu_only)."""
    if importlib.util.find_spec("numpy") is None:
        pytest.skip("numpy is not installed")
    done = subprocess.run([sys.executable, "-c", BACKGROUND_CHECK], cwd=Path(__file__).resolve().parents[2],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr[-2000:]


def test_word_error_rate():
    assert news.word_error_rate("a b c d".split(), "a b c d".split()) == 0
    assert news.word_error_rate("a b c d".split(), "a x c".split()) == 0.5
    assert news.word_error_rate([], ["a"]) == 1


def test_badness_is_the_worst_measure():
    options = dict(news.DEFAULTS)
    assert news.score(4.5, 3, 4, 0, options) == {"drift": 4.5, "flash": 3, "spot": 4, "wer": 0, "badness": 0.5, "ok": True}
    assert news.score(1, 1, 1, 0.5, options)["badness"] == 2.0
    assert news.score(1, 1, 1, None, options)["ok"] is True  # no speech check: background only


# ---------------------------------------------------------------------------
# The retake loop
# ---------------------------------------------------------------------------


def test_failing_clips_are_retaken_and_the_best_take_kept():
    req = news.parse_request(news_input(retries=2))
    items = news.plan(req, paths())
    results = news.new_results(req, items, "m")
    calls = []

    def run_session(group, seed, take):
        calls.append(([i["name"] for i in group], seed, take))
        return {i["name"]: f"/takes/{i['name']}_t{take}.mp4" for i in group}

    def review(path, item):
        bad = {("news_004", 0): 3.0, ("news_004", 1): 1.5, ("news_004", 2): 2.0}.get((item["name"], int(path[-5])), 0.5)
        return {"badness": bad, "ok": bad <= 1}

    best = news.render(items, run_session, review, req.options, results)
    assert calls[:3] == [(["news_001"], 42, 0), (["news_002"], 43, 0), ([f"news_{i:03d}" for i in range(3, 14)], 44, 0)]
    assert calls[3:] == [(["news_004"], 1045, 1), (["news_004"], 2045, 2)]
    assert best["news_004"]["take"] == 1 and best["news_004"]["path"] == "/takes/news_004_t1.mp4"
    assert len(results["clips"]["news_004"]["takes"]) == 3
    assert results["reviews"][-1] == {"take": 2, "failing": ["news_004"]}


def test_running_out_of_time_keeps_what_is_done():
    req = news.parse_request(news_input())
    items = news.plan(req, paths())
    results = news.new_results(req, items, "m")
    sessions_run = []

    def run_session(group, seed, take):
        sessions_run.append(group[0]["name"])
        return {i["name"]: "x_t0.mp4" for i in group}

    best = news.render(items, run_session, lambda p, i: {"badness": 0, "ok": True}, req.options, results,
                       out_of_time=lambda: len(sessions_run) >= 2)
    assert sessions_run == ["news_001", "news_002"] and set(best) == {"news_001", "news_002"}
    assert results["stopped"] == "out of time"


# ---------------------------------------------------------------------------
# A whole job through handler.run_job
# ---------------------------------------------------------------------------


class FakeLive:
    """plugins/h3_live's live module, as the news job uses it."""

    def __init__(self, root: Path):
        self.root, self.settings, self.STATE = root, None, {}
        self.LiveSettings = lambda **kw: types.SimpleNamespace(**kw)
        self.sessions = 0

    def configure(self, settings):
        self.settings = settings

    def session(self, task):
        """What a live session leaves behind: one MP4 per prompt in its folder."""
        self.sessions += 1
        folder = self.root / f"session_{self.sessions}"
        folder.mkdir(parents=True)
        records = []
        for i, _ in enumerate(self.settings.prompts):
            (folder / f"clip_{i:03d}.mp4").write_bytes(MP4_BYTES)
            records.append({"clip": i, "mp4": f"clip_{i:03d}.mp4"})
        self.STATE["last_session"] = types.SimpleNamespace(dir=str(folder), records=records,
                                                           summary=lambda: {"cycle_s": 4.8, "realtime_x": 1.07, "encoder": "x264"})


class FakeSpeech:
    model, error = object(), None

    def wer(self, path, line):
        return 0.0, line


@pytest.fixture()
def newsroom(h, monkeypatch, tmp_path):
    monkeypatch.setenv("WANGP_MODEL_TYPE", "minimax_h3_fl2va_pruned_pi_dwd_2step")
    from runpod_worker import config as C

    monkeypatch.setattr(C, "CONFIG", C.WorkerConfig())
    live = FakeLive(tmp_path / "live")
    monkeypatch.setattr(news, "live_module", lambda root=None: live)
    monkeypatch.setattr(news.Speech, "shared", classmethod(lambda cls: FakeSpeech()))
    scores = {}
    monkeypatch.setattr(news, "background", lambda path: scores.get(Path(path).name, (2.0, 5.0, 8.0)))

    def run(settings, **kwargs):
        h.run_calls.append(dict(settings))
        live.session(settings)
        return engine.RunOutcome(result=types.SimpleNamespace(success=True, generated_files=()), gen_s=30.0)

    monkeypatch.setattr(engine, "run", run)
    return types.SimpleNamespace(h=h, live=live, scores=scores)


def test_a_news_job_end_to_end(newsroom):
    h = newsroom.h
    newsroom.scores["news_005_t0.mp4"] = (20.0, 5.0, 8.0)  # drifts: retaken once
    response = h.submit(news_input(), job_id="news-1204")
    assert response["status"] == "completed", response
    assert response["workflow"] == "news" and response["complete"] is True and response["date"] == "2026-12-04"
    assert response["summary"]["chosen"] == 13 and response["summary"]["still_failing"] == []
    assert sorted(response["clips"]) == [f"news_{i:03d}" for i in range(1, 14)]
    clip = response["clips"]["news_005"]
    assert clip["transport"] == "volume" and clip["tone"] == "serious" and clip["chosen"]["take"] == 1
    assert (h.volume / "outputs" / clip["key"]).is_file()
    report = json.loads((h.volume / "outputs" / response["results"]["key"]).read_text())
    assert [(report["clips"][n]["start"], report["clips"][n]["end"]) for n in ("news_001", "news_002", "news_003")] == [
        ("warm", "warm"), ("warm", "neutral"), ("neutral", "neutral")]
    assert [s["clips"] for s in report["sessions"]][-1] == ["news_005"]

    first = h.run_calls[0]
    assert first["model_type"] == "minimax_h3_fl2va_pruned_pi_dwd_2step" and first["image_prompt_type"] == "SE"
    assert first["video_length"] == 124 and first["resolution"] == "832x480" and first["seed"] == 42
    assert Path(first["image_start"]).name == "still_warm.png" and first["image_start"] == first["image_end"]
    assert h.run_calls[-1]["seed"] == 1000 + 42 + 4  # take 1 of clip 5
    assert newsroom.live.settings is None  # live mode is switched off after each session
    assert not (h.job_root / "news-1204").exists()  # the job's scratch is cleaned up


def test_a_small_news_job_returns_its_clips_inline(newsroom, monkeypatch):
    request = news_input(only=["news_002", "news_003"])
    request["output"] = {"mode": "base64"}
    response = newsroom.h.submit(request, job_id="news-inline")
    assert response["status"] == "completed", response
    assert sorted(response["clips"]) == ["news_002", "news_003"]
    clip = response["clips"]["news_002"]
    assert clip["transport"] == "base64" and base64.b64decode(clip["data"]) == MP4_BYTES
    assert response["results"]["transport"] == "inline"
    assert (response["results"]["data"]["clips"]["news_002"]["start"], response["results"]["data"]["clips"]["news_002"]["end"]) == (
        "warm", "neutral")
    monkeypatch.setenv("NEWS_INLINE_MAX_B64", "8")  # the clips together are over the cap: nothing is encoded
    response = newsroom.h.submit(request, job_id="news-inline-2")
    assert response["status"] == "error" and response["error_code"] == "output_too_large"


def test_a_news_job_on_a_ref2va_endpoint_is_refused(newsroom, monkeypatch):
    from runpod_worker import config as C

    monkeypatch.setenv("WANGP_MODEL_TYPE", "minimax_h3_ref2va_pruned")
    monkeypatch.setattr(C, "CONFIG", C.WorkerConfig())
    response = newsroom.h.submit(news_input())
    assert response["status"] == "error" and response["error_code"] == BAD_REQUEST
    assert newsroom.h.run_calls == []


def test_an_unknown_workflow_is_refused(newsroom):
    response = newsroom.h.submit({"workflow": "weather"})
    assert response["error_code"] == BAD_REQUEST and "unknown workflow" in response["error_message"]


def test_require_speech_fails_fast_without_whisper(newsroom, monkeypatch):
    monkeypatch.setattr(news.Speech, "shared", classmethod(lambda cls: types.SimpleNamespace(model=None, error="ImportError: whisper", wer=lambda path, line: (None, None))))
    response = newsroom.h.submit(news_input(require_speech=True))
    assert response["error_code"] == BAD_REQUEST and newsroom.h.run_calls == []
    response = newsroom.h.submit(news_input(), job_id="news-2")
    assert response["status"] == "completed" and any("speech check unavailable" in w for w in response["warnings"])
