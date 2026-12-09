"""The settings SitBack's channels are rendered with, as worker requests.

Each request mirrors a production render script (endless-tv-content, feature/endless-tv-content):
Doodle shorts (tools/shorts_box.py), Laugh Track sets (vast/bakeoff_box.py: the same settings, start = end
still) and the Drift fireplace (drift/christmas/drift_woodland_box.py), all on MiniMax H3 FL2VA 33B
with BF16 weights, text encoder and video VAE; and Riverside Today's clips on the pi-H3 DWD 2-step
finetune. If one of these stops validating, a channel can no longer be rendered on the endpoint."""
# ruff: noqa: F811 - the fixtures imported from test_schema are parameters here
from __future__ import annotations

import pytest

from runpod_worker import schema as S
from runpod_worker.errors import WorkerError
from runpod_worker.tests.test_schema import b64_stub, cfg, env, parse, raises  # noqa: F401

FL2VA = "minimax_h3_fl2va"
NEWS_MODEL = "minimax_h3_fl2va_pruned_pi_dwd_2step"
BF16 = "attention_mode='sdpa', transformer_quantization='bf16', text_encoder_quantization='bf16'"
ANCHORS = ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n"
           "For the target video, at 15.08 seconds into the target video, <Picture 2> (from [Shot 1]) is fully referenced.\n")
KEYFRAMES = {"image_start": b64_stub(), "image_end": b64_stub()}
COMMON_33B = {"guidance_scale": 1.0, "guidance_phases": 1, "flow_shift": 12.0, "sample_solver": "euler", "skip_steps_cache_type": "",
              "video_prompt_type": "", "audio_prompt_type": "", "denoising_strength": 1.0, "sliding_window_size": 481,
              "sliding_window_overlap": 18, "sliding_window_discard_last_frames": 0, "overrides": BF16, "config": ",bf16",
              "image_prompt_type": "SE", "video_length": 362}


def shorts() -> dict:
    return {"profile": "Larry v4 ema ckpt600 4 steps", "media": dict(KEYFRAMES),
            "settings": {**COMMON_33B, "resolution": "1280x704", "custom_settings": {"audio_refinement": "enabled"},
                         "seed": 9001, "prompt": ANCHORS + "integrated_multimodal_description: [Shot 1] ..."}}


def laugh_track() -> dict:
    request = shorts()
    request["settings"].update(seed=2000)  # 1280x704, like Doodle
    request["media"] = {"image_start": b64_stub(), "image_end": b64_stub()}  # the comedian's still, twice
    return request


def drift() -> dict:
    return {"media": dict(KEYFRAMES),
            "settings": {**COMMON_33B, "resolution": "1920x1088", "num_inference_steps": 30, "activated_loras": [],
                         "loras_multipliers": "", "seed": 1001, "prompt": ANCHORS + "integrated_multimodal_description: [Shot 1] ..."}}


def news_clip() -> dict:
    return {"model_type": NEWS_MODEL, "media": dict(KEYFRAMES),
            "settings": {"resolution": "832x480", "video_length": 124, "seed": 42, "image_prompt_type": "SE",
                         "video_prompt_type": "", "audio_prompt_type": "", "prompt": "integrated_multimodal_description: ..."}}


@pytest.fixture()
def bf16_endpoint(env):
    env.setenv("WANGP_TRANSFORMER_QUANT", "bf16")
    env.setenv("WANGP_TEXT_ENCODER_QUANT", "bf16")
    return env


@pytest.mark.parametrize("request_of", [shorts, laugh_track, drift], ids=["doodle", "laugh_track", "drift"])
def test_keyframe_clips_validate_on_a_bf16_33b_endpoint(bf16_endpoint, cfg, request_of):
    req = parse(request_of(), FL2VA, cfg=cfg)
    s = req.settings
    assert s["config"] == ",bf16"  # the full BF16 video VAE
    assert s["overrides"] == BF16
    assert s["video_length"] == 362 and s["image_prompt_type"] == "SE"
    assert set(req.media) == {"image_start", "image_end"}


def test_doodle_gets_larry_and_audio_refinement(bf16_endpoint, cfg):
    s = parse(shorts(), FL2VA, cfg=cfg).settings
    assert s["num_inference_steps"] == 4
    assert any("larryvrh_v4" in lora for lora in s["activated_loras"])
    assert s["custom_settings"] == {"audio_refinement": "enabled"}


def test_drift_runs_30_steps_without_a_lora(bf16_endpoint, cfg):
    s = parse(drift(), FL2VA, cfg=cfg).settings
    assert s["num_inference_steps"] == 30 and s["activated_loras"] == [] and s["resolution"] == "1920x1088"


def test_a_quantization_override_must_match_the_endpoint(env, cfg):
    error = raises("invalid_setting", drift(), FL2VA, cfg=cfg)  # an INT8 endpoint (the default)
    assert any("transformer_quantization='int8'" in d for d in error.details)


def test_news_clips_validate_on_the_dwd_finetune(env, cfg):
    env.setenv("WANGP_MODEL_TYPE", NEWS_MODEL)
    req = parse(news_clip(), NEWS_MODEL, cfg=cfg)
    assert req.model_type == NEWS_MODEL and req.settings["model_type"] == NEWS_MODEL


def test_finetunes_resolve_to_their_architecture():
    assert S.base_model_type(NEWS_MODEL) == "minimax_h3_fl2va_pruned"
    assert S.base_model_type("minimax_h3_fl2va_pi_dwd_2step") == "minimax_h3_fl2va"
    assert S.base_model_type("minimax_h3_ref2va_pruned_pdd") == "minimax_h3_ref2va_pruned"
    assert S.is_fl2va(NEWS_MODEL) and not S.is_ref2va(NEWS_MODEL)
    for name in ("minimax_h3_image", "flux_dev", "../defaults/minimax_h3_fl2va", "Minimax_H3_FL2VA", "", "minimax_h3_nope"):
        assert S.base_model_type(name) is None, name


def test_an_unknown_model_type_is_refused(env, cfg):
    with pytest.raises(WorkerError) as excinfo:
        parse({"model_type": "minimax_h3_image", "settings": {}}, "minimax_h3_image", cfg=cfg)
    assert excinfo.value.code == "bad_request"
