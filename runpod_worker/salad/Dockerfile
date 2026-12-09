# Salad image for the Riverside news worker: the same stack serverless_boot.sh installs on a stock CUDA image, plus
# the MiniMax H3 video weights (~27 GB), so a container start skips the install and most of the download.
#
# Baked: WanGP at WANGP_REV, the venv (torch 2.10 cu130, requirements.txt, SageAttention 2.2, WGPKernels, whisper),
# Whisper small.en, ffmpeg bins, and the files minimax_h3_fl2va_pruned_pi_dwd_2step loads at int8:
#   the pruned 20B transformer (21.1 GB), the pi-H3 DWD 2-step head (1.7 GB) and its LoRA (0.6 GB),
#   the int8 video VAE (2.8 GB) and the audio VAE (0.6 GB).
# Not baked: the Qwen3-VL text encoder (26.7 GB). It would push the image past Salad's 35 GB (compressed) limit, so
# serverless_boot.sh still fetches it, and anything else missing, at boot (verify_weights, then prefetch_weights).
#
# Built by .github/workflows/salad-image.yml. Context: this directory only (the code is cloned at WANGP_REV).
#   docker build --platform linux/amd64 --build-arg WANGP_REV=<sha> -t ghcr.io/super3/wan2gp-h3-salad:<tag> runpod_worker/salad
FROM nvidia/cuda:12.8.1-base-ubuntu24.04

ARG WANGP_REV
ARG HF=https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=8 \
    PYTHONUNBUFFERED=1 HOME=/root PATH="/opt/venv/bin:/root/.local/bin:$PATH" VIRTUAL_ENV=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_LINK_MODE=copy UV_NO_CACHE=1 \
    WANGP_ROOT=/opt/wangp NEWS_WHISPER_DIR=/opt/whisper

# hadolint ignore=DL3008
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia*.list && \
    apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      git ffmpeg build-essential curl ca-certificates libgl1 libglib2.0-0 python3 && \
    rm -rf /var/lib/apt/lists/* && \
    curl -LsSf https://astral.sh/uv/install.sh | sh

RUN test -n "$WANGP_REV" && git clone -q https://github.com/super3/Wan2GP /opt/wangp && \
    cd /opt/wangp && git fetch -q origin "$WANGP_REV" && git checkout -q FETCH_HEAD

WORKDIR /opt/wangp
RUN uv venv -q -p 3.11 /opt/venv && \
    uv pip install -q torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu130 && \
    uv pip install -q -r requirements.txt --index-strategy unsafe-best-match && \
    uv pip install -q "triton>=3.6,<3.7" runpod==1.10.0 "hf_transfer>=0.1.9,<1" openai-whisper==20250625 && \
    uv pip install -q https://github.com/deepbeepmeep/SageAttention/releases/download/v2.2.0-linux.cg1/sageattention-2.2.0+cu130torch2.10.0.cg1-cp311-cp311-linux_x86_64.whl && \
    uv pip install -q --no-deps https://github.com/deepbeepmeep/WGPKernels/releases/download/v1.5.0/wgpkernels-1.5.0%2Bcu130-py3-none-linux_x86_64.whl && \
    python -c "import torch, runpod, whisper; print('torch', torch.__version__)" && \
    python -c "import whisper; whisper.load_model('small.en', device='cpu', download_root='/opt/whisper')" >/dev/null && \
    (python -c "import sys; sys.path.insert(0, '/opt/wangp'); from shared.ffmpeg_setup import download_ffmpeg; download_ffmpeg()" \
      >/dev/null 2>&1 || echo "ffmpeg_bins prefetch failed: the worker fetches them at the first job") && \
    touch /opt/venv/.baked

# One layer per file, so Salad pulls them in parallel. Paths are where WanGP looks with no network volume.
RUN mkdir -p ckpts/minimax_h3 loras/minimax_h3 && \
    curl -fsSL --retry 5 -o ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors $HF/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors
RUN curl -fsSL --retry 5 -o ckpts/minimax_h3_fl2va_pi_2step_dwd_int8_convrot.safetensors $HF/minimax_h3_fl2va_pi_2step_dwd_int8_convrot.safetensors
RUN curl -fsSL --retry 5 -o loras/minimax_h3/minimax_h3_fl2va_pi_2step_dwd_lora_bf16.safetensors $HF/loras/minimax_h3_fl2va_pi_2step_dwd_lora_bf16.safetensors
RUN curl -fsSL --retry 5 -o ckpts/minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors $HF/minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors && \
    curl -fsSL --retry 5 -o ckpts/MiniMax-H3-audio_vae_fp32.safetensors $HF/MiniMax-H3-audio_vae_fp32.safetensors && \
    echo "$WANGP_REV" > /opt/wangp/.baked_rev
