#!/bin/bash
# Serverless worker boot without a custom image: a stock CUDA image (e.g. nvidia/cuda:12.8.1-base-ubuntu24.04) installs
# WanGP at WANGP_REV and the worker's dependencies, fetches whatever weights are missing (onto the network volume when one
# is attached, else onto the container disk: give it ~150 GB), then runs runpod_worker/handler.py. Each cold start
# installs again (~5 min, plus ~60 GB of weights without a volume), so this suits tests and short-lived endpoints; the
# image in runpod_worker/Dockerfile is the production path. The endpoint passes this file base64-encoded in WANGP_BOOT:
#   bash -c 'echo "$WANGP_BOOT" | base64 -d > /boot.sh && exec bash /boot.sh'
# The same stack as the Riverside pod renders: torch 2.10 cu130, SageAttention 2.2 cu130 wheel, WGPKernels.
set -uo pipefail
log() { echo "[$(date -u +%H:%M:%S)] BOOT $*"; }
export DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=8 PYTHONUNBUFFERED=1
export HOME=/root PATH="/opt/venv/bin:/root/.local/bin:$PATH" VIRTUAL_ENV=/opt/venv HF_HUB_ENABLE_HF_TRANSFER=1
V=${WANGP_VOLUME_ROOT:-/runpod-volume}
W=${WANGP_ROOT:-/opt/wangp}
MODEL=${WANGP_MODEL_TYPE:-minimax_h3_fl2va_pruned_pi_dwd_2step}
die() { log "FAILED $*"; sleep 30; exit 1; }
retry() { for i in 1 2 3 4; do "$@" && return 0; log "retry $i: $1 $2 $3"; sleep $((i*10)); done; return 1; }
T0=$(date +%s)
log "START $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1) rev=$WANGP_REV vol=$(df -h $V 2>/dev/null | tail -1 | awk '{print $2" "$4" free"}')"
free -g | head -2; nproc
if [ -d "$V" ]; then mkdir -p "$V/uv-cache" "$V/whisper" && export UV_CACHE_DIR="$V/uv-cache" UV_LINK_MODE=copy; WH="$V/whisper"
else log "no network volume at $V: weights go on the container disk"; WH=/opt/whisper; fi

# runpod_worker/salad/Dockerfile bakes the apt packages, the venv and the code: skip the install, and move the code to
# WANGP_REV when it differs from the baked commit (the dependencies stay as baked).
BAKED=0; [ -f /opt/venv/.baked ] && BAKED=1 && log "BAKED image (code $(cat $W/.baked_rev 2>/dev/null | cut -c1-8))"
if [ $BAKED = 0 ]; then
  rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia*.list
  APT="-o Acquire::http::Timeout=30 -o Acquire::Retries=3"
  retry apt-get $APT update -qq && retry apt-get $APT install -y -qq --no-install-recommends git ffmpeg build-essential curl ca-certificates libgl1 libglib2.0-0 python3 >/dev/null || die apt
  command -v uv >/dev/null || retry bash -c "curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1" || die uv
fi
if [ ! -d $W/.git ]; then
  retry git clone -q https://github.com/super3/Wan2GP $W || die clone
  (cd $W && retry git fetch -q origin "$WANGP_REV" && git checkout -q FETCH_HEAD) || die "checkout $WANGP_REV"
elif [ -n "${WANGP_REV:-}" ] && [ "$(git -C $W rev-parse HEAD)" != "$(git -C $W rev-parse -q --verify "$WANGP_REV^{commit}" 2>/dev/null)" ]; then
  (cd $W && retry git fetch -q origin "$WANGP_REV" && git checkout -q FETCH_HEAD) || die "checkout $WANGP_REV"
fi
cd $W && log "CODE $(git rev-parse --short HEAD) ($(( $(date +%s) - T0 ))s)"
if [ $BAKED = 0 ]; then
  [ -x /opt/venv/bin/python ] || uv venv -q -p 3.11 /opt/venv || die venv
  retry uv pip install -q torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu130 || die torch
  retry uv pip install -q -r requirements.txt --index-strategy unsafe-best-match || die requirements
  retry uv pip install -q "triton>=3.6,<3.7" runpod==1.10.0 "hf_transfer>=0.1.9,<1" openai-whisper==20250625 || die worker-deps
  retry uv pip install -q https://github.com/deepbeepmeep/SageAttention/releases/download/v2.2.0-linux.cg1/sageattention-2.2.0+cu130torch2.10.0.cg1-cp311-cp311-linux_x86_64.whl || die sage
  retry uv pip install -q --no-deps https://github.com/deepbeepmeep/WGPKernels/releases/download/v1.5.0/wgpkernels-1.5.0%2Bcu130-py3-none-linux_x86_64.whl || die wgpkernels
fi
python -c "import torch, runpod, whisper; print('torch', torch.__version__, torch.cuda.get_device_name(0))" || die import
log "DEPS done ($(( $(date +%s) - T0 ))s)"

export NEWS_WHISPER_DIR="$WH"
python -c "import whisper; whisper.load_model('small.en', device='cpu', download_root='$WH')" >/dev/null || die whisper
python -c "import sys; sys.path.insert(0, '$W'); from shared.ffmpeg_setup import download_ffmpeg; download_ffmpeg()" >/dev/null 2>&1 || log "ffmpeg_bins prefetch failed (first job retries)"
if ! python -m runpod_worker.scripts.verify_weights $MODEL >/tmp/verify.log 2>&1; then
  log "WEIGHTS missing, prefetching: $(tail -3 /tmp/verify.log | tr '\n' ' ' | cut -c1-300)"
  python -m runpod_worker.scripts.prefetch_weights --root $W --config $W/config/wgp_config.json \
      --transformer-quant "${WANGP_TRANSFORMER_QUANT:-int8}" --text-encoder-quant "${WANGP_TEXT_ENCODER_QUANT:-int8}" $MODEL 2>&1 | tail -25
  python -m runpod_worker.scripts.verify_weights $MODEL 2>&1 | tail -15 || log "verify_weights reported problems; the handler's weights fitness check decides"
fi
log "READY ckpts=$(du -shc $V/ckpts $W/ckpts 2>/dev/null | tail -1 | cut -f1) ($(( $(date +%s) - T0 ))s)"
exec python -u runpod_worker/handler.py
