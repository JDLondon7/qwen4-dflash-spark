#!/usr/bin/env bash
# Serve RadixArk/Qwen4-35B-A3B-NVFP4 with the RadixArk DFlash2 drafter on one DGX Spark (GB10).
#
# The defaults are the measured winner (see results/). Every knob is an environment
# override, so a variant is one line:
#   SPEC_K=4 ./serve.sh
#   SPEC=mtp SPEC_K=1 ./serve.sh     # the model's own MTP head instead of DFlash2
#   DRY_RUN=1 ./serve.sh             # print the docker command, start nothing
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

CONTAINER=${CONTAINER:-qwen4-dflash}
IMAGE=${IMAGE:-qwen4-dflash-spark:vllm-f8d35134}   # built from ./Dockerfile on first use
MODEL_DIR=${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4}
DRAFT_DIR=${DRAFT_DIR:-$HOME/models/Qwen4-35B-A3B-Dflash2}
SERVED_NAME=${SERVED_NAME:-qwen4-35b-a3b}
HOST=${HOST:-127.0.0.1}             # 0.0.0.0 exposes the API to your network; pair it with API_KEY
PORT=${PORT:-8000}
API_KEY=${API_KEY:-}

MAX_LEN=${MAX_LEN:-262144}          # 256K served; the model is 1M native
MAX_SEQS=${MAX_SEQS:-8}
GPU_UTIL=${GPU_UTIL:-0.62}          # leaves ~18% of the Spark for a co-tenant
KV_DTYPE=${KV_DTYPE:-fp8}
ENGRAM=${ENGRAM:-disk}              # where the 19 GiB n-gram (Engram) table lives: disk | cpu | gpu

SPEC=${SPEC:-dflash}                # dflash | mtp | off
SPEC_K=${SPEC_K:-3}                 # draft tokens per step
VERIFY=${VERIFY:-block}             # dflash: block | standard (vLLM's rejection_sample_method)

GUARD_GIB=${GUARD_GIB:-4}           # stop this container if host MemAvailable drops below this; 0 = off
WAIT=${WAIT:-1}                     # wait for /health before returning
DRY_RUN=${DRY_RUN:-0}
EXTRA_DOCKER_ARGS=${EXTRA_DOCKER_ARGS:-}
EXTRA_ARGS=${EXTRA_ARGS:-}

[ -f "$MODEL_DIR/config.json" ] || { echo "no checkpoint at $MODEL_DIR (run ./download.sh, or set MODEL_DIR)" >&2; exit 1; }

case "$SPEC" in
  dflash)
    [ -f "$DRAFT_DIR/config.json" ] || { echo "no drafter at $DRAFT_DIR (run ./download.sh, or set DRAFT_DIR)" >&2; exit 1; }
    spec="{\"method\":\"dflash\",\"model\":\"/drafter\",\"num_speculative_tokens\":$SPEC_K,\"rejection_sample_method\":\"$VERIFY\"}" ;;
  mtp) spec="{\"method\":\"mtp\",\"num_speculative_tokens\":$SPEC_K,\"draft_sample_method\":\"probabilistic\"}" ;;
  off) spec="" ;;
  *) echo "SPEC must be dflash, mtp or off" >&2; exit 1 ;;
esac
case "$ENGRAM" in
  disk) engram='{"disk_offload":true}' ;;   # read through the page cache; the RAM it would pin stays free
  cpu)  engram='{"cpu_offload":true}' ;;    # vLLM's default: pinned host memory
  gpu)  engram='{"cpu_offload":false}' ;;   # counts against GPU_UTIL (+19 GiB)
  *) echo "ENGRAM must be disk, cpu or gpu" >&2; exit 1 ;;
esac

docker_args=(
  run -d --name "$CONTAINER" --gpus all --ipc host --network host --shm-size=16g --init
  --ulimit memlock=-1 --ulimit stack=67108864
  -v "$MODEL_DIR:/model:ro"
  -v "$HOME/.cache/vllm:/root/.cache/vllm"
  -v "$HOME/.cache/flashinfer:/root/.cache/flashinfer"
  -v "$HOME/.triton:/root/.triton"
  -e SAFETENSORS_FAST_GPU=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
)
[ "$SPEC" = dflash ] && docker_args+=(-v "$DRAFT_DIR:/drafter:ro")
# shellcheck disable=SC2206
docker_args+=($EXTRA_DOCKER_ARGS --entrypoint vllm "$IMAGE")

vllm_args=(
  serve /model --served-model-name "$SERVED_NAME" --trust-remote-code
  --host "$HOST" --port "$PORT"
  --max-model-len "$MAX_LEN" --max-num-seqs "$MAX_SEQS" --gpu-memory-utilization "$GPU_UTIL"
  --kv-cache-dtype "$KV_DTYPE" --engram-config "$engram"
  --enable-prefix-caching --enable-chunked-prefill
  --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice
)
[ -n "$spec" ] && vllm_args+=(--speculative-config "$spec")
[ -n "$API_KEY" ] && vllm_args+=(--api-key "$API_KEY")
# shellcheck disable=SC2206
vllm_args+=($EXTRA_ARGS)

if [ "$DRY_RUN" = 1 ]; then
  printf 'docker'; printf ' %q' "${docker_args[@]}" "${vllm_args[@]}"; echo
  exit 0
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "building $IMAGE from $HERE/Dockerfile (pulls the ~28 GB vLLM base once)"
  docker build -t "$IMAGE" "$HERE"
fi

mkdir -p "$HOME/.cache/vllm" "$HOME/.cache/flashinfer" "$HOME/.triton" "$HERE/logs"
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker "${docker_args[@]}" "${vllm_args[@]}" >/dev/null
echo "started $CONTAINER on $HOST:$PORT ($IMAGE, speculation: $SPEC${spec:+ k=$SPEC_K})"

if [ "$GUARD_GIB" != 0 ]; then
  setsid nohup "$HERE/scripts/memguard.sh" "$CONTAINER" "$GUARD_GIB" > "$HERE/logs/memguard.log" 2>&1 < /dev/null &
  echo "memory guard on: stops $CONTAINER below ${GUARD_GIB} GiB MemAvailable (logs/memguard.log)"
fi

[ "$WAIT" = 1 ] || exit 0
t0=$(date +%s)
echo "waiting for /health (about 2 min warm, 4-5 min on the first boot while kernels compile)"
until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
  if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" != true ]; then
    echo "$CONTAINER exited during boot after $(( $(date +%s) - t0 ))s; last log lines:" >&2
    docker logs --tail 30 "$CONTAINER" >&2 || true
    cat "$HERE/logs/memguard.log" >&2 2>/dev/null || true
    exit 1
  fi
  sleep 5
done
echo "healthy after $(( $(date +%s) - t0 ))s: http://$HOST:$PORT/v1"
