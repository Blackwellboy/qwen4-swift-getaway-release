#!/usr/bin/env bash
# Serve ALDRISE + Spellbreaker on one DGX Spark (GB10, sm_121a).
# Same engine flags as ALDRISE V5.9.2 scripts/serve_tp1.sh, with three differences:
#   * container names / socket / port are settable, and existing containers are never removed
#     unless REPLACE=1 (serve_tp1.sh always does `docker rm -f aldrise_q4_*`);
#   * defaults are MAX_CTX=262144, MAX_BATCH=8 (our tested lane);
#   * the NVFP4 prefill add-on is OFF unless NVFP4_DIR is set, and it must be a Spellbreaker
#     NVFP4 pack: with --disagg-nvfp4-prefill the engine reads --model from that folder, so a
#     stock RadixArk folder there can bring back stock attention (see README, "Prefill add-on").
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/aldrise/model-sb}"
NVFP4_DIR="${NVFP4_DIR:-}"
IMAGE="${IMAGE:-aldrise-qwen4:latest}"
NAME="${NAME:-aldrise_q4}"
PORT="${PORT:-8014}"
MAX_CTX="${MAX_CTX:-262144}"
MAX_BATCH="${MAX_BATCH:-8}"
PREFILL_CHUNK="${PREFILL_CHUNK:-4096}"
SNAP_DIR="${SNAP_DIR:-}"
SOCK="/dev/shm/${NAME}.sock"

[[ -d "$MODEL_DIR/base_dense_bf16" ]] || { echo "no $MODEL_DIR/base_dense_bf16 (run build_sb_bundle.py)"; exit 1; }
[[ -f "$MODEL_DIR/SPELLBREAKER_EDIT.json" ]] || echo "WARNING: $MODEL_DIR has no SPELLBREAKER_EDIT.json: is this the edited bundle?"

for c in "${NAME}_engine" "${NAME}_http"; do
  if docker inspect "$c" >/dev/null 2>&1; then
    if [[ "${REPLACE:-0}" == "1" ]]; then docker rm -f "$c" >/dev/null; else
      echo "container $c exists. Start it with: docker start ${NAME}_engine && docker start ${NAME}_http"
      echo "or set REPLACE=1 to recreate it, or NAME=<other> to run beside it."; exit 1; fi
  fi
done
# the engine runs as root in the container, so a socket left by an earlier run is root-owned
rm -f "$SOCK" 2>/dev/null || docker run --rm --network none -v /dev/shm:/dev/shm --entrypoint rm "$IMAGE" -f "$SOCK"
[[ -e "$SOCK" ]] && { echo "cannot remove stale $SOCK"; exit 1; }

MOUNTS=(-v "$MODEL_DIR:/weights:ro" -v /dev/shm:/dev/shm)
MODEL_ARG=/weights/base_dense_bf16
EXTRA=()
if [[ -n "$NVFP4_DIR" ]]; then
  [[ -f "$NVFP4_DIR/config.json" ]] || { echo "NVFP4_DIR has no config.json"; exit 1; }
  MOUNTS+=(-v "$NVFP4_DIR:/nvfp4_weights:ro"); MODEL_ARG=/nvfp4_weights; EXTRA+=(--disagg-nvfp4-prefill)
fi
if [[ -n "$SNAP_DIR" ]]; then mkdir -p "$SNAP_DIR"; MOUNTS+=(-v "$SNAP_DIR:/asnap"); EXTRA+=(--snap-dir /asnap); fi

docker run -d --name "${NAME}_engine" --gpus all --ipc=host --network=host --ulimit memlock=-1 \
  "${MOUNTS[@]}" --entrypoint /app/bin/q4_engine "$IMAGE" \
  --model "$MODEL_ARG" --dense-mode fp8 --lm-pass1-1bit \
  --lm-hot-vocab /weights/vocab_q4_32768_hot.bin --cache-dir "/dev/shm/${NAME}_cache" \
  --ple-4bit /weights/q4_ple_4bit_tp1.bin --dspark16-dir /weights/dspark16_v3_q3 \
  --moe-qtip-w13 /weights/q4_qtip_w13_optA_tp1.bin --moe-qtip-w2 /weights/q4_qtip_w2_353b_tp1.bin \
  --temp-think 0.93 --thermal-kick 1.05 \
  --max-ctx "$MAX_CTX" --max-batch "$MAX_BATCH" --prefill-chunk "$PREFILL_CHUNK" "${EXTRA[@]}" \
  --tree-mode linear --tree-m 12 --dspark-bs 12 --draft-temp-cap 0.50 \
  --sam-lib /app/bin/libdual_sam_v2.so --sam-min-match 6 --sam-bypass-m 160 --moe-sam-ecap 32 \
  --gdn-treewy --cuda-graph --rsm standard --ipc-sock "$SOCK" >/dev/null

for _ in $(seq 1 180); do [[ -S "$SOCK" ]] && break; sleep 1; done
[[ -S "$SOCK" ]] || { docker logs --tail 50 "${NAME}_engine"; exit 1; }

docker run -d --name "${NAME}_http" --ipc=host --network=host \
  -v "$MODEL_DIR:/weights:ro" -v /dev/shm:/dev/shm --entrypoint python3 "$IMAGE" \
  /app/server/server_ipc.py --ipc-sock "$SOCK" --tokenizer /weights/base_dense_bf16 \
  --served-model-name Qwen/Qwen4-35B-A3B --default-rsm standard \
  --max-batch "$MAX_BATCH" --max-ctx "$MAX_CTX" --host "${HOST:-127.0.0.1}" --port "$PORT" >/dev/null

echo "ALDRISE + Spellbreaker on http://${HOST:-127.0.0.1}:$PORT/v1 (model Qwen/Qwen4-35B-A3B)"
