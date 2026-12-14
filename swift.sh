#!/usr/bin/env bash
# Run on a reserved GB10 only. Building and verification use CPU and disk.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${EDIT_FILE:?Set EDIT_FILE to the pinned Swift + Spellbreaker edit safetensors file}"
: "${MODEL_DIR:?Set MODEL_DIR to a dedicated bundle path}"
profile=()
case "${PREFILL:-dense}" in
  dense)
    [[ -z "${NVFP4_DIR:-}" ]] || { echo "Unset NVFP4_DIR for dense mode" >&2; exit 2; }
    profile=(--dense-only)
    ;;
  nvfp4)
    export NVFP4_DIR="${NVFP4_DIR:-$MODEL_DIR/nvfp4_prefill}"
    profile=(--nvfp4-dir "$NVFP4_DIR")
    ;;
  *) echo "PREFILL must be dense or nvfp4" >&2; exit 2 ;;
esac
case "${1:-}" in
  build)
    : "${STOCK_DIR:?Set STOCK_DIR to the ALDRISE stock bundle}"
    [[ "$MODEL_DIR" = /* && "$STOCK_DIR" = /* ]] || { echo "Use absolute bundle paths" >&2; exit 2; }
    build_args=()
    if [[ "${PREFILL:-dense}" == dense ]]; then
      build_args=(--dense-only)
    else
      [[ "$NVFP4_DIR" == "$MODEL_DIR/nvfp4_prefill" && -f "$STOCK_DIR/nvfp4_prefill/config.json" ]] ||
        { echo "Build requires stock nvfp4_prefill and the default output pack path" >&2; exit 2; }
    fi
    python3 "$here/verify_bundle.py" --edit "$EDIT_FILE" --reference-only
    python3 "$here/build_sb_bundle.py" --stock "$STOCK_DIR" --edit "$EDIT_FILE" --out "$MODEL_DIR" "${build_args[@]}"
    ;;
  verify) ;;
  serve)
    : "${IMAGE:?Specify the tested image ID or digest}"
    : "${NAME:?Specify a unique container prefix}"
    : "${PORT:?Specify an unused port}"
    [[ "$NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ && "$MODEL_DIR" == /* && "${NVFP4_DIR:-/}" == /* ]] || exit 2
    [[ "${REPLACE:-0}" == 0 && "${HOST:-127.0.0.1}" == 127.0.0.1 ]] ||
      { echo "Verified launch requires loopback and REPLACE=0" >&2; exit 2; }
    [[ "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 65535 )) || exit 2
    [[ "$IMAGE" =~ ^([^[:space:]]+@)?sha256:[0-9a-f]{64}$ ]] || { echo "Pin IMAGE by SHA256" >&2; exit 2; }
    ;;
  *) echo "Usage: ./swift.sh build|verify|serve" >&2; exit 2 ;;
esac
python3 "$here/verify_bundle.py" --edit "$EDIT_FILE" --bundle "$MODEL_DIR" "${profile[@]}"
if [[ "$1" == serve ]]; then
  for f in vocab_q4_32768_hot.bin q4_ple_4bit_tp1.bin q4_qtip_w13_optA_tp1.bin q4_qtip_w2_353b_tp1.bin; do
    [[ -s "$MODEL_DIR/$f" ]] || { echo "Missing $f" >&2; exit 1; }
  done
  [[ -d "$MODEL_DIR/dspark16_v3_q3" ]] || { echo "Missing drafter directory" >&2; exit 1; }
  [[ ! -e "/dev/shm/$NAME.sock" && ! -L "/dev/shm/$NAME.sock" ]] || { echo "Socket already exists" >&2; exit 1; }
  python3 - "$PORT" <<'PY'
import socket, sys
with socket.socket() as probe:
    probe.bind(("127.0.0.1",int(sys.argv[1])))
PY
  docker info >/dev/null
  exec bash "$here/serve.sh"
fi
