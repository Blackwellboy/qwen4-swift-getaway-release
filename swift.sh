#!/usr/bin/env bash
# Swift Getaway on ALDRISE V8.3.2, one DGX Spark.
#   ./swift.sh install   source, build, weights, checks (25 to 35 minutes with a fast connection, most of it the download of 90 to 100 GB and the build; can be run again after an interruption)
#   ./swift.sh start     start the engine and the API on 127.0.0.1:8014
#   ./swift.sh check     ask the running API one question
#   ./swift.sh status | stop | verify
# Settings: SWIFT_HOME (default ~/swift-getaway-v832), PORT, HOST, IMAGE
#   FAST_START=0  don't keep the converted weights on disk (they take about 50 GB and make every start after the first one fast)
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=${SWIFT_HOME:-$HOME/swift-getaway-v832}
port=${PORT:-8014} host=${HOST:-127.0.0.1} image=${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}   # the arm64 build of vllm/vllm-openai:qwen4 that we tested
[[ $root == /* && $root != / && $root != *:* && $root != *[[:space:]]* ]] || { echo "SWIFT_HOME must be an absolute path without spaces or colons" >&2; exit 2; }
engine=swift_getaway_engine http=swift_getaway_http
src=$root/engine model=$root/model cal=$root/sidecars edit=$root/edit/swiftsb-attn.safetensors dense=q4_dense_qtip_swiftsb_tp1.bin
ENGINE_URL=https://github.com/Aldrise/aldrise-qwen4-spark.git
ENGINE_REV=8045b3b                       # V8.3.2
ENGINE_TREE=bfddc2883e26dd55bdcd90c1081813150674e5e7
OLD_TREES="be9ba6e7dc1b12625f36ee10339e48dd85bc908e 7381ec363b183ec58de7933498d138885f7bafeb 1e5e594cd1306b0fd3eb70c9030d4024b6fe4ca8"   # what earlier releases of this kit installed: `install` replaces it
MODEL_REPO=RadixArk/Qwen4-35B-A3B-NVFP4 MODEL_REV=7d83fac3c8f038eebf69d6373e332853fb5001a7
SIDE_REPO=ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121 SIDE_REV=c3ec3195aad055550da53d7508ea34936b79fd0b
OUR_REPO=BlackwellBoy/Qwen4-35B-A3B-Swift-Getaway EDIT_REV=fd9f252c0fe13d21e770dceb9958f60cc2ff02f2
DENSE_REV=853fe6bc79c4b870cce0db255f36159c96bea39d  # the Hugging Face commit that adds the dense file
EDIT_SHA=ed1c8d57d4cc9230b189694843006c375f92e899f9b09e80b3a60d2e5cafecd7
DENSE_SHA=9c5101a04be5d778fdb83d76ead842790109a00d06f2bd1d75039f20ef41d142
say(){ echo "swift: $*"; }
die(){ echo "swift: $*" >&2; exit 1; }
need(){ command -v "$1" > /dev/null || die "$1 is missing${2:+ ($2)}"; }
is(){ [[ -f $1 ]] && sha256sum --status -c - <<<"$2  $1"; }
mem_gb(){ awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
exists(){ docker container inspect "$1" > /dev/null 2>&1; }

get_source(){
  local old=""
  if [[ -d $src/.git ]]; then
    old=$(git -C "$src" write-tree)
    if [[ " $OLD_TREES " == *" $old "* ]] && git -C "$src" diff --quiet; then
      if exists "$engine" || exists "$http"; then die "this updates the engine: run ./swift.sh stop first"; fi
      [[ ! -e $src-${old:0:8} ]] || die "$src-${old:0:8} is in the way: move or delete it, then run install again"
    else old=""; fi
  fi
  if [[ -n $old || ! -d $src/.git ]]; then
    [[ -n $old || ! -e $src ]] || die "$src exists and is not a checkout"
    rm -rf -- "$src.part"; git clone -q "$ENGINE_URL" "$src.part"
    git -C "$src.part" checkout -q --detach "$ENGINE_REV"
    (cd "$here/patches" && sha256sum --quiet -c SHA256SUMS)
    git -C "$src.part" apply --index "$here/patches/swift-getaway-v8.3.2.patch"
    if [[ -n $old ]]; then mv -- "$src" "$src-${old:0:8}"; say "updating the engine; the earlier one is kept in $src-${old:0:8}"; fi
    mv -- "$src.part" "$src"
  fi
  check_source
}
check_source(){ [[ $(git -C "$src" write-tree) == "$ENGINE_TREE" ]] && git -C "$src" diff --quiet || die "the engine source in $src is not the one of this release: run ./swift.sh install, and if that stops here too, move $src away first"; }

build(){
  if [[ -f $src/build/.done ]]; then return; fi
  if [[ $(mem_gb) -lt 20 ]]; then die "building needs 20 GB of free memory; stop the running model first"; fi
  local nvcc=${CUDA_HOME:-/usr/local/cuda}/bin/nvcc
  if [[ -x $nvcc ]] && "$nvcc" --version | grep -q 'release 13\.'; then
    say "building with $nvcc (about 10 minutes)"
    make -C "$src" -j4 CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" build/q4_engine build/libdual_sam_v2.so > "$root/build.log" 2>&1 || die "the build failed, see $root/build.log"
  else
    say "no CUDA 13 compiler on this machine: building in ALDRISE's compiler container"
    DOCKER_BUILDKIT=1 docker build --output "type=local,dest=$src/build" "$src" > "$root/build.log" 2>&1 || die "the build failed, see $root/build.log"
  fi
  [[ -x $src/build/q4_engine && -s $src/build/libdual_sam_v2.so ]] || die "the build made no engine, see $root/build.log"
  touch "$src/build/.done"
}

get_weights(){
  mkdir -p "$cal" "$root/edit"
  if ! is "$edit" "$EDIT_SHA"; then hf download "$OUR_REPO" "$(basename "$edit")" --revision "$EDIT_REV" --local-dir "$root/edit" > /dev/null; is "$edit" "$EDIT_SHA" || die "the edit file has the wrong hash"; fi
  if ! is "$cal/$dense" "$DENSE_SHA"; then hf download "$OUR_REPO" "$dense" --revision "$DENSE_REV" --local-dir "$cal" > /dev/null; is "$cal/$dense" "$DENSE_SHA" || die "the dense file has the wrong hash"; fi
  # only the expert pack this build uses; ALDRISE's list also holds two others
  grep -vE 'osaq10|mip1|poe\.f32|wide\.f32' "$src/SHA256SUMS.sidecars" > "$root/sidecars.sha256"
  if ! (cd "$cal" && sha256sum --status -c "$root/sidecars.sha256" 2> /dev/null); then
    local files; mapfile -t files < <(awk '{print $2}' "$root/sidecars.sha256")
    hf download "$SIDE_REPO" "${files[@]}" --revision "$SIDE_REV" --local-dir "$cal" > /dev/null
    (cd "$cal" && sha256sum --quiet -c "$root/sidecars.sha256") || die "a sidecar has the wrong hash"
  fi
  # once the edit is being written, the checkpoint must not be downloaded over again
  if [[ ! -f $model/.downloaded ]]; then hf download "$MODEL_REPO" --revision "$MODEL_REV" --local-dir "$model" > /dev/null; touch "$model/.downloaded"; fi
  python3 -I "$here/tools/apply_edit.py" "$model" "$edit"
}

verify(){
  check_source
  is "$edit" "$EDIT_SHA" || die "the edit file is missing or wrong"
  is "$cal/$dense" "$DENSE_SHA" || die "the dense file is missing or wrong; ALDRISE's own dense file would silently undo the edit"
  (cd "$cal" && sha256sum --quiet -c "$root/sidecars.sha256") || die "a sidecar is wrong"
  python3 -I "$here/tools/apply_edit.py" "$model" "$edit" --verify
  if [[ -s $here/SHA256SUMS.model ]]; then (cd "$model" && sha256sum --quiet -c "$here/SHA256SUMS.model") || die "a checkpoint file is wrong"; fi
  say "everything matches"
}

runtime_dir(){ docker inspect -f '{{range .Mounts}}{{println .Source}}{{end}}' "$engine" 2> /dev/null | grep -E '^/dev/shm/swift-getaway\.[A-Za-z0-9]{8}$' || true; }

stop(){
  local d; d=$(runtime_dir)
  for c in "$http" "$engine"; do if exists "$c"; then docker rm -f "$c" > /dev/null; fi; done
  if [[ -n $d && -O $d ]]; then rm -rf -- "$d"; fi
  say "stopped"
}

start(){
  [[ -f $src/build/.done && -f $model/.downloaded ]] || die "run ./swift.sh install first"
  check_source
  if exists "$engine" || exists "$http"; then die "already there; use ./swift.sh status or ./swift.sh stop (after a reboot: stop, then start)"; fi
  is "$cal/$dense" "$DENSE_SHA" || die "the dense file is missing or wrong"
  [[ $port =~ ^[1-9][0-9]{0,4}$ ]] || die "PORT is not a number"
  docker image inspect "$image" > /dev/null 2>&1 || die "the image $image is missing: docker pull $image"
  # The same test as the API server's own: closed connections of an earlier run don't count, a program that listens does
  local told=0
  for _ in $(seq 90); do python3 -I -c 'import socket,sys; s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind((sys.argv[1], int(sys.argv[2])))' "$host" "$port" 2> /dev/null && break
    [[ $told = 1 ]] || { say "port $port is still busy, waiting up to 90 seconds (normal right after a stop)"; told=1; }; sleep 1; done
  # Files still in the page cache use the same memory as the GPU, and a full cache can stop the engine from starting
  find "$model" "$cal" -type f -size +1M -print0 | python3 -I -c 'import os,sys
for p in sys.stdin.buffer.read().split(b"\0"):
    if p:
        h = os.open(p, os.O_RDONLY); os.posix_fadvise(h, 0, 0, os.POSIX_FADV_DONTNEED); os.close(h)'
  local free; free=$(mem_gb); [[ $free -ge 88 ]] || die "$free GB of memory is free and the start needs 88; stop other models first"
  mkdir -p "$root/logs"
  local fast=""
  if [[ ${FAST_START:-1} == 1 ]]; then
    fast=$root/fastboot; mkdir -p "$fast"
    if [[ ! -f $fast/weights.pack ]]; then
      if [[ $(df -PB1G "$fast" | awk 'NR==2{print $4}') -ge 52 ]]; then say "first start: this one also saves the converted weights, so later starts are fast"
      else say "less than 56 GB of disk is free, so the converted weights are not kept and every start converts them again"; fast=""; fi
    fi
  fi
  env FASTBOOT_DIR="$fast" MODEL_DIR="$model" QUANT_CAL="$cal" IMAGE="$image" PORT="$port" HOST="$host" bash "$src/scripts/start_aldrise_v8.sh" > "$root/logs/start.log" 2>&1 ||
    { tail -5 "$root/logs/start.log" >&2; die "the start failed, see $root/logs/start.log"; }
  # Never report ready on weights without the edit
  docker inspect -f '{{join .Args " "}}' "$engine" | grep -qF -- "--dense-qtip /cal/$dense " || { stop; die "the engine did not get the edited dense file"; }
  say "ready at http://$host:$port/v1"
}

check(){
  curl -fsS --max-time 60 "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen4-35B-A3B","messages":[{"role":"user","content":"Reply with only OK"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}' |
    python3 -I -c 'import json,sys
c = json.load(sys.stdin)["choices"][0]
if c["message"]["content"].strip().rstrip(".") != "OK" or c["finish_reason"] != "stop": sys.exit("swift: unexpected answer: " + json.dumps(c)[:300])
print("swift: the model answers")'
}

case ${1:-} in
  install)
    for t in git docker python3 sha256sum curl; do need "$t"; done; need hf "pip install -U huggingface_hub"
    [[ $(uname -m) == aarch64 ]] || die "this build is for a DGX Spark (GB10)"
    mkdir -p "$root"
    if [[ ! -f $model/.downloaded && $(df -PB1G "$root" | awk 'NR==2{print $4}') -lt 120 ]]; then die "120 GB of free disk is needed: about 82 for $root and 27 for the Docker image"; fi
    get_source; build; get_weights; verify
    docker image inspect "$image" > /dev/null 2>&1 || docker pull "$image"
    say "installed. Start it with ./swift.sh start";;
  verify|start|stop|check) "$1";;
  status) docker ps -a --filter "name=^swift_getaway_(engine|http)$" --format '{{.Names}}: {{.Status}}';;
  *) sed -n '2,8p' "$0" | cut -c3- >&2; exit 2;;
esac
