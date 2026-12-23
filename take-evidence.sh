#!/bin/bash
# take-evidence.sh <base checkout> <head checkout> <out folder>
# Every run of the evidence, on exports of the two commits: the tests, then on the base and on the head one GPU server each with the API prompts and the page,
# then a test of the Impact Pack that uses the node, and the comparisons.
# A control that the change cannot reach runs three times on each server. compare.py stops when it differs.
#   COMFY           the ComfyUI folder          IMPACT  an Impact Pack checkout
#   MODELS          the models folder           PORT    a free port
#   CONTROL_IMPACT  the maintainer's tool that starts, checks and stops one isolated ComfyUI server (start, doctor, stop). It is not in the public repository.
#   TUTORIALS       a checkout of ComfyUI-extension-tutorials, for the test of the Impact Pack
#   LOCK            optional: a lock file, held for each part that uses the GPU
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); out=$(mkdir -p "$3" && cd "$3" && pwd)
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
unset PYTHONPATH DISPLAY WAYLAND_DISPLAY CUDA_VISIBLE_DEVICES || true

server() {  # server <work folder> <side> [option of ComfyUI ...]
  work=$1 side=$2; shift 2
  trap '"$CONTROL_IMPACT" stop "$work"' EXIT
  options=(--server-arg --models-directory --server-arg "$MODELS"); for option in "$@"; do options+=(--server-arg "$option"); done
  "$CONTROL_IMPACT" start "$work" --checkout "$IMPACT" --comfy "$COMFY" --port "$PORT" --gpu --with "$out/packs-$side/comfyui-impact-subpack" --with "$out/measure-detection" "${options[@]}" 9>&- | tail -2
  "$CONTROL_IMPACT" doctor "$work"
}
runs() {  # runs <side> <checkout>
  server "$out/server-$1" "$1"
  { echo "$1: Subpack $(git -C "$2" rev-parse --short HEAD), an export of the commit"
    (cd "$out/packs-$1/comfyui-impact-subpack" && for file in modules/subcore.py modules/subpack_nodes.py; do echo "blob $(git hash-object "$file") $file"; done)
    echo "Impact Pack $(git -C "$IMPACT" rev-parse --short HEAD)"
    curl -s "http://127.0.0.1:$PORT/system_stats" | python -c "import json, sys; s = json.load(sys.stdin); print(json.dumps({**{k: s['system'].get(k) for k in ('os', 'comfyui_version', 'python_version', 'pytorch_version')}, 'device': s['devices'][0]['name']}))"
    curl -s "http://127.0.0.1:$PORT/object_info/UltralyticsDetectorProvider" | python -c "import json, sys; i = json.load(sys.stdin)['UltralyticsDetectorProvider']['input']; print('inputs of the node:', {k: [n if n == 'model_name' else [n, *v] for n, v in g.items()] for k, g in i.items() if k != 'hidden'})"
  } | tee "$out/$1-server.txt"
  python "$here/api_runs.py" "http://127.0.0.1:$PORT" "$1" "$out" "$work/base/input"
  python "$here/page_runs.py" "http://127.0.0.1:$PORT" "$1" "$out" "$work/base/input"
}
impact_test() {  # impact_test <side> <checkout>
  server "$out/server-impact-test-$1" "$1" --cache-none
  "$here/impact_test.sh" "http://127.0.0.1:$PORT" "$1 $(git -C "$2" rev-parse --short HEAD)" "$IMPACT" "$TUTORIALS" "$out/friends.png" "$out/impact-test-$1" | tee "$out/impact-test-$1.txt"
}
all_tests() { "$here/run_tests.sh" "$1" "$2" "$out/tests" | tee "$out/tests.txt"; }
gpu() {  # gpu <command ...>: one part that uses the GPU, under the lock
  echo "== $(date +%T) $*"
  [ -z "${LOCK:-}" ] || flock 9
  local from=$SECONDS
  ("$@")
  [ -z "${LOCK:-}" ] || { flock -u 9; sleep 5; }  # others may be waiting for the lock
  echo "== $(date +%T) $* took $((SECONDS - from)) s"
}

[ -z "${LOCK:-}" ] || exec 9> "$LOCK"
mkdir -p "$out/measure-detection"; cp "$here/measure_detection.py" "$out/measure-detection/__init__.py"
for part in "base $1" "head $2"; do
  read -r side checkout <<< "$part"
  mkdir -p "$out/packs-$side/comfyui-impact-subpack"; git -C "$checkout" archive HEAD | tar -x -C "$out/packs-$side/comfyui-impact-subpack"
done
STEPS=${STEPS:-tests base head impact compare}  # a part can be taken alone, for example STEPS="head compare"
for step in $STEPS; do case $step in
  tests) gpu all_tests "$1" "$2";;
  base) gpu runs base "$1";;
  head) gpu runs head "$2";;
  impact) gpu impact_test base "$1"; gpu impact_test head "$2";;
  compare)
    python "$here/compare.py" "$out"
    CUDA_VISIBLE_DEVICES='' python "$here/mask_cause.py" "$out/packs-head/comfyui-impact-subpack" "$MODELS" "$out" | grep '^{'
    python "$here/pictures.py" "$out" "$out/pictures";;
  *) echo "unknown step $step"; exit 2;; esac; done
echo "== done: $STEPS"
