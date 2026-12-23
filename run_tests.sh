#!/bin/bash
# run_tests.sh <base checkout> <head checkout> <scratch folder>
# The tests of the change on the committed code of both checkouts, and on copies of the change with one fault each. Needs a CUDA GPU.
set -u
base=$1 head=$2 scratch=$3
export COLUMNS=2000 PYTHONDONTWRITEBYTECODE=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
rm -rf "${scratch:?}"/{base,head,string,segm,combined}
copy() { mkdir -p "$scratch/$1"; git -C "$2" archive HEAD | tar -x -C "$scratch/$1"; git -C "$head" archive HEAD tests | tar -x -C "$scratch/$1"; }
tests() {  # tests <title> <copy> [argument of pytest], from the root of the copy
  echo "== $1"; echo "\$ pytest ${3-tests}"
  (cd "$scratch/$2" && python -m pytest -q -rfsE -p no:cacheprovider -W ignore ${3-tests} 2>&1 | grep -E "^(FAILED|SKIPPED|ERROR)|^E +[A-Za-z.]*Error|passed|failed|errors? in" | sed "s#$scratch#.#g; s#/[^ ']*/site-packages#site-packages#g" | awk '!seen[$0]++' | cut -c1-260)
}
swap() { python - "$scratch/$1/modules/$2" "$3" "$4" <<'P'
import sys
from pathlib import Path
file, old, new = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
text = file.read_text()
assert old in text, old
file.write_text(text.replace(old, new))
P
}
copy base "$base"; copy head "$head"
for fault in string segm combined; do copy $fault "$head"; done
swap string subpack_nodes.py 'torch.device("cpu")' '"cpu"'
swap segm subpack_nodes.py 'UltraSegmDetector(model, device)' 'UltraSegmDetector(model)'
swap combined subcore.py '    def detect_combined(self, image, threshold, dilation):
        detected_results = inference_bbox(self.bbox_model, utils.tensor2pil(image), threshold, self.device)' '    def detect_combined(self, image, threshold, dilation):
        detected_results = inference_bbox(self.bbox_model, utils.tensor2pil(image), threshold)'
python -c "import torch, ultralytics, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'ultralytics', ultralytics.__version__, 'CUDA GPU visible:', torch.cuda.is_available())" 2>/dev/null
tests "base $(git -C "$base" rev-parse --short HEAD), with the new test file" base
tests "this change $(git -C "$head" rev-parse --short HEAD)" head
CUDA_VISIBLE_DEVICES='' tests "this change, with the GPU hidden from PyTorch" head
tests "this change, pytest without an argument" head ""
tests 'fault 1: the string "cpu" instead of torch.device("cpu")' string
tests "fault 2: SEGM_DETECTOR does not get the device" segm
tests "fault 3: the combined detection of BBOX_DETECTOR does not use the device" combined
