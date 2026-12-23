"""mask_cause.py <export of the change> <models folder> <out folder>: why a segm model gives other masks on the CPU. Needs no GPU.

ultralytics cuts each mask at the box of its person (crop_mask): at rounded box edges for a tensor on the CPU, at unrounded ones for a tensor on a CUDA device.
This detects on the CPU twice, with crop_mask as it is and with the cut of the CUDA branch, and compares both with the AUTO masks of the server run (<out>/head-mask-auto-*.png).
Writes mask-cause.json."""
import importlib
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PACK, MODELS, OUT = (Path(arg) for arg in sys.argv[1:4])
MODEL = "segm/person_yolov8m-seg.pt"
assert not torch.cuda.is_available(), "hide the GPU: CUDA_VISIBLE_DEVICES="

folder_paths = types.ModuleType("folder_paths")
folder_paths.models_dir = str(MODELS)
folder_paths.supported_pt_extensions = {".pt"}
folder_paths.folder_names_and_paths = {}
folder_paths.add_model_folder_path = lambda name, path: folder_paths.folder_names_and_paths.setdefault(name, ([path], set()))
user = tempfile.TemporaryDirectory()
folder_paths.get_user_directory = lambda: user.name
folder_paths.get_full_path = lambda name, file: str(MODELS / name / file)
sys.modules["folder_paths"] = folder_paths
package = types.ModuleType("subpack")
package.__path__ = [str(PACK / "modules")]
sys.modules["subpack"] = package
nodes = importlib.import_module("subpack.subpack_nodes")
import ultralytics
from ultralytics.utils import ops


def cut_of_the_cuda_branch(masks, boxes):
    x1, y1, x2, y2 = torch.chunk(boxes[:, :, None], 4, 1)
    r = torch.arange(masks.shape[2], dtype=x1.dtype)[None, None, :]
    c = torch.arange(masks.shape[1], dtype=x1.dtype)[None, :, None]
    return masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))


def detect():
    image = torch.from_numpy(np.asarray(Image.open(OUT / "friends.png").convert("RGB")).astype(np.float32) / 255)[None]
    detector = nodes.UltralyticsDetectorProvider().doit(MODEL, device_mode="CPU")[1]
    masks = []
    for seg in detector.detect(image, 0.5, 10, 3.0, 10)[1]:
        x1, y1, x2, y2 = seg.crop_region
        mask = np.zeros(image.shape[1:3], np.float32)
        mask[y1:y2, x1:x2] = seg.cropped_mask
        masks.append((mask * 255).astype(np.uint8))
    return masks


auto = [np.asarray(Image.open(OUT / f"head-mask-auto-{n}.png").convert("L")) for n in range(len(list(OUT.glob("head-mask-auto-*.png"))))]
rows, as_it_is = [], ops.crop_mask
for cut, function in (("crop_mask as it is on the CPU: rounded box edges", as_it_is), ("the cut of the CUDA branch: unrounded box edges", cut_of_the_cuda_branch)):
    ops.crop_mask = function
    masks = detect()
    assert len(masks) == len(auto), (len(masks), len(auto))
    differ = [int((a != b).sum()) for a, b in zip(auto, masks)]
    rows.append({"cut": cut, "found": len(masks), "masks_equal_to_AUTO": differ.count(0), "pixels_that_differ_from_AUTO": differ,
                 "largest_area_difference_percent": round(max(100 * abs(float(a.sum()) - float(b.sum())) / float(a.sum()) for a, b in zip(auto, masks)), 4)})
    print(json.dumps(rows[-1]))
(OUT / "mask-cause.json").write_text(json.dumps({"ultralytics": ultralytics.__version__, "model": MODEL, "device_mode": "CPU", "against": "AUTO in the server run", "rows": rows}, indent=1) + "\n")
