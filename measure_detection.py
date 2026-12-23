"""Measuring nodes for the runs of this evidence. They are not part of the pull request.

DetectionDevice: where the YOLO model ran since the node was last used, and the state of the process after it.
SegsNumbers:     the boxes, scores and mask hashes of a detection, and each mask at the size of the picture."""
import hashlib
import json
import os

import numpy as np
import torch
from ultralytics.nn.tasks import BaseModel

forwards = []


def record(module, args):
    if isinstance(module, BaseModel) and isinstance(args[0], torch.Tensor):
        forwards.append((str(args[0].device), ", ".join(sorted({str(weight.device) for weight in module.parameters()}))))


torch.nn.modules.module.register_module_forward_pre_hook(record)


class DetectionDevice:
    INPUT_TYPES = classmethod(lambda s: {"required": {"after": ("IMAGE",)}})
    RETURN_TYPES, FUNCTION, CATEGORY = ("STRING",), "read", "measure"

    def read(self, after):
        lines = [f"YOLO pass {n}: picture on {picture}, model weights on {weights}" for n, (picture, weights) in enumerate(forwards, 1)]
        forwards.clear()
        return ("\n".join([*lines, f"GPU visible to PyTorch: {torch.cuda.is_available()}",
                           f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}",
                           f"torch threads: {torch.get_num_threads()}"]),)


class SegsNumbers:
    INPUT_TYPES = classmethod(lambda s: {"required": {"segs": ("SEGS",)}})
    RETURN_TYPES, FUNCTION, CATEGORY = ("STRING", "MASK"), "read", "measure"

    def read(self, segs):
        found = [{"label": seg.label, "bbox": [float(v) for v in seg.bbox], "confidence": float(np.asarray(seg.confidence).reshape(-1)[0]),
                  "crop_region": [int(v) for v in seg.crop_region], "mask_area": float(np.asarray(seg.cropped_mask).sum()),
                  "mask_sha256": hashlib.sha256(np.asarray(seg.cropped_mask).tobytes()).hexdigest()} for seg in segs[1]]
        lines = [f"picture on {picture}, model weights on {weights}" for picture, weights in forwards]
        forwards.clear()
        state = {"detections": lines, "gpu_visible": torch.cuda.is_available(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                 "torch_threads": torch.get_num_threads(), "torch_gpu_memory_MiB": round(torch.cuda.memory_allocated() / 2**20, 2) if torch.cuda.is_available() else None}
        masks = torch.zeros(len(segs[1]), *segs[0])
        for mask, seg in zip(masks, segs[1]):
            x1, y1, x2, y2 = seg.crop_region
            mask[y1:y2, x1:x2] = torch.from_numpy(np.asarray(seg.cropped_mask).astype(np.float32))
        return (json.dumps({"state": state, "found": found}), masks)


NODE_CLASS_MAPPINGS = {"DetectionDevice": DetectionDevice, "SegsNumbers": SegsNumbers}
NODE_DISPLAY_NAME_MAPPINGS = {"DetectionDevice": "Detection device (measurement)", "SegsNumbers": "SEGS numbers (measurement)"}
