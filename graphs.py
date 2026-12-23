"""The graphs of the runs, as API prompts, and the calls to the server."""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

CHECKPOINT = "SDXL/realvisxlV40_v40Bakedvae.safetensors"
POSITIVE = "photo of a group of friends standing side by side on a city street, full body, smiling, daylight"
NEGATIVE = "lowres, blurry, deformed, cartoon"
SEED, PICTURE = 1017, "friends.png"
BBOX, SEGM = "bbox/face_yolov8m.pt", "segm/person_yolov8m-seg.pt"


def text_encoders():
    return {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CHECKPOINT}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": POSITIVE, "clip": ["1", 1]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": NEGATIVE, "clip": ["1", 1]}}}


def source():
    """The picture that every run detects on."""
    return {**text_encoders(),
            "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 1216, "height": 832, "batch_size": 1}},
            "5": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": SEED, "steps": 25, "cfg": 5.0, "sampler_name": "dpmpp_2m", "scheduler": "karras",
                                                        "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "denoise": 1.0}},
            "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
            "7": {"class_type": "PreviewImage", "inputs": {"images": ["6", 0]}}}


def provider(model, mode):
    """mode None: the prompt as it is saved today, without device_mode."""
    return {"class_type": "UltralyticsDetectorProvider", "inputs": {"model_name": model, **({"device_mode": mode} if mode else {})}}


def detection(model, mode):
    segm = model.startswith("segm")
    graph = {"4": {"class_type": "LoadImage", "inputs": {"image": PICTURE}}, "9": provider(model, mode)}
    kinds = [("20", "BboxDetectorSEGS", "bbox_detector", 0)] + ([("30", "SegmDetectorSEGS", "segm_detector", 1)] if segm else [])
    for node, kind, name, output in kinds:
        graph[node] = {"class_type": kind, "inputs": {name: ["9", output], "image": ["4", 0], "threshold": 0.5, "dilation": 10, "crop_factor": 3.0, "drop_size": 10, "labels": "all"}}
        graph[node + "1"] = {"class_type": "SegsNumbers", "inputs": {"segs": [node, 0]}}
        graph[node + "2"] = {"class_type": "PreviewAny", "inputs": {"source": [node + "1", 0]}}
        graph[node + "3"] = {"class_type": "MaskPreview", "inputs": {"mask": [node + "1", 1]}}
    return graph


def face_detailer(model, mode):
    graph = {**text_encoders(), "4": {"class_type": "LoadImage", "inputs": {"image": PICTURE}}, "9": provider(model, mode),
             "11": {"class_type": "FaceDetailer", "inputs": {
                 "image": ["4", 0], "model": ["1", 0], "clip": ["1", 1], "vae": ["1", 2], "positive": ["2", 0], "negative": ["3", 0], "bbox_detector": ["9", 0],
                 "guide_size": 512, "guide_size_for": True, "max_size": 1024, "seed": SEED, "steps": 20, "cfg": 5.0,
                 "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 0.5, "feather": 5, "noise_mask": True, "force_inpaint": True,
                 "bbox_threshold": 0.5, "bbox_dilation": 10, "bbox_crop_factor": 3.0, "sam_detection_hint": "center-1", "sam_dilation": 0,
                 "sam_threshold": 0.93, "sam_bbox_expansion": 0, "sam_mask_hint_threshold": 0.7, "sam_mask_hint_use_negative": "False", "drop_size": 10,
                 "wildcard": "", "cycle": 1, "inpaint_model": False, "noise_mask_feather": 20, "tiled_encode": False, "tiled_decode": False}},
             "12": {"class_type": "PreviewImage", "inputs": {"images": ["11", 0]}}, "13": {"class_type": "PreviewImage", "inputs": {"images": ["11", 1]}},
             "14": {"class_type": "DetectionDevice", "inputs": {"after": ["11", 0]}}, "15": {"class_type": "PreviewAny", "inputs": {"source": ["14", 0]}},
             "16": {"class_type": "MaskPreview", "inputs": {"mask": ["11", 3]}}}
    if model.startswith("segm"):
        graph["11"]["inputs"]["segm_detector_opt"] = ["9", 1]
    return graph


def control():
    """The sampling of FaceDetailer on a fixed square of the same picture, without a detector: a case that the change cannot reach."""
    detailer = face_detailer(BBOX, None)["11"]["inputs"]
    shared = ("guide_size", "guide_size_for", "max_size", "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "feather", "noise_mask", "force_inpaint", "wildcard", "cycle",
              "image", "model", "clip", "vae", "positive", "negative")
    return {**text_encoders(), "4": {"class_type": "LoadImage", "inputs": {"image": PICTURE}},
            "40": {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": 1216, "height": 832}},
            "41": {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": 256, "height": 256}},
            "42": {"class_type": "MaskComposite", "inputs": {"destination": ["40", 0], "source": ["41", 0], "x": 480, "y": 80, "operation": "add"}},
            "43": {"class_type": "MaskToSEGS", "inputs": {"mask": ["42", 0], "combined": False, "crop_factor": 1.5, "bbox_fill": False, "drop_size": 10, "contour_fill": False}},
            "11": {"class_type": "DetailerForEach", "inputs": {**{name: detailer[name] for name in shared}, "segs": ["43", 0]}},
            "12": {"class_type": "PreviewImage", "inputs": {"images": ["11", 0]}}}


class Server:
    def __init__(self, base):
        self.base = base

    def call(self, path, data=None):
        request = urllib.request.Request(self.base + path, None if data is None else json.dumps(data).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    def run(self, prompt, free=True):
        """The history entry of a prompt, or the refusal of the server. free: empty the cache of the server first, so that every node runs."""
        if free:
            self.call("/free", {"free_memory": True, "unload_models": True})
            time.sleep(2)
        status, body = self.call("/prompt", {"prompt": prompt})
        reply = json.loads(body)
        if status != 200:
            return {"http": status, "node_errors": reply["node_errors"]}
        return {"http": status, "node_errors": reply["node_errors"], **self.wait(reply["prompt_id"])}

    def wait(self, prompt_id):
        while True:
            entry = json.loads(self.call(f"/history/{prompt_id}")[1]).get(prompt_id)
            if entry:
                errors = [m[1]["exception_message"] for m in entry["status"]["messages"] if m[0] == "execution_error"]
                return {"prompt_id": prompt_id, "status": entry["status"]["status_str"], "errors": errors, "outputs": entry["outputs"]}
            time.sleep(0.3)

    def gpu_memory(self):
        """MiB that the tensors of PyTorch take on the GPU now, read without a prompt."""
        device = json.loads(self.call("/system_stats")[1])["devices"][0]
        return round((device["torch_vram_total"] - device["torch_vram_free"]) / 2**20, 2)

    def pictures(self, outputs, node):
        return [self.call("/view?" + urllib.parse.urlencode(image))[1] for image in outputs[node]["images"]]
