import importlib
import os
import sys
import types
from pathlib import Path

import pytest
import torch

MODULES = Path(__file__).resolve().parents[1] / "modules"
CUDA_VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES")
FIRST_GPU_OR_CPU = "cuda:0" if torch.cuda.is_available() else "cpu"
DETECTORS = pytest.mark.parametrize("model_name, output", [("bbox/face.pt", 0), ("segm/person.pt", 0), ("segm/person.pt", 1)],
                                    ids=["bbox model", "segm model, BBOX_DETECTOR", "segm model, SEGM_DETECTOR"])


@pytest.fixture(scope="module")
def provider(tmp_path_factory):
    models = tmp_path_factory.mktemp("models")
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.models_dir = str(models)
    folder_paths.supported_pt_extensions = {".pt"}
    folder_paths.folder_names_and_paths = {}
    folder_paths.add_model_folder_path = lambda name, path: folder_paths.folder_names_and_paths.setdefault(name, ([path], set()))
    folder_paths.get_user_directory = lambda: str(tmp_path_factory.mktemp("user"))
    folder_paths.get_filename_list = lambda name: [path.name for path in (models / "ultralytics" / name.removeprefix("ultralytics_")).iterdir()]
    folder_paths.get_full_path = lambda name, file: str(models / name / file)
    package = types.ModuleType("subpack_device_mode")
    package.__path__ = [str(MODULES)]
    torch_load = torch.load

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "folder_paths", folder_paths)
        patch.setitem(sys.modules, "subpack_device_mode", package)
        nodes = importlib.import_module("subpack_device_mode.subpack_nodes")
        from ultralytics import YOLO
        for name, config in (("bbox/face.pt", "yolov8n.yaml"), ("segm/person.pt", "yolov8n-seg.yaml")):
            path = models / "ultralytics" / name
            path.parent.mkdir(parents=True)
            YOLO(config).save(path)
        yield nodes.UltralyticsDetectorProvider
    torch.load = torch_load


def devices(detector):
    from ultralytics.nn.tasks import BaseModel
    seen = []

    def record(module, args):
        if isinstance(module, BaseModel):
            seen.append({str(args[0].device), *(str(weight.device) for weight in module.parameters())})

    image = torch.rand(1, 64, 96, 3)
    hook = torch.nn.modules.module.register_module_forward_pre_hook(record)
    try:
        detector.detect(image, 0.5, 0, 3.0)
        detect = set().union(*seen)
        seen.clear()
        detector.detect_combined(image, 0.5, 0)
        return {"detect": detect, "detect_combined": set().union(*seen)}
    finally:
        hook.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PyTorch sees no GPU, so AUTO detects on the CPU too")
@DETECTORS
def test_cpu_detects_on_the_cpu(provider, model_name, output):
    detector = provider().doit(model_name, device_mode="CPU")[output]
    assert devices(detector) == {"detect": {"cpu"}, "detect_combined": {"cpu"}}


@DETECTORS
def test_auto_detects_on_the_first_gpu_that_pytorch_sees_and_on_the_cpu_without_one(provider, model_name, output):
    detector = provider().doit(model_name, device_mode="AUTO")[output]
    assert devices(detector) == {"detect": {FIRST_GPU_OR_CPU}, "detect_combined": {FIRST_GPU_OR_CPU}}


@DETECTORS
def test_a_prompt_without_device_mode_detects_as_auto(provider, model_name, output):
    detector = provider().doit(model_name=model_name)[output]
    assert devices(detector) == {"detect": {FIRST_GPU_OR_CPU}, "detect_combined": {FIRST_GPU_OR_CPU}}


def test_a_cpu_detection_leaves_the_gpu_visible_to_the_process(provider):
    devices(provider().doit("bbox/face.pt", device_mode="CPU")[0])
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == CUDA_VISIBLE_DEVICES


def test_device_mode_is_the_last_widget_and_not_required(provider):
    inputs = provider.INPUT_TYPES()
    assert list(inputs["required"]) == ["model_name"]
    assert [*inputs["required"], *inputs["optional"]] == ["model_name", "device_mode"]
    assert inputs["optional"]["device_mode"][0] == ["AUTO", "CPU"]
