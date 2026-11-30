"""The model whitelist as the only way to an unrestricted load. Run with `python -m pytest` in this folder.

No model file is needed: the test makes a small YOLO model from the configuration that ships with ultralytics."""
import fractions
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

PACK = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def loads(tmp_path_factory):
    """The Subpack on a user folder of its own, with a record of the weights_only of every call that reaches PyTorch."""
    calls = []
    real_load = torch.load
    torch.load = lambda *args, **kwargs: (calls.append(kwargs.get("weights_only")), real_load(*args, **kwargs))[1]
    user = tmp_path_factory.mktemp("user")
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_user_directory = lambda: str(user)
    sys.modules["folder_paths"] = folder_paths
    package = types.ModuleType("subpack_modules")
    package.__path__ = [str(PACK / "modules")]
    sys.modules["subpack_modules"] = package
    spec = importlib.util.spec_from_file_location("subpack_modules.subcore", PACK / "modules" / "subcore.py")
    subcore = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = subcore
    spec.loader.exec_module(subcore)
    yield subcore, calls, Path(subcore.WHITELIST_FILE_PATH)
    torch.load = real_load


@pytest.fixture(scope="module")
def models(tmp_path_factory, loads):
    """A model as ultralytics saves it, and the same model with one object that a weights_only load refuses."""
    from ultralytics import YOLO

    folder = tmp_path_factory.mktemp("models")
    plain, legacy = folder / "plain.pt", folder / "legacy.pt"
    YOLO("yolov8n.yaml").save(plain)
    checkpoint = torch.load(plain, weights_only=False)
    checkpoint["legacy"] = fractions.Fraction(1, 3)
    torch.save(checkpoint, legacy)
    return plain, legacy


def test_a_model_is_loaded_with_weights_only(loads, models):
    subcore, calls, _ = loads
    calls.clear()
    assert type(subcore.load_yolo(str(models[0])).model).__name__ == "DetectionModel"
    assert calls == [True]


def test_a_refused_model_is_loaded_only_when_the_whitelist_names_it(loads, models):
    subcore, calls, whitelist = loads
    whitelist.write_text("")
    calls.clear()
    with pytest.raises(RuntimeError, match=r"add 'legacy.pt' to .*model-whitelist.txt"):
        subcore.load_yolo(str(models[1]))
    assert calls == [True]

    whitelist.write_text("legacy.pt\n")
    calls.clear()
    assert type(subcore.load_yolo(str(models[1])).model).__name__ == "DetectionModel"
    assert calls == [True, False]


def test_another_caller_of_ultralytics_is_not_restricted(loads, models):
    from ultralytics import YOLO
    import ultralytics.nn.tasks

    subcore, calls, whitelist = loads
    whitelist.write_text("")
    subcore.load_yolo(str(models[0]))
    calls.clear()
    assert not ultralytics.nn.tasks.SAFE_LOAD
    assert type(YOLO(str(models[1])).model).__name__ == "DetectionModel"
    assert calls == [False]
