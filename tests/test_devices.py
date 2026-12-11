"""Chọn thiết bị và gợi ý cấu hình (src/gatecount/devices.py)."""
import sys
import types

import pytest

from gatecount import devices as dv


@pytest.fixture(autouse=True)
def clear_cache():
    dv.detect_devices.cache_clear()
    yield
    dv.detect_devices.cache_clear()


def _fake_torch(cuda=False, mps=False):
    t = types.SimpleNamespace()
    t.cuda = types.SimpleNamespace(is_available=lambda: cuda, get_device_name=lambda i: "RTX Test")
    t.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))
    return t


def _fake_openvino(gpu=True):
    class Core:
        available_devices = ["CPU", "GPU"] if gpu else ["CPU"]

        def get_property(self, dev, name):
            return "Intel Arc Test"
    return types.SimpleNamespace(Core=Core)


def test_cpu_only_machine(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setitem(sys.modules, "openvino", None)        # import openvino -> ImportError
    devs = dv.detect_devices()
    assert [d.key for d in devs] == ["cpu"]
    assert dv.resolve_device("auto").key == "cpu"
    with pytest.raises(ValueError):
        dv.resolve_device("cuda")


def test_priority_nvidia_then_intel_then_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True))
    monkeypatch.setitem(sys.modules, "openvino", _fake_openvino())
    devs = dv.detect_devices()
    assert [d.key for d in devs] == ["cuda", "openvino", "cpu"]
    assert dv.resolve_device("auto").kind == "nvidia" and "RTX Test" in devs[0].label
    ov = dv.resolve_device("openvino")
    assert ov.backend == "openvino" and ov.device == "intel:gpu"


def test_intel_without_gpu_falls_back_to_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setitem(sys.modules, "openvino", _fake_openvino(gpu=False))
    assert dv.resolve_device("auto").key == "cpu"


def test_suggest_by_kind_and_fps():
    assert dv.suggest("nvidia", 30)["stride"] == 1 and dv.suggest("nvidia", 60)["stride"] == 2
    intel = dv.suggest("intel", 30)
    assert intel["imgsz"] == 960 and intel["stride"] == 3
    cpu = dv.suggest("cpu", 30)
    assert cpu["imgsz"] == 640 and cpu["display_fps"] <= 5 and cpu["stride"] >= 2
    assert dv.suggest("cpu", 60)["stride"] > cpu["stride"]
