"""web/devices.py: CUDA first, then Apple Silicon MPS, then CPU; overrides."""
import pytest

from web import devices as D


@pytest.fixture
def fake(monkeypatch):
    state = {"cuda": False, "mps": False}
    monkeypatch.setattr(D, "cuda_available", lambda: state["cuda"])
    monkeypatch.setattr(D, "mps_available", lambda: state["mps"])
    for k in ("FRC_DEVICE", "FRC_USE_MPS", "FRC_YOLO_DEVICE"):
        monkeypatch.delenv(k, raising=False)
    return state


def test_order_cuda_then_mps_then_cpu(fake):
    assert D.best_device() == "cpu"
    fake["mps"] = True
    assert D.best_device() == "mps"
    fake["cuda"] = True
    assert D.best_device() == "cuda"


def test_mps_can_be_turned_off(fake, monkeypatch):
    fake["mps"] = True
    monkeypatch.setenv("FRC_USE_MPS", "0")
    assert D.best_device() == "cpu"


def test_forced_device(fake, monkeypatch):
    fake["mps"] = True
    monkeypatch.setenv("FRC_DEVICE", "cpu")
    assert D.best_device() == "cpu"
    monkeypatch.setenv("FRC_DEVICE", "cuda")
    with pytest.raises(RuntimeError):
        D.best_device()
    monkeypatch.setenv("FRC_DEVICE", "tpu")
    with pytest.raises(ValueError):
        D.best_device()


def test_yolo_device(fake, monkeypatch):
    assert D.yolo_device() == "cpu"
    fake["mps"] = True
    assert D.yolo_device() == "mps"
    monkeypatch.setenv("FRC_YOLO_DEVICE", "cpu")
    assert D.yolo_device() == "cpu"
    monkeypatch.delenv("FRC_YOLO_DEVICE")
    fake["cuda"] = True
    assert D.yolo_device() == 0


def test_helpers(fake):
    assert D.is_accelerated("mps") and D.is_accelerated("cuda:1") and not D.is_accelerated("cpu")
    assert D.autocast_device_type("mps") == "mps"
    assert D.autocast_device_type("cuda:0") == "cuda"
    assert D.autocast_device_type("cpu") == "cpu"
    D.empty_cache("cpu")  # no-op, no error


def test_ultralytics_patch_only_on_mps(fake, monkeypatch):
    from ultralytics.engine.model import Model
    monkeypatch.setattr(D, "_ULTRALYTICS_PATCHED", False)
    original = Model.predict
    assert D.patch_ultralytics_default_device() is False  # cpu: untouched
    assert Model.predict is original

    seen = {}

    def fake_predict(self, source=None, stream=False, predictor=None, **kw):
        seen.update(kw)
        return "ran"

    monkeypatch.setattr(Model, "predict", fake_predict)
    fake["mps"] = True
    assert D.patch_ultralytics_default_device() is True
    assert Model.predict(object(), "img") == "ran" and seen["device"] == "mps"
    seen.clear()
    Model.predict(object(), "img", device="cpu")  # an explicit device wins
    assert seen["device"] == "cpu"


def test_s4_embedder_uses_mps_on_a_mac(fake, monkeypatch, tmp_path):
    from web import embedder as E
    from web.students import s4_embedder as S4
    ck = tmp_path / "s4.pt"
    ck.write_bytes(b"x")
    monkeypatch.setattr(S4, "DEFAULT_CKPT", ck)
    assert E.resolve_embedder_backend("s4")[0] == "dinov3"
    fake["mps"] = True
    assert E.resolve_embedder_backend("s4") == ("s4", "")
