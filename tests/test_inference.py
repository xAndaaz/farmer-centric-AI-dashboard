"""Real torch inference test (random weights). Skipped automatically if torch/timm are not installed.

Run on your machine:  pytest tests/test_inference.py -v
It proves: architecture builds, safe weights_only loading works for a plain
state_dict (the format the training script saves), and predict_image returns
well-formed top-3 predictions. It does NOT measure accuracy: that needs your
trained .pth and a held-out test set.
"""
import io

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
PIL = pytest.importorskip("PIL")

from PIL import Image

from utils import model_inference as mi


def _png(size=(300, 200)):
    buf = io.BytesIO()
    Image.new("RGB", size, (30, 140, 40)).save(buf, format="PNG")
    buf.seek(0)
    return buf


@pytest.fixture()
def random_weights(tmp_path, monkeypatch):
    model = timm.create_model(mi.MODEL_NAME, pretrained=False, num_classes=len(mi.CLASS_NAMES))
    path = tmp_path / mi.MODEL_FILENAME
    torch.save(model.state_dict(), path)  # same format as the training script
    monkeypatch.setattr(mi, "MODEL_PATH", path)
    mi.load_model.clear()
    yield path
    mi.load_model.clear()


def test_load_and_predict_shapes(random_weights):
    assert mi.weights_available()
    model = mi.load_model()
    preds = mi.predict_image(_png(), model, top_k=3)
    assert len(preds) == 3
    probs = [p["probability"] for p in preds]
    assert probs == sorted(probs, reverse=True)
    assert 0.0 < sum(probs) <= 1.0 + 1e-6
    assert all(p["label"] in mi.CLASS_NAMES for p in preds)


def test_predict_handles_rgba_and_grayscale(random_weights):
    model = mi.load_model()
    for mode in ("RGBA", "L"):
        buf = io.BytesIO()
        Image.new(mode, (80, 80)).save(buf, format="PNG")
        buf.seek(0)
        assert len(mi.predict_image(buf, model)) == 3


def test_missing_weights_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(mi, "MODEL_PATH", tmp_path / "nope.pth")
    mi.load_model.clear()
    with pytest.raises(FileNotFoundError):
        mi.load_model()


@pytest.mark.skipif(not (mi.MODEL_PATH.is_file()), reason="real weights not present in models/")
def test_real_weights_load():
    mi.load_model.clear()
    model = mi.load_model()
    preds = mi.predict_image(_png(), model)
    assert len(preds) == 3
