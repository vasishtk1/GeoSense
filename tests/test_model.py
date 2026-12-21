import numpy as np
import pytest

pytest.importorskip("tensorflow")

from training.model import build_model, with_cam  # noqa: E402


def test_cam_average_equals_original_scores():
    model, body = build_model(13, pretrained=False)
    explain = with_cam(model, body)
    x = np.random.default_rng(0).uniform(0, 255, (2, 224, 224, 3)).astype("float32")
    logits, cam = explain(x, training=False)
    assert cam.shape == (2, 7, 7, 13)
    np.testing.assert_allclose(logits, model(x, training=False), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.mean(cam, axis=(1, 2)), logits, rtol=1e-4, atol=1e-4)
