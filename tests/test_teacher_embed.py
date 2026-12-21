import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from training.teacher_embed import embed_batch  # noqa: E402


def test_embeddings_have_unit_length():
    config = transformers.CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                           num_attention_heads=2, image_size=224, patch_size=32, projection_dim=16)
    model = transformers.CLIPVisionModelWithProjection(config).eval()
    images = np.random.default_rng(0).uniform(0, 255, (3, 224, 224, 3)).astype(np.float32)
    emb = embed_batch(model, images, "cpu")
    assert emb.shape == (3, 16) and emb.dtype == np.float16
    assert np.allclose(np.linalg.norm(emb.astype(np.float32), axis=1), 1.0, atol=1e-2)
