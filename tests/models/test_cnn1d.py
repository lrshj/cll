import pytest
import torch

from amr_cil.models.cnn1d import CNN1D


def test_cnn1d_returns_features_and_logits():
    model = CNN1D(
        in_channels=2,
        channels=(16, 32),
        kernel_size=3,
        feature_dim=24,
        dropout=0.1,
        class_ids=(7, 1, 8),
        head_type="fixed",
    )
    inputs = torch.randn(5, 2, 128)

    features = model.extract_features(inputs)
    logits = model(inputs)

    assert features.shape == (5, 24)
    assert logits.shape == (5, 3)
    assert model.active_class_ids() == (7, 1, 8)


def test_cnn1d_dynamic_head_expands():
    model = CNN1D(
        in_channels=2,
        channels=(8,),
        kernel_size=3,
        feature_dim=12,
        dropout=0.0,
        class_ids=(7, 1),
        head_type="dynamic",
    )

    model.expand_classes((8, 4))

    assert model(torch.randn(3, 2, 32)).shape == (3, 4)
    assert model.active_class_ids() == (7, 1, 8, 4)


def test_cnn1d_rejects_invalid_input_shape():
    model = CNN1D(
        in_channels=2,
        channels=(8,),
        kernel_size=3,
        feature_dim=12,
        dropout=0.0,
        class_ids=(0, 1),
        head_type="fixed",
    )

    with pytest.raises(ValueError, match="shape"):
        model(torch.randn(3, 128, 2))
