import pytest
import torch

from amr_cil.models.heads import DynamicClassificationHead, FixedClassificationHead


def test_fixed_head_keeps_global_class_id_order():
    head = FixedClassificationHead(feature_dim=4, class_ids=(7, 1, 8))

    logits = head(torch.randn(2, 4))

    assert logits.shape == (2, 3)
    assert head.class_ids == (7, 1, 8)


def test_dynamic_head_expansion_preserves_old_parameters():
    head = DynamicClassificationHead(feature_dim=4, initial_class_ids=(7, 1))
    old_weight = head.linear.weight.detach().clone()
    old_bias = head.linear.bias.detach().clone()

    expansion = head.expand((8, 4))

    assert head.class_ids == (7, 1, 8, 4)
    assert torch.equal(head.linear.weight[:2], old_weight)
    assert torch.equal(head.linear.bias[:2], old_bias)
    assert expansion.old_class_ids == (7, 1)
    assert expansion.new_class_ids == (8, 4)


def test_dynamic_head_rejects_existing_or_duplicate_new_classes():
    head = DynamicClassificationHead(feature_dim=4, initial_class_ids=(0, 1))

    with pytest.raises(ValueError, match="new class"):
        head.expand((1, 2))
    with pytest.raises(ValueError, match="new class"):
        head.expand((2, 2))
