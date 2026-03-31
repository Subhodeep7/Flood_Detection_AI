"""Pytest smoke tests for backbone components."""

import pytest
import torch

from models.backbone.cnn_branch import ResNetFPNCNNBranch
from models.backbone.vit_branch import ViTBranch
from models.backbone.attention_fusion import AttentionFusion
from models.backbone.hybrid_backbone import HybridBackbone


@pytest.fixture
def dummy_image():
    return torch.randn(2, 3, 256, 256)


def test_cnn_branch_output_shapes(dummy_image):
    model = ResNetFPNCNNBranch(pretrained=False)
    out   = model(dummy_image)
    assert set(out.keys()) == {"p3", "p4", "p5", "p6"}
    B = dummy_image.shape[0]
    assert out["p3"].shape == (B, 256, 32, 32)   # 256/8
    assert out["p4"].shape == (B, 256, 16, 16)   # 256/16
    assert out["p5"].shape == (B, 256, 8, 8)     # 256/32
    assert out["p6"].shape == (B, 256, 4, 4)     # 256/64


def test_vit_branch_output_shapes(dummy_image):
    model = ViTBranch(pretrained=False, out_channels=256, input_size=224)
    out   = model(dummy_image)
    assert set(out.keys()) == {"p3", "p4", "p5", "p6"}
    for k in ["p3", "p4", "p5", "p6"]:
        assert out[k].shape[0] == 2      # batch
        assert out[k].shape[1] == 256    # channels


def test_attention_fusion_shapes():
    B, C, H, W = 2, 256, 32, 32
    cnn_feats = {s: torch.randn(B, C, H >> i, W >> i) for i, s in enumerate(["p3","p4","p5","p6"])}
    vit_feats = {s: torch.randn(B, C, H >> i, W >> i) for i, s in enumerate(["p3","p4","p5","p6"])}
    fusion    = AttentionFusion(channels=C, num_heads=4)
    fused     = fusion(cnn_feats, vit_feats)
    for k in ["p3","p4","p5","p6"]:
        assert fused[k].shape == cnn_feats[k].shape


def test_hybrid_backbone_forward(dummy_image):
    model = HybridBackbone(cnn_pretrained=False, vit_pretrained=False)
    out   = model(dummy_image)
    assert set(out.keys()) == {"p3", "p4", "p5", "p6"}
    assert all(f.shape[1] == 256 for f in out.values())
    assert not any(torch.isnan(f).any() for f in out.values())
