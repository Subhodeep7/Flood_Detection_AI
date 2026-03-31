"""Pytest smoke tests for water attention, decoder, GNN, heads, loss, and full model."""

import pytest
import torch
import torch.nn.functional as F

from models.modules.water_attention import WaterAwareAttention
from models.decoder.object_token_decoder import ObjectTokenDecoder
from models.decoder.query_head import QueryHead
from models.graph.graph_builder import build_proximity_graph
from models.graph.damage_gnn import DamageGNN
from models.heads.damage_head import DamageHead, SubmergedHead, AccessibilityHead
from models.loss import FloodDetectionLoss, dice_loss, generalised_iou_loss
from models.flood_detection_model import FloodDetectionModel


B, D, H, W = 2, 256, 32, 32
N_Q = 10


@pytest.fixture
def dummy_feats():
    return {
        "p3": torch.randn(B, D, H, W),
        "p4": torch.randn(B, D, H // 2, W // 2),
        "p5": torch.randn(B, D, H // 4, W // 4),
        "p6": torch.randn(B, D, H // 8, W // 8),
    }


# --------------------------------------------------------------------------- #
# Water Attention
# --------------------------------------------------------------------------- #

def test_water_attention_shapes(dummy_feats):
    wat  = WaterAwareAttention(channels=D)
    out  = wat(dummy_feats)
    for scale in dummy_feats:
        assert out[scale].shape == dummy_feats[scale].shape
        assert not torch.isnan(out[scale]).any()


def test_water_attention_heatmaps(dummy_feats):
    wat  = WaterAwareAttention(channels=D)
    out, hmap = wat(dummy_feats, return_heatmaps=True)
    for scale in dummy_feats:
        assert hmap[scale].shape[1] == 1  # single-channel heatmap
        assert hmap[scale].min() >= 0.0 and hmap[scale].max() <= 1.0


# --------------------------------------------------------------------------- #
# Object Token Decoder
# --------------------------------------------------------------------------- #

def test_decoder_output_shapes(dummy_feats):
    dec = ObjectTokenDecoder(d_model=D, nhead=4, num_layers=2, num_queries=N_Q)
    q_out, feats_pass = dec(dummy_feats)
    assert q_out.shape == (B, N_Q, D)
    assert set(feats_pass.keys()) == set(dummy_feats.keys())


# --------------------------------------------------------------------------- #
# Query Head
# --------------------------------------------------------------------------- #

def test_query_head_shapes(dummy_feats):
    decoder = ObjectTokenDecoder(d_model=D, nhead=4, num_layers=2, num_queries=N_Q)
    q_out, feats = decoder(dummy_feats)
    head = QueryHead(d_model=D, num_classes=5, mask_scale="p3")
    out  = head(q_out, feats)
    assert out["class_logits"].shape  == (B, N_Q, 6)    # 5 + background
    assert out["bbox_pred"].shape     == (B, N_Q, 4)
    assert out["mask_logits"].shape[0] == B
    assert out["mask_logits"].shape[1] == N_Q
    # bbox must be in [0, 1]
    assert out["bbox_pred"].min() >= 0.0
    assert out["bbox_pred"].max() <= 1.0


# --------------------------------------------------------------------------- #
# Graph Builder + DamageGNN
# --------------------------------------------------------------------------- #

def test_graph_builder():
    boxes = torch.rand(5, 4)
    feats = torch.randn(5, D)
    graph = build_proximity_graph(boxes, feats, proximity_thresh=1.0, fully_connected=True)
    assert graph.x.shape == (5, D)
    assert graph.edge_index.shape[0] == 2


def test_damage_gnn_shapes():
    boxes = torch.rand(6, 4)
    feats = torch.randn(6, D)
    graph = build_proximity_graph(boxes, feats, proximity_thresh=1.0, fully_connected=True)

    gnn        = DamageGNN(in_channels=D, hidden_dim=64, num_layers=2, gnn_type="GAT", heads=2)
    dmg_raw    = torch.randn(6, 4)
    subm_raw   = torch.rand(6, 1)
    acc_raw    = torch.rand(6, 1)
    d_ref, s_ref, a_ref = gnn(graph, dmg_raw, subm_raw, acc_raw)
    assert d_ref.shape == (6, 4)
    assert s_ref.shape == (6, 1)
    assert a_ref.shape == (6, 1)
    assert s_ref.min() >= 0.0 and s_ref.max() <= 1.0


# --------------------------------------------------------------------------- #
# Multi-Task Heads
# --------------------------------------------------------------------------- #

def test_multi_task_heads():
    x = torch.randn(B, N_Q, D)
    damage  = DamageHead(in_dim=D)
    subm    = SubmergedHead(in_dim=D)
    access  = AccessibilityHead(in_dim=D)

    d_out = damage(x)
    assert d_out.shape == (B, N_Q, 4)

    s_out = subm(x)
    assert s_out.shape == (B, N_Q, 1)
    assert s_out.min() >= 0.0 and s_out.max() <= 1.0

    a_out = access(x)
    assert a_out.shape == (B, N_Q, 1)
    assert a_out.min() >= 0.0 and a_out.max() <= 1.0


# --------------------------------------------------------------------------- #
# Loss Functions
# --------------------------------------------------------------------------- #

def test_dice_loss_zero():
    pred   = torch.ones(4, 16, 16)
    target = torch.ones(4, 16, 16)
    loss   = dice_loss(pred, target)
    assert loss.item() < 0.01


def test_giou_loss_perfect():
    boxes = torch.tensor([[0.5, 0.5, 0.4, 0.4]])
    loss  = generalised_iou_loss(boxes, boxes)
    assert loss.item() < 1e-5


def _make_targets(n_gt=3, device="cpu"):
    return [{
        "labels":    torch.randint(0, 5, (n_gt,), device=device),
        "boxes":     torch.rand(n_gt, 4, device=device),
        "masks":     torch.randint(0, 2, (n_gt, 16, 16), device=device).float(),
        "damage_severity":            torch.randint(0, 4, (n_gt,), device=device),
        "submerged_area_percentage":  torch.rand(n_gt, device=device),
        "road_accessibility_score":   torch.rand(n_gt, device=device),
    }]


def test_flood_loss_non_nan():
    loss_fn = FloodDetectionLoss(num_classes=5)
    preds   = {
        "class_logits":   torch.randn(1, N_Q, 6),
        "bbox_pred":      torch.rand(1, N_Q, 4),
        "mask_logits":    torch.randn(1, N_Q, 16, 16),
        "damage_logits":  torch.randn(1, N_Q, 4),
        "submerged_pred": torch.rand(1, N_Q, 1),
        "access_pred":    torch.rand(1, N_Q, 1),
    }
    targets = _make_targets(n_gt=3)
    losses  = loss_fn(preds, targets)
    assert "total" in losses
    assert not torch.isnan(losses["total"])
    assert losses["total"].item() >= 0.0


# --------------------------------------------------------------------------- #
# Full Model
# --------------------------------------------------------------------------- #

def test_full_model_training_mode():
    model = FloodDetectionModel(
        num_classes=5, d_model=64, num_queries=8, num_decoder_layers=1,
        vit_model="vit_base_patch16_224",
        use_water_attention=True, use_graph=False,
        cnn_pretrained=False, vit_pretrained=False,
    )
    model.train()
    images  = torch.randn(1, 3, 256, 256)
    targets = _make_targets(n_gt=2)
    losses  = model(images, targets)
    assert "total" in losses
    assert not torch.isnan(losses["total"])


def test_full_model_inference_mode():
    model = FloodDetectionModel(
        num_classes=5, d_model=64, num_queries=8, num_decoder_layers=1,
        vit_model="vit_base_patch16_224",
        use_water_attention=True, use_graph=False,
        cnn_pretrained=False, vit_pretrained=False,
    )
    results = model.predict_instances(torch.randn(1, 3, 256, 256), score_threshold=0.0)
    assert len(results) == 1
    assert "boxes" in results[0]
    assert "masks" in results[0]
    assert "damage_severity" in results[0]
