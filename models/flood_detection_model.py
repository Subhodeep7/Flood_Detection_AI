"""
Full Flood Detection Model — assembles all stages.

Stages active per configuration:
  Stage 1: HybridBackbone=False → Detectron2 Mask R-CNN
  Stage 2: HybridBackbone + AttentionFusion
  Stage 3: + WaterAwareAttention
  Stage 4: + ObjectTokenDecoder + QueryHead
  Stage 5: + GraphBuilder + DamageGNN
  Stage 6: All stages + multi-task heads + FloodDetectionLoss
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone.hybrid_backbone import HybridBackbone
from models.modules.water_attention import WaterAwareAttention
from models.decoder.object_token_decoder import ObjectTokenDecoder
from models.decoder.query_head import QueryHead
from models.graph.graph_builder import build_proximity_graph
from models.graph.damage_gnn import DamageGNN
from models.heads.damage_head import DamageHead, SubmergedHead, AccessibilityHead
from models.loss import FloodDetectionLoss


class FloodDetectionModel(nn.Module):
    """
    Full hybrid flood detection model integrating all 6 training stages.

    Architecture flow
    -----------------
    Input Image (B, 3, H, W)
        │
        ▼
    HybridBackbone (CNN-FPN + ViT + AttentionFusion)
        │  → {p3, p4, p5, p6}
        ▼
    WaterAwareAttention
        │  → {p3, p4, p5, p6}  (enhanced)
        ▼
    ObjectTokenDecoder
        │  → query_out (B, N_q, D)
        ▼
    QueryHead
        │  → class_logits, bbox_pred, mask_logits
        ▼
    DamageHead / SubmergedHead / AccessibilityHead
        │  → damage_logits, subm_pred, acc_pred
        ▼
    [GraphBuilder → DamageGNN]  (optional refinement)
        │  → refined damage/subm/acc predictions
        ▼
    FloodDetectionLoss (training only)

    Parameters
    ----------
    num_classes : int
        Semantic class count (background excluded).
    d_model : int
        Feature embedding dimension throughout the model.
    num_queries : int
        Number of learnable object queries.
    num_decoder_layers : int
        Transformer decoder layers.
    vit_model : str
        timm ViT model identifier.
    use_water_attention : bool
    use_graph : bool
    gnn_type : str  "GAT" | "GCN" | "SAGE"
    proximity_thresh : float
    loss_lambdas : dict  (optional override of default λ values)
    """

    def __init__(
        self,
        num_classes: int = 5,
        d_model: int = 256,
        num_queries: int = 100,
        num_decoder_layers: int = 6,
        vit_model: str = "vit_base_patch16_224",
        use_water_attention: bool = True,
        use_graph: bool = True,
        gnn_type: str = "GAT",
        proximity_thresh: float = 64.0,
        loss_lambdas: Optional[Dict] = None,
        cnn_pretrained: bool = True,
        vit_pretrained: bool = True,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.num_queries = num_queries
        self.use_water_attention = use_water_attention
        self.use_graph = use_graph
        self.proximity_thresh = proximity_thresh

        # ------------------------------------------------------------------ #
        # Stage 2: Hybrid Backbone
        # ------------------------------------------------------------------ #
        self.backbone = HybridBackbone(
            cnn_pretrained=cnn_pretrained,
            vit_pretrained=vit_pretrained,
            vit_model=vit_model,
            out_channels=d_model,
        )

        # ------------------------------------------------------------------ #
        # Stage 3: Water-Aware Attention
        # ------------------------------------------------------------------ #
        if use_water_attention:
            self.water_attn = WaterAwareAttention(channels=d_model)

        # ------------------------------------------------------------------ #
        # Stage 4: Object Token Decoder + QueryHead
        # ------------------------------------------------------------------ #
        self.decoder = ObjectTokenDecoder(
            d_model=d_model,
            nhead=8,
            num_layers=num_decoder_layers,
            num_queries=num_queries,
            num_classes=num_classes,
        )
        self.query_head = QueryHead(
            d_model=d_model,
            num_classes=num_classes,
            mask_scale="p3",
        )

        # ------------------------------------------------------------------ #
        # Stage 6: Multi-Task Heads
        # ------------------------------------------------------------------ #
        self.damage_head     = DamageHead(in_dim=d_model, num_classes=4)
        self.submerged_head  = SubmergedHead(in_dim=d_model)
        self.access_head     = AccessibilityHead(in_dim=d_model)

        # ------------------------------------------------------------------ #
        # Stage 5: Graph Damage Refinement
        # ------------------------------------------------------------------ #
        if use_graph:
            self.damage_gnn = DamageGNN(
                in_channels=d_model,
                hidden_dim=d_model,
                num_layers=2,
                gnn_type=gnn_type,
            )

        # ------------------------------------------------------------------ #
        # Loss
        # ------------------------------------------------------------------ #
        lambdas = loss_lambdas or {}
        self.criterion = FloodDetectionLoss(
            num_classes=num_classes,
            lambda_seg=lambdas.get("seg", 2.0),
            lambda_bbox=lambdas.get("bbox", 5.0),
            lambda_class=lambdas.get("class", 2.0),
            lambda_damage=lambdas.get("damage", 1.0),
            lambda_submerged=lambdas.get("submerged", 1.0),
            lambda_accessibility=lambdas.get("accessibility", 0.5),
        )

    # ---------------------------------------------------------------------- #
    def _run_backbone_and_attention(self, images: torch.Tensor):
        feats = self.backbone(images)
        if self.use_water_attention:
            feats = self.water_attn(feats)
        return feats

    def forward(
        self,
        images: torch.Tensor,                     # (B, 3, H, W)
        targets: Optional[List[Dict]] = None,     # present during training
    ) -> Dict:
        """
        Training:
            Returns dict with "total" loss and component losses.
        Inference:
            Returns dict with predictions:
              class_logits, bbox_pred, mask_logits,
              damage_logits, submerged_pred, access_pred
        """
        # ------------------------------------------------------------------ #
        # Backbone → Attention → FPN features
        # ------------------------------------------------------------------ #
        feats = self._run_backbone_and_attention(images)

        # ------------------------------------------------------------------ #
        # Object token decoder
        # ------------------------------------------------------------------ #
        query_out, feats = self.decoder(feats)    # (B, N_q, D)

        # ------------------------------------------------------------------ #
        # Query head predictions
        # ------------------------------------------------------------------ #
        head_out = self.query_head(query_out, feats)
        class_logits  = head_out["class_logits"]   # (B, N_q, C+1)
        bbox_pred     = head_out["bbox_pred"]       # (B, N_q, 4)
        mask_logits   = head_out["mask_logits"]     # (B, N_q, Hp, Wp)

        # ------------------------------------------------------------------ #
        # Multi-task heads
        # ------------------------------------------------------------------ #
        damage_logits  = self.damage_head(query_out)     # (B, N_q, 4)
        submerged_pred = self.submerged_head(query_out)  # (B, N_q, 1)
        access_pred    = self.access_head(query_out)     # (B, N_q, 1)

        # ------------------------------------------------------------------ #
        # Graph damage refinement (inference only — uses predicted boxes)
        # During training we skip GNN to decouple its training (Stage 5)
        # ------------------------------------------------------------------ #
        if self.use_graph and not self.training:
            B = query_out.shape[0]
            for b in range(B):
                graph = build_proximity_graph(
                    boxes=bbox_pred[b].detach(),
                    node_features=query_out[b].detach(),
                    proximity_thresh=self.proximity_thresh,
                )
                if graph.edge_index.shape[1] > 0:
                    d_ref, s_ref, a_ref = self.damage_gnn(
                        graph,
                        damage_logits[b],
                        submerged_pred[b],
                        access_pred[b],
                    )
                    damage_logits[b]  = d_ref
                    submerged_pred[b] = s_ref
                    access_pred[b]    = a_ref

        preds = {
            "class_logits":   class_logits,
            "bbox_pred":      bbox_pred,
            "mask_logits":    mask_logits,
            "damage_logits":  damage_logits,
            "submerged_pred": submerged_pred,
            "access_pred":    access_pred,
        }

        if self.training and targets is not None:
            losses = self.criterion(preds, targets)
            return losses

        return preds

    # ---------------------------------------------------------------------- #
    def predict_instances(
        self,
        images: torch.Tensor,
        score_threshold: float = 0.5,
    ) -> List[Dict]:
        """
        Convenience inference-only method.

        Returns a list of dicts (one per image) with:
          boxes, masks, class_ids, scores,
          damage_severity, submerged_area, road_accessibility
        """
        self.eval()
        with torch.no_grad():
            preds = self.forward(images)

        B = images.shape[0]
        results = []
        for b in range(B):
            scores, class_ids = preds["class_logits"][b].softmax(-1)[:, :-1].max(-1)
            keep = scores > score_threshold

            results.append({
                "boxes":              preds["bbox_pred"][b][keep].cpu(),
                "masks":              preds["mask_logits"][b][keep].sigmoid().cpu(),
                "class_ids":          class_ids[keep].cpu(),
                "scores":             scores[keep].cpu(),
                "damage_severity":    preds["damage_logits"][b][keep].argmax(-1).cpu(),
                "submerged_area":     preds["submerged_pred"][b][keep].squeeze(-1).cpu(),
                "road_accessibility": preds["access_pred"][b][keep].squeeze(-1).cpu(),
            })

        return results
