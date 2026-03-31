"""
Combined Multi-Task Loss (Stage 6).

Total Loss = λ_seg   * segmentation_loss
           + λ_bbox  * bbox_loss
           + λ_class * class_loss
           + λ_dmg   * damage_classification_loss
           + λ_subm  * submerged_area_regression_loss
           + λ_acc   * accessibility_loss
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


# --------------------------------------------------------------------------- #
# Dice Loss
# --------------------------------------------------------------------------- #

def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred_flat = pred.flatten(1)
    tgt_flat = target.flatten(1).float()

    intersection = (pred_flat * tgt_flat).sum(dim=1)
    denom = pred_flat.sum(dim=1) + tgt_flat.sum(dim=1) + eps

    return 1.0 - (2.0 * intersection / denom).mean()


# --------------------------------------------------------------------------- #
# GIoU Loss
# --------------------------------------------------------------------------- #

def generalised_iou_loss(
    pred_boxes: torch.Tensor,
    tgt_boxes: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Boxes format: (cx, cy, w, h) normalized.
    """

    def to_xyxy(b):
        return torch.stack([
            b[:, 0] - b[:, 2] / 2,
            b[:, 1] - b[:, 3] / 2,
            b[:, 0] + b[:, 2] / 2,
            b[:, 1] + b[:, 3] / 2,
        ], dim=-1)

    p = to_xyxy(pred_boxes)
    g = to_xyxy(tgt_boxes)

    inter_x1 = torch.max(p[:, 0], g[:, 0])
    inter_y1 = torch.max(p[:, 1], g[:, 1])
    inter_x2 = torch.min(p[:, 2], g[:, 2])
    inter_y2 = torch.min(p[:, 3], g[:, 3])

    inter_area = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)

    p_area = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
    g_area = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])

    union = p_area + g_area - inter_area + 1e-6
    iou = inter_area / union

    enc_x1 = torch.min(p[:, 0], g[:, 0])
    enc_y1 = torch.min(p[:, 1], g[:, 1])
    enc_x2 = torch.max(p[:, 2], g[:, 2])
    enc_y2 = torch.max(p[:, 3], g[:, 3])

    enc_area = ((enc_x2 - enc_x1) * (enc_y2 - enc_y1)).clamp(min=1e-6)

    giou = iou - (enc_area - union) / enc_area

    loss = 1.0 - giou

    if reduction == "none":
        return loss

    return loss.mean()


# --------------------------------------------------------------------------- #
# Hungarian Matcher
# --------------------------------------------------------------------------- #

class HungarianMatcher(nn.Module):

    def __init__(self, cost_class=2.0, cost_bbox=5.0, cost_giou=2.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    @torch.no_grad()
    def forward(
        self,
        class_logits: torch.Tensor,
        bbox_pred: torch.Tensor,
        gt_classes: List[torch.Tensor],
        gt_boxes: List[torch.Tensor],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:

        B, N_q, _ = class_logits.shape
        indices = []

        for b in range(B):

            n_gt = len(gt_classes[b])

            if n_gt == 0:
                indices.append((
                    torch.zeros(0, dtype=torch.long),
                    torch.zeros(0, dtype=torch.long),
                ))
                continue

            probs = class_logits[b].softmax(-1)
            gt_cls = gt_classes[b]

            cls_cost = -probs[:, gt_cls]

            p_boxes = bbox_pred[b]
            g_boxes = gt_boxes[b]

            l1_cost = torch.cdist(p_boxes, g_boxes, p=1)

            # pairwise GIoU cost
            p_exp = p_boxes.unsqueeze(1).expand(-1, n_gt, -1).reshape(-1, 4)
            g_exp = g_boxes.unsqueeze(0).expand(N_q, -1, -1).reshape(-1, 4)

            giou_cost = generalised_iou_loss(
                p_exp,
                g_exp,
                reduction="none",
            ).view(N_q, n_gt)

            C = (
                self.cost_class * cls_cost
                + self.cost_bbox * l1_cost
                + self.cost_giou * giou_cost
            )

            row_ind, col_ind = linear_sum_assignment(C.cpu().numpy())

            indices.append((
                torch.as_tensor(row_ind, dtype=torch.long),
                torch.as_tensor(col_ind, dtype=torch.long),
            ))

        return indices


# --------------------------------------------------------------------------- #
# Full Flood Detection Loss
# --------------------------------------------------------------------------- #

class FloodDetectionLoss(nn.Module):

    def __init__(
        self,
        num_classes=5,
        lambda_seg=2.0,
        lambda_bbox=5.0,
        lambda_class=2.0,
        lambda_damage=1.0,
        lambda_submerged=1.0,
        lambda_accessibility=0.5,
    ):
        super().__init__()

        self.num_classes = num_classes

        self.lambda_seg = lambda_seg
        self.lambda_bbox = lambda_bbox
        self.lambda_class = lambda_class
        self.lambda_damage = lambda_damage
        self.lambda_submerged = lambda_submerged
        self.lambda_accessibility = lambda_accessibility

        self.matcher = HungarianMatcher(
            cost_class=lambda_class,
            cost_bbox=lambda_bbox,
            cost_giou=lambda_bbox,
        )

    def forward(self, preds: Dict, targets: List[Dict]) -> Dict[str, torch.Tensor]:

        B = preds["class_logits"].shape[0]
        device = preds["class_logits"].device

        gt_classes = [t["labels"].to(device) for t in targets]
        gt_boxes = [t["boxes"].to(device) for t in targets]
        gt_masks = [t["masks"].to(device) for t in targets]

        indices = self.matcher(
            preds["class_logits"],
            preds["bbox_pred"],
            gt_classes,
            gt_boxes,
        )

        seg_losses = []
        bbox_losses = []
        cls_losses = []

        dmg_losses = []
        subm_losses = []
        acc_losses = []

        for b, (pred_idx, gt_idx) in enumerate(indices):

            if len(pred_idx) == 0:
                continue

            pred_masks = preds["mask_logits"][b][pred_idx]
            tgt_masks = gt_masks[b][gt_idx]

            if pred_masks.shape[-2:] != tgt_masks.shape[-2:]:
                tgt_masks = F.interpolate(
                    tgt_masks.unsqueeze(1).float(),
                    size=pred_masks.shape[-2:],
                    mode="nearest",
                ).squeeze(1)

            seg_losses.append(
                F.binary_cross_entropy_with_logits(
                    pred_masks,
                    tgt_masks.float(),
                )
                + dice_loss(pred_masks.sigmoid(), tgt_masks)
            )

            pred_boxes = preds["bbox_pred"][b][pred_idx]
            tgt_boxes = gt_boxes[b][gt_idx]

            bbox_losses.append(
                F.l1_loss(pred_boxes, tgt_boxes)
                + generalised_iou_loss(pred_boxes, tgt_boxes)
            )

            tgt_cls = torch.full(
                (preds["class_logits"].shape[1],),
                self.num_classes,
                dtype=torch.long,
                device=device,
            )

            tgt_cls[pred_idx] = gt_classes[b][gt_idx]

            cls_losses.append(
                F.cross_entropy(preds["class_logits"][b], tgt_cls)
            )

            pred_dmg = preds["damage_logits"][b][pred_idx]
            tgt_dmg = targets[b]["damage_severity"].to(device)[gt_idx]

            dmg_losses.append(F.cross_entropy(pred_dmg, tgt_dmg))

            pred_subm = preds["submerged_pred"][b][pred_idx].squeeze(-1)
            tgt_subm = targets[b]["submerged_area_percentage"].to(device)[gt_idx]

            subm_losses.append(F.huber_loss(pred_subm, tgt_subm, delta=0.1))

            pred_acc = preds["access_pred"][b][pred_idx].squeeze(-1)
            tgt_acc = targets[b]["road_accessibility_score"].to(device)[gt_idx]

            acc_losses.append(F.huber_loss(pred_acc, tgt_acc, delta=0.1))

        def mean_or_zero(lst):
            return torch.stack(lst).mean() if lst else torch.tensor(0.0, device=device)

        losses = {}

        losses["seg_loss"] = mean_or_zero(seg_losses)
        losses["bbox_loss"] = mean_or_zero(bbox_losses)
        losses["class_loss"] = mean_or_zero(cls_losses)
        losses["damage_loss"] = mean_or_zero(dmg_losses)
        losses["submerged_loss"] = mean_or_zero(subm_losses)
        losses["access_loss"] = mean_or_zero(acc_losses)

        losses["total"] = (
            self.lambda_seg * losses["seg_loss"]
            + self.lambda_bbox * losses["bbox_loss"]
            + self.lambda_class * losses["class_loss"]
            + self.lambda_damage * losses["damage_loss"]
            + self.lambda_submerged * losses["submerged_loss"]
            + self.lambda_accessibility * losses["access_loss"]
        )

        return losses