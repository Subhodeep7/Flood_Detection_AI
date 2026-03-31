"""
Evaluation Script — computes all metrics for the full flood detection model.

Metrics:
  • mAP@50–95       — COCO-standard via pycocotools
  • Dice Coefficient — mask quality
  • Boundary IoU    — mask boundary accuracy via erosion
  • Severity MAE    — damage severity prediction error
  • Submerged MAE   — submerged area regression error

Usage:
    python evaluate.py --config configs/stage6_multitask.yaml \
                       --weights output/stage6/model_final.pth \
                       --split val [--dry-run]
"""

import argparse
import json
import logging
import os
import tempfile
from typing import Dict, List

import numpy as np
import torch
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as coco_mask_utils
from scipy.ndimage import binary_erosion
from tqdm import tqdm

from data.dataset import FloodDatasetMapper, load_flood_json, FloodDataset
from data.transforms import build_test_augmentations
from models.flood_detection_model import FloodDetectionModel

logger = logging.getLogger("flood_detection.eval")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# --------------------------------------------------------------------------- #
# Metric helpers
# --------------------------------------------------------------------------- #

def dice_coefficient(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Dice = 2|P∩G| / (|P|+|G|)."""
    p = pred_mask.astype(bool).flatten()
    g = gt_mask.astype(bool).flatten()
    intersection = (p & g).sum()
    return (2.0 * intersection + eps) / (p.sum() + g.sum() + eps)


def boundary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray,
                 dilation_ratio: float = 0.02, eps: float = 1e-6) -> float:
    """
    Boundary IoU: IoU computed only on boundary pixels.
    Boundary = mask XOR eroded(mask).
    """
    def get_boundary(mask: np.ndarray) -> np.ndarray:
        h, w = mask.shape
        d = max(1, int(min(h, w) * dilation_ratio))
        struct = np.ones((d, d), dtype=bool)
        eroded = binary_erosion(mask.astype(bool), structure=struct)
        return mask.astype(bool) ^ eroded

    p_b = get_boundary(pred_mask)
    g_b = get_boundary(gt_mask)
    intersection = (p_b & g_b).sum()
    union = (p_b | g_b).sum()
    return float(intersection + eps) / float(union + eps)


# --------------------------------------------------------------------------- #
# Build model
# --------------------------------------------------------------------------- #

def build_model(cfg: dict, weights: str, device: torch.device) -> FloodDetectionModel:
    model_cfg = cfg.get("MODEL", {})
    model = FloodDetectionModel(
        num_classes=model_cfg.get("NUM_CLASSES", 5),
        d_model=model_cfg.get("HYBRID_FEAT_DIM", 256),
        num_queries=model_cfg.get("NUM_OBJECT_QUERIES", 100),
        num_decoder_layers=model_cfg.get("DECODER_LAYERS", 6),
        vit_model=model_cfg.get("VIT_MODEL", "vit_base_patch16_224"),
        use_water_attention=model_cfg.get("WATER_ATTENTION", True),
        use_graph=model_cfg.get("GRAPH_REFINEMENT", True),
        gnn_type=model_cfg.get("GNN_TYPE", "GAT"),
        cnn_pretrained=False,
        vit_pretrained=False,
    ).to(device)

    if weights and os.path.isfile(weights):
        ckpt  = torch.load(weights, map_location="cpu")
        state = ckpt.get("model", ckpt)
        model.load_state_dict(state, strict=False)
        logger.info("Loaded weights from %s", weights)
    else:
        logger.warning("No checkpoint found at %s — using random weights!", weights)

    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Evaluation loop
# --------------------------------------------------------------------------- #

def evaluate(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg  = cfg.get("DATA", {})
    split_key = args.split.upper()

    json_key   = f"{split_key}_JSON"
    image_key  = f"{split_key}_IMAGES"
    json_file  = data_cfg.get(json_key,  f"data/{args.split}/annotations.json")
    image_root = data_cfg.get(image_key, f"data/{args.split}/images")

    dataset_dicts = load_flood_json(json_file, image_root)
    if args.dry_run:
        dataset_dicts = dataset_dicts[:4]
        logger.info("Dry-run: limiting to 4 samples")

    mapper = FloodDatasetMapper(
        is_train=False,
        augmentations=build_test_augmentations(cfg),
    )
    dataset   = FloodDataset(dataset_dicts, mapper)
    loader    = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=2,
        collate_fn=lambda x: x,
    )

    model = build_model(cfg, args.weights, device)

    # Accumulators
    dice_scores, biou_scores = [], []
    sev_preds, sev_gts = [], []
    subm_preds, subm_gts = [], []

    coco_results = []          # for mAP
    coco_gt_json = {"images": [], "annotations": [], "categories": []}
    ann_id_counter = 1

    if not args.dry_run:
        # Build COCO GT for mAP
        with open(json_file) as jf:
            coco_gt_raw = json.load(jf)
        coco_gt_json = coco_gt_raw

    logger.info("Running inference on %d samples…", len(dataset))

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            sample = batch[0]
            image  = sample["image"].unsqueeze(0).to(device)
            img_id = sample["image_id"]

            preds_dict = model.predict_instances(image, score_threshold=0.3)
            result     = preds_dict[0]

            # ----- Segmentation Metrics -----
            if "instances" in sample:
                insts = sample["instances"]
                gt_masks_list = insts.gt_masks.tensor.cpu().numpy() if hasattr(insts, "gt_masks") else []

                pred_masks = result["masks"].numpy()  # (N_pred, Hp, Wp)
                h, w       = image.shape[-2], image.shape[-1]

                for gt_m in gt_masks_list:
                    # Match to best-IoU predicted mask
                    if len(pred_masks) == 0:
                        dice_scores.append(0.0)
                        biou_scores.append(0.0)
                        continue

                    # Resize predicted masks to GT size
                    import torch.nn.functional as F
                    pred_masks_rs = F.interpolate(
                        torch.from_numpy(pred_masks).unsqueeze(1),
                        size=gt_m.shape, mode="nearest"
                    ).squeeze(1).numpy() > 0.5

                    ious = [(pred_masks_rs[i] & gt_m.astype(bool)).sum() /
                            (pred_masks_rs[i] | gt_m.astype(bool)).sum().clip(min=1)
                            for i in range(len(pred_masks_rs))]
                    best = int(np.argmax(ious))

                    dice_scores.append(dice_coefficient(pred_masks_rs[best], gt_m))
                    biou_scores.append(boundary_iou(pred_masks_rs[best], gt_m))

                # ----- Damage / Submerged Metrics -----
                if hasattr(insts, "gt_damage_severity") and len(result["damage_severity"]) > 0:
                    sev_preds.extend(result["damage_severity"].tolist())
                    sev_gts.extend(insts.gt_damage_severity.tolist()[:len(result["damage_severity"])])

                if hasattr(insts, "gt_submerged_area") and len(result["submerged_area"]) > 0:
                    subm_preds.extend(result["submerged_area"].tolist())
                    subm_gts.extend(insts.gt_submerged_area.tolist()[:len(result["submerged_area"])])

            # ----- Collect COCO predictions for mAP -----
            for n in range(len(result["class_ids"])):
                box = result["boxes"][n].tolist()
                # Convert cx,cy,w,h → x1,y1,w,h for COCO
                cx, cy, bw, bh = box
                x1 = (cx - bw / 2) * w
                y1 = (cy - bh / 2) * h
                coco_results.append({
                    "image_id":   img_id,
                    "category_id": int(result["class_ids"][n]) + 1,  # 1-indexed
                    "bbox":       [x1, y1, bw * w, bh * h],
                    "score":      float(result["scores"][n]),
                    "segmentation": [],
                })

    # ----- mAP via pycocotools -----
    mAP_50_95 = float("nan")
    if not args.dry_run and coco_results:
        try:
            coco_gt   = COCO(json_file)
            coco_dt   = coco_gt.loadRes(coco_results)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
            mAP_50_95 = float(coco_eval.stats[0])
        except Exception as e:
            logger.warning("mAP computation failed: %s", e)

    # ----- Summarise -----
    mean_dice = float(np.mean(dice_scores))    if dice_scores  else float("nan")
    mean_biou = float(np.mean(biou_scores))    if biou_scores  else float("nan")
    sev_mae   = float(np.mean(np.abs(np.array(sev_preds) - np.array(sev_gts)))) if sev_preds else float("nan")
    subm_mae  = float(np.mean(np.abs(np.array(subm_preds) - np.array(subm_gts)))) if subm_preds else float("nan")

    metrics = {
        "mAP@50-95":       mAP_50_95,
        "Dice Coefficient": mean_dice,
        "Boundary IoU":    mean_biou,
        "Severity MAE":    sev_mae,
        "Submerged MAE":   subm_mae,
    }

    logger.info("=" * 50)
    logger.info("Evaluation Results (%s split)", args.split)
    logger.info("=" * 50)
    for k, v in metrics.items():
        logger.info("  %-25s %.4f", k, v)
    logger.info("=" * 50)

    # Save results JSON
    out_path = os.path.join(
        cfg.get("OUTPUT_DIR", "output"),
        f"metrics_{args.split}.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics saved to %s", out_path)

    return metrics


# --------------------------------------------------------------------------- #

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate FloodDetectionModel")
    parser.add_argument("--config",   required=True)
    parser.add_argument("--weights",  default="")
    parser.add_argument("--split",    default="val", choices=["train", "val", "test"])
    parser.add_argument("--dry-run",  action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
