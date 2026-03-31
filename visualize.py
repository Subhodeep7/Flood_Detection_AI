"""
Visualization Utilities for UAV Flood Detection Predictions.

Usage:
    python visualize.py --config configs/stage6_multitask.yaml \
                        --weights output/stage6/model_final.pth \
                        --image path/to/uav_image.jpg \
                        --output output/viz/
"""

import argparse
import logging
import os
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import yaml

from data.dataset import FLOOD_CLASSES
from models.flood_detection_model import FloodDetectionModel

logger = logging.getLogger("flood_detection.viz")
logging.basicConfig(level=logging.INFO)

# --------------------------------------------------------------------------- #
# Colour palettes
# --------------------------------------------------------------------------- #

# Per-class mask colours (BGR for OpenCV)
CLASS_COLORS_BGR = {
    0: (86, 180, 233),   # building  — blue
    1: (230, 159, 0),    # vehicle   — orange
    2: (0, 158, 115),    # road      — green
    3: (213, 94, 0),     # debris    — red-orange
    4: (0, 114, 178),    # water     — dark blue
}

# Damage severity colour map: 0=safe, 1=minor, 2=moderate, 3=severe
SEVERITY_CMAP = {
    0: (0,   200,  0),   # green
    1: (0,   200, 255),  # yellow (BGR: 0,200,255→ #FF C800)
    2: (0,   100, 255),  # orange
    3: (0,   0,   220),  # red
}

SEVERITY_LABELS = {0: "None", 1: "Minor", 2: "Moderate", 3: "Severe"}


# --------------------------------------------------------------------------- #
# Core drawing primitives
# --------------------------------------------------------------------------- #

def apply_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    color_bgr: Tuple[int, int, int],
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a binary mask onto image with a given colour."""
    overlay  = image.copy()
    colored  = np.zeros_like(image)
    colored[mask > 0] = color_bgr
    cv2.addWeighted(colored, alpha, overlay, 1 - alpha, 0, overlay)
    # Draw contour
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, color_bgr, 2)
    return overlay


def draw_instance(
    image: np.ndarray,
    mask: np.ndarray,
    box: np.ndarray,            # [x1, y1, x2, y2] pixels
    class_id: int,
    score: float,
    damage_severity: int,
    submerged_area: float,
    road_accessibility: float,
) -> np.ndarray:
    """Draw one predicted instance on the image."""
    h, w = image.shape[:2]
    cls_name = FLOOD_CLASSES[class_id] if class_id < len(FLOOD_CLASSES) else "unknown"
    cls_color = CLASS_COLORS_BGR.get(class_id, (255, 255, 255))
    sev_color = SEVERITY_CMAP.get(damage_severity, (200, 200, 200))

    # Resize mask to image dimensions if needed
    if mask.shape != (h, w):
        mask_rs = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        mask_rs = mask.astype(np.uint8)

    image = apply_mask_overlay(image, mask_rs, cls_color)

    # Bounding box
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), sev_color, 2)

    # Label background
    label = (
        f"{cls_name} {score:.2f} | "
        f"Dmg:{SEVERITY_LABELS[damage_severity]} | "
        f"Sub:{submerged_area:.0%} | "
        f"Acc:{road_accessibility:.0%}"
    )
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    cv2.rectangle(image, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), sev_color, -1)
    cv2.putText(
        image, label,
        (x1 + 2, max(0, y1 - 4)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA,
    )

    return image


def draw_predictions(
    image_bgr: np.ndarray,
    result: Dict,
    score_threshold: float = 0.5,
    img_wh: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Draw all predicted instances on an input BGR image.

    Parameters
    ----------
    image_bgr : (H, W, 3) BGR numpy array
    result : dict from model.predict_instances()[0]
    score_threshold : filter low-confidence detections
    img_wh : (W, H) for denormalising box coordinates

    Returns
    -------
    annotated : (H, W, 3) BGR numpy array
    """
    h, w = image_bgr.shape[:2]
    img  = image_bgr.copy()
    n    = len(result.get("class_ids", []))

    for i in range(n):
        score = float(result["scores"][i])
        if score < score_threshold:
            continue

        mask  = result["masks"][i].numpy()     # already sigmoid-ed
        box_n = result["boxes"][i].numpy()     # cx, cy, w, h normalised
        cx, cy, bw, bh = box_n
        box_px = np.array([
            (cx - bw / 2) * w,
            (cy - bh / 2) * h,
            (cx + bw / 2) * w,
            (cy + bh / 2) * h,
        ])

        img = draw_instance(
            img,
            mask=mask > 0.5,
            box=box_px,
            class_id=int(result["class_ids"][i]),
            score=score,
            damage_severity=int(result["damage_severity"][i]),
            submerged_area=float(result["submerged_area"][i]),
            road_accessibility=float(result["road_accessibility"][i]),
        )

    return img


# --------------------------------------------------------------------------- #
# Comparison grid
# --------------------------------------------------------------------------- #

def save_comparison_grid(
    image_bgr: np.ndarray,
    pred_vis: np.ndarray,
    gt_vis: Optional[np.ndarray] = None,
    output_path: str = "output/comparison.jpg",
) -> None:
    """Save side-by-side: original | GT (if available) | prediction."""
    panels = [image_bgr]
    titles = ["Input"]
    if gt_vis is not None:
        panels.append(gt_vis)
        titles.append("Ground Truth")
    panels.append(pred_vis)
    titles.append("Prediction")

    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 6))
    if len(panels) == 1:
        axes = [axes]

    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.axis("off")

    # Legend
    patches = [
        mpatches.Patch(color=np.array(c[::-1]) / 255, label=FLOOD_CLASSES[i])
        for i, c in CLASS_COLORS_BGR.items()
    ]
    fig.legend(handles=patches, loc="lower center", ncol=5, fontsize=10)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Saved comparison grid to %s", output_path)


def plot_severity_distribution(result: Dict, output_path: str = "output/severity_dist.jpg"):
    """Bar chart of predicted damage severity distribution."""
    if len(result.get("damage_severity", [])) == 0:
        logger.warning("No predictions to plot severity distribution.")
        return

    severities = result["damage_severity"].numpy()
    counts = {k: len(severities[severities == k]) for k in range(4)}

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        [SEVERITY_LABELS[k] for k in range(4)],
        [counts[k] for k in range(4)],
        color=[np.array(SEVERITY_CMAP[k][::-1]) / 255 for k in range(4)],
    )
    ax.set_xlabel("Damage Severity", fontsize=12)
    ax.set_ylabel("Instance Count",  fontsize=12)
    ax.set_title("Predicted Damage Severity Distribution", fontsize=13, fontweight="bold")
    for bar, count in zip(bars, [counts[k] for k in range(4)]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(count), ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120)
    plt.close()
    logger.info("Saved severity distribution to %s", output_path)


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #

def build_model(cfg, weights, device):
    from models.flood_detection_model import FloodDetectionModel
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
    model.eval()
    return model


def parse_args():
    p = argparse.ArgumentParser(description="Visualise FloodDetectionModel predictions")
    p.add_argument("--config",   required=True)
    p.add_argument("--weights",  default="")
    p.add_argument("--image",    required=True, help="Path to input UAV image")
    p.add_argument("--output",   default="output/viz/", help="Output directory")
    p.add_argument("--thresh",   type=float, default=0.5)
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model = build_model(cfg, args.weights, device)

    # Load image
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not load image: {args.image}")

    h, w = img_bgr.shape[:2]
    img_rgb   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

    # Run inference
    results = model.predict_instances(img_tensor, score_threshold=args.thresh)
    result  = results[0]

    # Draw
    annotated = draw_predictions(img_bgr, result, score_threshold=args.thresh)

    # Save
    os.makedirs(args.output, exist_ok=True)
    base     = os.path.splitext(os.path.basename(args.image))[0]
    out_img  = os.path.join(args.output, f"{base}_predictions.jpg")
    cv2.imwrite(out_img, annotated)
    logger.info("Saved annotated image: %s", out_img)

    save_comparison_grid(
        img_bgr, annotated,
        output_path=os.path.join(args.output, f"{base}_comparison.jpg"),
    )
    plot_severity_distribution(
        result,
        output_path=os.path.join(args.output, f"{base}_severity_dist.jpg"),
    )


if __name__ == "__main__":
    main()
