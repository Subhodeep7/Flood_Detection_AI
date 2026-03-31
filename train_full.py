"""
Stage-wise Training Orchestrator — Stages 2 through 6.

Manages progressive training of the full FloodDetectionModel, selectively
freezing/unfreezing modules according to the active stage.

Usage:
    python train_full.py --config configs/stage2_hybrid.yaml --stage 2
    python train_full.py --config configs/stage6_multitask.yaml --stage 6
    python train_full.py --config configs/stage6_multitask.yaml --stage 6 --dry-run
"""

import argparse
import logging
import os
import time
from typing import Dict

import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import FloodDatasetMapper, load_flood_json, FloodDataset
from data.transforms import build_train_augmentations, build_test_augmentations
from data.utils import register_all_flood_datasets
from models.flood_detection_model import FloodDetectionModel

logger = logging.getLogger("flood_detection")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# --------------------------------------------------------------------------- #
# Argument Parsing
# --------------------------------------------------------------------------- #

def parse_args():
    parser = argparse.ArgumentParser(description="Stage-wise FloodDetection training")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--stage",    type=int,  required=True,
                        choices=[2, 3, 4, 5, 6], help="Training stage")
    parser.add_argument("--weights",  default=None,      help="Path to initial checkpoint")
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--dry-run",  action="store_true")
    parser.add_argument("--resume",   action="store_true")
    parser.add_argument("--device",   default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Freeze helpers
# --------------------------------------------------------------------------- #

def freeze_module(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = False


def unfreeze_module(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = True


def apply_stage_freezing(model: FloodDetectionModel, stage: int):
    """Freeze / unfreeze model components depending on training stage."""
    # Always unfreeze everything first
    unfreeze_module(model)

    if stage == 2:
        # Train hybrid backbone + fusion; freeze everything else
        freeze_module(model.decoder)
        freeze_module(model.query_head)
        freeze_module(model.damage_head)
        freeze_module(model.submerged_head)
        freeze_module(model.access_head)
        if hasattr(model, "water_attn"):
            freeze_module(model.water_attn)
        if hasattr(model, "damage_gnn"):
            freeze_module(model.damage_gnn)

    elif stage == 3:
        # Train water attention + backbone; freeze decoder and heads
        freeze_module(model.decoder)
        freeze_module(model.query_head)
        freeze_module(model.damage_head)
        freeze_module(model.submerged_head)
        freeze_module(model.access_head)
        if hasattr(model, "damage_gnn"):
            freeze_module(model.damage_gnn)

    elif stage == 4:
        # Train decoder + query head; freeze backbone and GNN
        freeze_module(model.backbone)
        if hasattr(model, "water_attn"):
            freeze_module(model.water_attn)
        freeze_module(model.damage_head)
        freeze_module(model.submerged_head)
        freeze_module(model.access_head)
        if hasattr(model, "damage_gnn"):
            freeze_module(model.damage_gnn)

    elif stage == 5:
        # Train GNN only; freeze everything else
        freeze_module(model.backbone)
        if hasattr(model, "water_attn"):
            freeze_module(model.water_attn)
        freeze_module(model.decoder)
        freeze_module(model.query_head)

    elif stage == 6:
        # Full end-to-end training; nothing frozen
        pass

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    logger.info("Stage %d: %d / %d parameters trainable", stage, n_train, n_total)


# --------------------------------------------------------------------------- #
# Data Loaders
# --------------------------------------------------------------------------- #

def build_loaders(cfg: dict) -> Dict[str, DataLoader]:
    data_cfg = cfg.get("DATA", {})
    train_augs = build_train_augmentations(cfg)
    val_augs   = build_test_augmentations(cfg)

    train_dicts = load_flood_json(data_cfg["TRAIN_JSON"], data_cfg["TRAIN_IMAGES"])
    val_dicts   = load_flood_json(data_cfg["VAL_JSON"],   data_cfg["VAL_IMAGES"])

    train_ds = FloodDataset(train_dicts, FloodDatasetMapper(is_train=True,  augmentations=train_augs))
    val_ds   = FloodDataset(val_dicts,   FloodDatasetMapper(is_train=False, augmentations=val_augs))

    batch_size = cfg.get("SOLVER", {}).get("IMS_PER_BATCH", 2)

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            collate_fn=lambda x: x,
            pin_memory=True,
            drop_last=True,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=2,
            collate_fn=lambda x: x,
        ),
    }


# --------------------------------------------------------------------------- #
# Build Optimiser + Scheduler
# --------------------------------------------------------------------------- #

def build_optimiser_scheduler(model: nn.Module, cfg: dict, max_iter: int):
    solver = cfg.get("SOLVER", {})
    lr     = solver.get("BASE_LR", 0.0001)
    wd     = solver.get("WEIGHT_DECAY", 0.0001)
    warmup = solver.get("WARMUP_ITERS", 1000)

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=wd,
    )

    warmup_sched = LinearLR(optimizer, start_factor=0.001, total_iters=warmup)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=max(max_iter - warmup, 1), eta_min=lr * 0.01)
    scheduler    = SequentialLR(optimizer, [warmup_sched, cosine_sched], milestones=[warmup])

    return optimizer, scheduler


# --------------------------------------------------------------------------- #
# Checkpoint Utilities
# --------------------------------------------------------------------------- #

def _ckpt_path(output_dir: str, iteration: int) -> str:
    return os.path.join(output_dir, f"model_iter{iteration:06d}.pth")


def save_checkpoint(model: nn.Module, optimizer, scheduler, iteration: int, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    path = _ckpt_path(output_dir, iteration)
    torch.save({
        "iteration": iteration,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }, path)
    # Symlink / overwrite final
    final = os.path.join(output_dir, "model_final.pth")
    torch.save({"iteration": iteration, "model": model.state_dict()}, final)
    logger.info("Checkpoint saved: %s", path)


def load_checkpoint(model: nn.Module, path: str, strict: bool = False):
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=strict)
    logger.info("Loaded checkpoint from %s", path)
    if missing:
        logger.warning("Missing keys: %s", missing[:5])
    if unexpected:
        logger.warning("Unexpected keys: %s", unexpected[:5])


# --------------------------------------------------------------------------- #
# Training Loop
# --------------------------------------------------------------------------- #

def train_stage(args, cfg: dict, stage: int):
    device    = torch.device(args.device)
    max_iter  = 1 if args.dry_run else cfg.get("SOLVER", {}).get("MAX_ITER", 10000)
    output_dir = cfg.get("OUTPUT_DIR", f"output/stage{stage}")
    ckpt_period = cfg.get("EVAL", {}).get("CHECKPOINT_PERIOD", 5000)
    log_period  = 50

    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Model
    # ------------------------------------------------------------------ #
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
        proximity_thresh=model_cfg.get("GNN_PROXIMITY_THRESH", 64.0),
    ).to(device)

    # Load initial weights if provided
    weights = args.weights or model_cfg.get("WEIGHTS", None)
    if weights and os.path.exists(weights):
        load_checkpoint(model, weights, strict=False)

    # Apply stage-specific freezing
    apply_stage_freezing(model, stage)

    # ------------------------------------------------------------------ #
    # Data & Optimiser
    # ------------------------------------------------------------------ #
    loaders = build_loaders(cfg)
    optimizer, scheduler = build_optimiser_scheduler(model, cfg, max_iter)

    # ------------------------------------------------------------------ #
    # Training Loop
    # ------------------------------------------------------------------ #
    model.train()
    data_iter = iter(loaders["train"])
    running_losses: Dict[str, float] = {}

    logger.info("Starting Stage %d training for %d iterations", stage, max_iter)
    start_time = time.time()

    for iteration in range(1, max_iter + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loaders["train"])
            batch = next(data_iter)

        # Move images to device
        images  = torch.stack([b["image"] for b in batch]).to(device)
        targets = []
        for b in batch:
            inst = b.get("instances", None)
            if inst is not None and len(inst) > 0:
                h, w = inst.image_size
                # Normalise boxes to [0, 1] (cx, cy, w, h)
                boxes = inst.gt_boxes.tensor.clone()
                boxes[:, [0, 2]] /= w
                boxes[:, [1, 3]] /= h
                # Convert x1y1x2y2 → cxcywh
                boxes_cxcywh = torch.stack([
                    (boxes[:, 0] + boxes[:, 2]) / 2,
                    (boxes[:, 1] + boxes[:, 3]) / 2,
                    boxes[:, 2] - boxes[:, 0],
                    boxes[:, 3] - boxes[:, 1],
                ], dim=-1)
                t = {
                    "labels":    inst.gt_classes.to(device),
                    "boxes":     boxes_cxcywh.to(device),
                    "masks":     inst.gt_masks.tensor.to(device) if hasattr(inst, "gt_masks") else
                                 torch.zeros(len(inst), h, w, device=device),
                    "damage_severity":           inst.gt_damage_severity.to(device),
                    "submerged_area_percentage": inst.gt_submerged_area.to(device),
                    "road_accessibility_score":  inst.gt_accessibility.to(device),
                }
            else:
                # Empty image
                t = {
                    "labels":    torch.zeros(0, dtype=torch.long, device=device),
                    "boxes":     torch.zeros(0, 4, device=device),
                    "masks":     torch.zeros(0, 1, 1, device=device),
                    "damage_severity":           torch.zeros(0, dtype=torch.long, device=device),
                    "submerged_area_percentage": torch.zeros(0, device=device),
                    "road_accessibility_score":  torch.zeros(0, device=device),
                }
            targets.append(t)

        optimizer.zero_grad()
        losses = model(images, targets)

        total_loss = losses["total"]
        total_loss.backward()

        # Gradient clipping
        clip_val = cfg.get("SOLVER", {}).get("CLIP_GRADIENTS", {}).get("CLIP_VALUE", 1.0)
        nn.utils.clip_grad_norm_(model.parameters(), clip_val)

        optimizer.step()
        scheduler.step()

        # Logging
        for k, v in losses.items():
            running_losses[k] = running_losses.get(k, 0.0) * 0.99 + float(v) * 0.01

        if iteration % log_period == 0 or iteration == 1:
            elapsed = time.time() - start_time
            lr_now  = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else optimizer.param_groups[0]["lr"]
            loss_str = " | ".join(f"{k}: {v:.4f}" for k, v in running_losses.items())
            logger.info(
                "[Stage %d | iter %d/%d | %.1fs] lr=%.2e | %s",
                stage, iteration, max_iter, elapsed, lr_now, loss_str
            )

        # Checkpoint
        if iteration % ckpt_period == 0 or iteration == max_iter:
            save_checkpoint(model, optimizer, scheduler, iteration, output_dir)

    logger.info("Stage %d training complete. Total time: %.1fs", stage, time.time() - start_time)


# --------------------------------------------------------------------------- #
# Entry Point
# --------------------------------------------------------------------------- #

def main():
    args = parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.max_iter is not None:
        cfg.setdefault("SOLVER", {})["MAX_ITER"] = args.max_iter

    train_stage(args, cfg, args.stage)


if __name__ == "__main__":
    main()
