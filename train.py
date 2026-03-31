"""
Stage 1 Training Script — Baseline Mask R-CNN.

Usage:
    python train.py --config configs/stage1_baseline.yaml [--max-iter N] [--dry-run]
"""

import argparse
import logging
import os
import yaml

from detectron2.engine import launch
from detectron2.utils.logger import setup_logger

from models.baseline.mask_rcnn import build_mask_rcnn_cfg, FloodBaselineTrainer

logger = logging.getLogger("flood_detection")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stage-1 Mask R-CNN baseline")
    parser.add_argument("--config", default="configs/stage1_baseline.yaml",
                        help="Path to stage-1 YAML config")
    parser.add_argument("--max-iter", type=int, default=None,
                        help="Override MAX_ITER (useful for quick smoke tests)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint in OUTPUT_DIR")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run for 1 iteration and exit (no checkpoint saved)")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--num-machines", type=int, default=1)
    parser.add_argument("--machine-rank", type=int, default=0)
    parser.add_argument("--dist-url", default="auto")
    return parser.parse_args()


def train(args):
    setup_logger(name="flood_detection")

    # Load config
    with open(args.config, "r") as f:
        stage_cfg = yaml.safe_load(f)

    if args.max_iter is not None:
        stage_cfg.setdefault("SOLVER", {})["MAX_ITER"] = args.max_iter
    if args.dry_run:
        stage_cfg.setdefault("SOLVER", {})["MAX_ITER"] = 1
        stage_cfg.setdefault("SOLVER", {})["STEPS"] = []

    cfg = build_mask_rcnn_cfg(stage_cfg)

    logger.info("=" * 60)
    logger.info("Stage 1: Mask R-CNN Baseline Training")
    logger.info("Output dir: %s", cfg.OUTPUT_DIR)
    logger.info("=" * 60)

    trainer = FloodBaselineTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)

    if not args.dry_run:
        trainer.train()
        logger.info("Stage 1 training complete. Checkpoint saved to %s", cfg.OUTPUT_DIR)
    else:
        # Dry-run: one forward/backward to verify pipeline
        logger.info("Dry-run: running 1 iteration to verify pipeline.")
        trainer.train()
        logger.info("Dry-run complete.")


def main():
    args = parse_args()
    if args.num_gpus > 1:
        launch(
            train,
            args.num_gpus,
            num_machines=args.num_machines,
            machine_rank=args.machine_rank,
            dist_url=args.dist_url,
            args=(args,),
        )
    else:
        train(args)


if __name__ == "__main__":
    main()
