"""
Stage 1 Baseline: Mask R-CNN with ResNet-50 + FPN (COCO pretrained).

Provides a utility function to build a Detectron2 CfgNode ready for
DefaultTrainer with the flood dataset registered.
"""

import os
from typing import Optional

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator
from detectron2.data import build_detection_train_loader, build_detection_test_loader

from data.dataset import FloodDatasetMapper
from data.transforms import build_train_augmentations, build_test_augmentations
from data.utils import register_all_flood_datasets


# --------------------------------------------------------------------------- #
# Config builder
# --------------------------------------------------------------------------- #

def build_mask_rcnn_cfg(
    stage_cfg: dict,
    output_dir: Optional[str] = None,
) -> "CfgNode":
    """
    Build a Detectron2 CfgNode for Mask R-CNN baseline.

    Parameters
    ----------
    stage_cfg : dict
        Parsed YAML config (e.g. from stage1_baseline.yaml).
    output_dir : str, optional
        Override output directory.

    Returns
    -------
    cfg : detectron2.config.CfgNode
    """
    register_all_flood_datasets(stage_cfg)

    cfg = get_cfg()
    cfg.merge_from_file(
        model_zoo.get_config_file(
            stage_cfg.get("MODEL", {}).get(
                "MASK_RCNN_CONFIG",
                "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
            )
        )
    )

    # Pretrained weights
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        stage_cfg.get("MODEL", {}).get(
            "MASK_RCNN_CONFIG",
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
        )
    )

    # Datasets
    cfg.DATASETS.TRAIN = ("flood_train",)
    cfg.DATASETS.TEST  = ("flood_val",)

    # ROI Heads
    num_classes = stage_cfg.get("MODEL", {}).get("NUM_CLASSES", 5)
    cfg.MODEL.ROI_HEADS.NUM_CLASSES   = num_classes
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = (
        stage_cfg.get("MODEL", {}).get("ROI_HEADS", {}).get("SCORE_THRESH_TEST", 0.5)
    )

    # Solver
    solver = stage_cfg.get("SOLVER", {})
    cfg.SOLVER.IMS_PER_BATCH = solver.get("IMS_PER_BATCH", 4)
    cfg.SOLVER.BASE_LR       = solver.get("BASE_LR", 0.00025)
    cfg.SOLVER.MAX_ITER      = solver.get("MAX_ITER", 50000)
    cfg.SOLVER.STEPS         = tuple(solver.get("STEPS", [35000, 45000]))
    cfg.SOLVER.GAMMA         = solver.get("GAMMA", 0.1)
    cfg.SOLVER.WEIGHT_DECAY  = solver.get("WEIGHT_DECAY", 0.0001)
    cfg.SOLVER.WARMUP_ITERS  = solver.get("WARMUP_ITERS", 1000)

    # Input
    data_cfg = stage_cfg.get("DATA", {})
    cfg.INPUT.MIN_SIZE_TRAIN = tuple(data_cfg.get("MIN_SIZE_TRAIN", [640, 672, 704, 736, 768, 800]))
    cfg.INPUT.MAX_SIZE_TRAIN = data_cfg.get("MAX_SIZE_TRAIN", 1333)
    cfg.INPUT.MIN_SIZE_TEST  = data_cfg.get("MIN_SIZE_TEST", 800)
    cfg.INPUT.MAX_SIZE_TEST  = data_cfg.get("MAX_SIZE_TEST", 1333)

    # Output
    cfg.OUTPUT_DIR = output_dir or stage_cfg.get("OUTPUT_DIR", "output/stage1")
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    cfg.SEED = stage_cfg.get("SEED", 42)
    cfg.freeze()
    return cfg


# --------------------------------------------------------------------------- #
# Custom Trainer with COCO Evaluator
# --------------------------------------------------------------------------- #

class FloodBaselineTrainer(DefaultTrainer):
    """
    Extends Detectron2 DefaultTrainer with a custom dataset mapper
    (includes extra flood attributes) and COCO evaluator.
    """

    @classmethod
    def build_train_loader(cls, cfg):
        # Re-parse augmentations from the YAML; here we use Detectron2 defaults
        mapper = FloodDatasetMapper(is_train=True)
        return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        mapper = FloodDatasetMapper(is_train=False)
        return build_detection_test_loader(cfg, dataset_name, mapper=mapper)

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, output_dir=output_folder)
