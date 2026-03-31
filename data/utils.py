"""
Dataset registration utilities and helpers.
"""

import os
import logging
from typing import Dict, List, Optional

from detectron2.data import DatasetCatalog, MetadataCatalog

from data.dataset import load_flood_json, FLOOD_CLASSES

logger = logging.getLogger(__name__)


def register_flood_dataset(
    name: str,
    json_file: str,
    image_root: str,
) -> None:
    """
    Register a flood segmentation dataset in Detectron2's global catalogs.

    Parameters
    ----------
    name : str
        Dataset name, e.g. "flood_train", "flood_val".
    json_file : str
        Absolute path to the COCO-format JSON annotation file.
    image_root : str
        Directory containing the images.
    """
    DatasetCatalog.register(
        name,
        lambda j=json_file, r=image_root: load_flood_json(j, r),
    )
    MetadataCatalog.get(name).set(
        thing_classes=FLOOD_CLASSES,
        json_file=json_file,
        image_root=image_root,
    )
    logger.info("Registered dataset '%s' from %s", name, json_file)


def register_all_flood_datasets(cfg: dict) -> None:
    """
    Register train / val / test splits based on paths from config dict.
    """
    data_cfg = cfg.get("DATA", {})

    splits = [
        ("flood_train", data_cfg.get("TRAIN_JSON", ""), data_cfg.get("TRAIN_IMAGES", "")),
        ("flood_val",   data_cfg.get("VAL_JSON",   ""), data_cfg.get("VAL_IMAGES",   "")),
        ("flood_test",  data_cfg.get("TEST_JSON",  ""), data_cfg.get("TEST_IMAGES",  "")),
    ]

    for name, json_file, image_root in splits:
        if json_file and os.path.exists(json_file):
            register_flood_dataset(name, json_file, image_root)
        else:
            logger.warning("Skipping registration of '%s': file not found: %s", name, json_file)


def collate_fn(batch: List[Dict]) -> List[Dict]:
    """
    Default collate function for Detectron2-style dicts.
    Detectron2 expects a plain list (not stacked tensors).
    """
    return batch


def get_split_indices(
    total: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[int]]:
    """
    Return index lists for train/val/test splits given a total count.
    Useful when splitting a single annotation file manually.
    """
    import random
    indices = list(range(total))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)
    return {
        "train": indices[:n_train],
        "val": indices[n_train:n_train + n_val],
        "test": indices[n_train + n_val:],
    }
