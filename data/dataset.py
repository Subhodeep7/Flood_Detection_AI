"""
UAV Flood Damage Dataset Loader.

Extends Detectron2's DatasetMapper to load COCO-format annotations
with additional per-instance attributes:
  - damage_severity          (int 0-3)
  - submerged_area_percentage (float 0-1)
  - road_accessibility_score  (float 0-1)
"""

import os
import json
import copy
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

import detectron2.data.transforms as T
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data import detection_utils as utils
from detectron2.structures import BitMasks, Boxes, Instances, polygons_to_bitmask

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Class definitions
# --------------------------------------------------------------------------- #
FLOOD_CLASSES = ["building", "vehicle", "road", "debris", "water"]


def load_flood_json(json_file: str, image_root: str) -> List[Dict]:
    """
    Parse a COCO-format JSON annotation file, injecting extra flood attributes
    from each annotation dict into the returned Detectron2-style dataset dicts.

    Returns
    -------
    List of dicts with keys expected by Detectron2, plus per-instance extras.
    """
    with open(json_file, "r") as f:
        coco_data = json.load(f)

    # Build helper look-up tables
    id_to_image = {img["id"]: img for img in coco_data["images"]}
    id_to_category = {cat["id"]: cat["name"] for cat in coco_data["categories"]}

    # Group annotations by image id
    anns_by_image: Dict[int, List] = {}
    for ann in coco_data.get("annotations", []):
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    dataset_dicts = []
    for img_meta in coco_data["images"]:
        img_id = img_meta["id"]
        record: Dict = {
            "file_name": os.path.join(image_root, img_meta["file_name"]),
            "image_id": img_id,
            "height": img_meta["height"],
            "width": img_meta["width"],
        }

        annotations = anns_by_image.get(img_id, [])
        objs = []
        for ann in annotations:
            # Standard COCO fields
            category_name = id_to_category.get(ann["category_id"], "unknown")
            category_id = FLOOD_CLASSES.index(category_name) if category_name in FLOOD_CLASSES else 0

            obj: Dict = {
                "bbox": ann["bbox"],
                "bbox_mode": 1,  # BoxMode.XYWH_ABS
                "category_id": category_id,
                "segmentation": ann.get("segmentation", []),
                "iscrowd": ann.get("iscrowd", 0),
            }

            # Extra flood attributes (with safe defaults)
            obj["damage_severity"] = int(ann.get("damage_severity", 0))
            obj["submerged_area_percentage"] = float(ann.get("submerged_area_percentage", 0.0))
            obj["road_accessibility_score"] = float(ann.get("road_accessibility_score", 1.0))
            objs.append(obj)

        record["annotations"] = objs
        dataset_dicts.append(record)

    logger.info(
        "Loaded %d images with %d annotations from %s",
        len(dataset_dicts),
        sum(len(a) for a in anns_by_image.values()),
        json_file,
    )
    return dataset_dicts


# --------------------------------------------------------------------------- #
# DatasetMapper
# --------------------------------------------------------------------------- #
class FloodDatasetMapper:
    """
    Custom Detectron2 DatasetMapper that:
      1. Applies standard geometric/colour augmentations.
      2. Attaches per-instance flood attrs as extra tensor fields on Instances.

    Parameters
    ----------
    is_train : bool
        If True apply training augmentations; otherwise use test-time transforms.
    augmentations : list
        List of Detectron2-compatible augmentations.
    image_format : str
        "BGR" (Detectron2 default) or "RGB".
    use_instance_mask : bool
        Whether to load and process segmentation masks.
    """

    def __init__(
        self,
        is_train: bool = True,
        augmentations: Optional[List] = None,
        image_format: str = "BGR",
        use_instance_mask: bool = True,
    ):
        self.is_train = is_train
        self.image_format = image_format
        self.use_instance_mask = use_instance_mask

        if augmentations is None:
            if is_train:
                augmentations = [
                    T.RandomFlip(horizontal=True),
                    T.ResizeShortestEdge(
                        short_edge_length=[640, 672, 704, 736, 768, 800],
                        max_size=1333,
                        sample_style="choice",
                    ),
                ]
            else:
                augmentations = [
                    T.ResizeShortestEdge(short_edge_length=800, max_size=1333),
                ]
        self.augmentations = T.AugmentationList(augmentations)

    def __call__(self, dataset_dict: Dict) -> Dict:
        dataset_dict = copy.deepcopy(dataset_dict)

        # Load image
        image = utils.read_image(dataset_dict["file_name"], format=self.image_format)
        utils.check_image_size(dataset_dict, image)

        # Apply augmentations
        aug_input = T.AugInput(image)
        transforms = self.augmentations(aug_input)
        image = aug_input.image

        image_shape = image.shape[:2]  # (H, W)

        # Convert to tensor
        dataset_dict["image"] = torch.as_tensor(
            np.ascontiguousarray(image.transpose(2, 0, 1)), dtype=torch.float32
        )

        if not self.is_train:
            dataset_dict.pop("annotations", None)
            return dataset_dict

        # Process annotations
        annos = dataset_dict.pop("annotations", [])
        annos = [a for a in annos if a.get("iscrowd", 0) == 0]

        instances = self._annos_to_instances(annos, image_shape, transforms)
        dataset_dict["instances"] = utils.filter_empty_instances(instances)
        return dataset_dict

    def _annos_to_instances(
        self, annos: List[Dict], image_shape: Tuple[int, int], transforms
    ) -> Instances:
        """Convert annotation list → Detectron2 Instances with extra fields."""
        boxes = [utils.transform_instance_annotations(a, [transforms], image_shape)["bbox"] for a in annos]
        classes = [a["category_id"] for a in annos]

        instances = Instances(image_shape)
        instances.gt_boxes = Boxes(torch.tensor(boxes, dtype=torch.float32))
        instances.gt_classes = torch.tensor(classes, dtype=torch.int64)

        # Binary masks
        if self.use_instance_mask:
            masks = []
            for ann in annos:
                seg = ann.get("segmentation", [])
                if seg:
                    mask = polygons_to_bitmask(
                        [np.array(p) for p in seg],
                        image_shape[0],
                        image_shape[1],
                    )
                else:
                    mask = np.zeros(image_shape, dtype=np.uint8)
                masks.append(mask)
            if masks:
                instances.gt_masks = BitMasks(
                    torch.stack([torch.from_numpy(m) for m in masks])
                )

        # Extra flood attributes
        instances.gt_damage_severity = torch.tensor(
            [a["damage_severity"] for a in annos], dtype=torch.int64
        )
        instances.gt_submerged_area = torch.tensor(
            [a["submerged_area_percentage"] for a in annos], dtype=torch.float32
        )
        instances.gt_accessibility = torch.tensor(
            [a["road_accessibility_score"] for a in annos], dtype=torch.float32
        )
        return instances


# --------------------------------------------------------------------------- #
# Simple wrapped torch Dataset (for use outside Detectron2 trainer)
# --------------------------------------------------------------------------- #
class FloodDataset(Dataset):
    """
    Thin wrapper around the Detectron2-style dataset dicts with a mapper.
    Useful for custom training loops.
    """

    def __init__(self, dataset_dicts: List[Dict], mapper: FloodDatasetMapper):
        self.dataset_dicts = dataset_dicts
        self.mapper = mapper

    def __len__(self) -> int:
        return len(self.dataset_dicts)

    def __getitem__(self, idx: int) -> Dict:
        return self.mapper(self.dataset_dicts[idx])
