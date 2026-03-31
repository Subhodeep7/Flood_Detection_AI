"""Pytest smoke tests for the dataset loader."""

import json
import os
import tempfile

import numpy as np
import pytest
import torch

from data.dataset import load_flood_json, FloodDatasetMapper, FloodDataset


@pytest.fixture
def tiny_coco_dataset(tmp_path):
    """Creates a minimal in-memory COCO dataset on disk."""
    # Write a tiny image (black)
    import cv2
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    img_path = img_dir / "test.jpg"
    cv2.imwrite(str(img_path), np.zeros((256, 256, 3), dtype=np.uint8))

    ann = {
        "images": [{"id": 1, "file_name": "test.jpg", "height": 256, "width": 256}],
        "categories": [
            {"id": 1, "name": "building"},
            {"id": 2, "name": "vehicle"},
        ],
        "annotations": [
            {
                "id": 1, "image_id": 1, "category_id": 1,
                "bbox": [10, 10, 50, 60],
                "segmentation": [[10, 10, 60, 10, 60, 70, 10, 70]],
                "iscrowd": 0,
                "damage_severity": 2,
                "submerged_area_percentage": 0.6,
                "road_accessibility_score": 0.3,
            }
        ],
    }
    json_file = tmp_path / "ann.json"
    with open(json_file, "w") as f:
        json.dump(ann, f)

    return str(json_file), str(img_dir)


def test_load_flood_json(tiny_coco_dataset):
    json_file, img_dir = tiny_coco_dataset
    dicts = load_flood_json(json_file, img_dir)
    assert len(dicts) == 1
    assert dicts[0]["width"] == 256
    ann = dicts[0]["annotations"][0]
    assert ann["damage_severity"] == 2
    assert abs(ann["submerged_area_percentage"] - 0.6) < 1e-5


def test_mapper_train(tiny_coco_dataset):
    json_file, img_dir = tiny_coco_dataset
    dicts  = load_flood_json(json_file, img_dir)
    mapper = FloodDatasetMapper(is_train=True)
    out    = mapper(dicts[0])
    assert "image" in out
    assert out["image"].shape[0] == 3
    assert "instances" in out
    insts = out["instances"]
    assert hasattr(insts, "gt_damage_severity")
    assert hasattr(insts, "gt_submerged_area")
    assert hasattr(insts, "gt_accessibility")


def test_mapper_test(tiny_coco_dataset):
    json_file, img_dir = tiny_coco_dataset
    dicts  = load_flood_json(json_file, img_dir)
    mapper = FloodDatasetMapper(is_train=False)
    out    = mapper(dicts[0])
    assert "image" in out
    assert "instances" not in out  # dropped for eval
