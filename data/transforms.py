"""
UAV-specific data augmentation transforms.

Wraps both Detectron2 transforms and Albumentations transforms and adds
a custom UAV altitude scaling augmentation.
"""

import random
from typing import List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np

import detectron2.data.transforms as T
from detectron2.data.transforms import Augmentation, AugInput


# --------------------------------------------------------------------------- #
# Albumentations wrapper
# --------------------------------------------------------------------------- #
class AlbumentationsWrapper(Augmentation):
    """
    Wraps an albumentations transform so it can be used inside a Detectron2
    AugmentationList.  Only image-level transforms are supported here
    (bounding boxes / masks are handled by the mapper separately).
    """

    def __init__(self, transform: A.BasicTransform):
        self.transform = transform

    def get_transform(self, image: np.ndarray) -> T.Transform:
        return _AlbTransform(self.transform, image)


class _AlbTransform(T.Transform):
    def __init__(self, transform: A.BasicTransform, image: np.ndarray):
        self.transform = transform
        self._orig = image

    def apply_image(self, img: np.ndarray) -> np.ndarray:
        result = self.transform(image=img)
        return result["image"]

    def apply_coords(self, coords: np.ndarray) -> np.ndarray:
        return coords  # coordinates unchanged for colour-only transforms

    def apply_segmentation(self, segmentation: np.ndarray) -> np.ndarray:
        return segmentation


# --------------------------------------------------------------------------- #
# UAV Altitude Scale
# --------------------------------------------------------------------------- #
class RandomAltitudeScale(Augmentation):
    """
    Simulates varying UAV altitude by randomly zooming in/out.

    Parameters
    ----------
    scale_range : Tuple[float, float]
        (min_scale, max_scale) where 1.0 = no change.
    p : float
        Probability of applying this transform.
    """

    def __init__(self, scale_range: Tuple[float, float] = (0.8, 1.2), p: float = 0.5):
        self.scale_range = scale_range
        self.p = p

    def get_transform(self, image: np.ndarray) -> T.Transform:
        if random.random() > self.p:
            return T.NoOpTransform()
        scale = random.uniform(*self.scale_range)
        h, w = image.shape[:2]
        new_h = int(h * scale)
        new_w = int(w * scale)
        return _AltitudeScaleTransform(new_h, new_w, h, w)


class _AltitudeScaleTransform(T.Transform):
    def __init__(self, new_h: int, new_w: int, orig_h: int, orig_w: int):
        self.new_h = new_h
        self.new_w = new_w
        self.orig_h = orig_h
        self.orig_w = orig_w

    def apply_image(self, img: np.ndarray) -> np.ndarray:
        resized = cv2.resize(img, (self.new_w, self.new_h))
        if self.new_h > self.orig_h or self.new_w > self.orig_w:
            # Zoom-in: crop centre
            y0 = max(0, (self.new_h - self.orig_h) // 2)
            x0 = max(0, (self.new_w - self.orig_w) // 2)
            resized = resized[y0:y0 + self.orig_h, x0:x0 + self.orig_w]
        else:
            # Zoom-out: pad with zeros
            pad_h = self.orig_h - self.new_h
            pad_w = self.orig_w - self.new_w
            resized = np.pad(
                resized,
                ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2), (0, 0)),
                mode="constant",
            )
        return resized

    def apply_coords(self, coords: np.ndarray) -> np.ndarray:
        scale_x = self.new_w / self.orig_w
        scale_y = self.new_h / self.orig_h
        coords[:, 0] *= scale_x
        coords[:, 1] *= scale_y
        return coords

    def apply_segmentation(self, segmentation: np.ndarray) -> np.ndarray:
        return cv2.resize(
            segmentation.astype(np.uint8),
            (self.orig_w, self.orig_h),
            interpolation=cv2.INTER_NEAREST,
        )


# --------------------------------------------------------------------------- #
# Build standard augmentation lists
# --------------------------------------------------------------------------- #
def build_train_augmentations(cfg: dict) -> List[Augmentation]:
    """
    Build training augmentation pipeline from config dict.

    Expected cfg keys (all optional with defaults):
      AUGMENTATION.RANDOM_FLIP
      AUGMENTATION.RANDOM_ROTATION
      AUGMENTATION.ROTATION_ANGLES
      AUGMENTATION.COLOR_JITTER
      AUGMENTATION.GAUSSIAN_NOISE
      AUGMENTATION.ALTITUDE_SCALE
      AUGMENTATION.ALTITUDE_SCALE_RANGE
      DATA.MIN_SIZE_TRAIN
      DATA.MAX_SIZE_TRAIN
    """
    aug_cfg = cfg.get("AUGMENTATION", {})
    data_cfg = cfg.get("DATA", {})

    augs: List[Augmentation] = []

    # Geometric
    if aug_cfg.get("RANDOM_FLIP", True):
        augs.append(T.RandomFlip(horizontal=True, vertical=False))
        augs.append(T.RandomFlip(horizontal=False, vertical=True))

    if aug_cfg.get("RANDOM_ROTATION", True):
        angles = aug_cfg.get("ROTATION_ANGLES", [-15, -10, -5, 0, 5, 10, 15])
        augs.append(T.RandomRotation(angles))

    if aug_cfg.get("ALTITUDE_SCALE", True):
        scale_range = tuple(aug_cfg.get("ALTITUDE_SCALE_RANGE", [0.8, 1.2]))
        augs.append(RandomAltitudeScale(scale_range=scale_range, p=0.5))

    # Resize
    min_sizes = data_cfg.get("MIN_SIZE_TRAIN", [640, 672, 704, 736, 768, 800])
    max_size = data_cfg.get("MAX_SIZE_TRAIN", 1333)
    augs.append(
        T.ResizeShortestEdge(
            short_edge_length=min_sizes,
            max_size=max_size,
            sample_style="choice",
        )
    )

    # Colour (via Albumentations)
    alb_transforms = []
    if aug_cfg.get("COLOR_JITTER", True):
        alb_transforms.append(
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.7)
        )
    if aug_cfg.get("GAUSSIAN_NOISE", True):
        alb_transforms.append(A.GaussNoise(var_limit=(10, 50), p=0.4))

    if alb_transforms:
        augs.append(AlbumentationsWrapper(A.Compose(alb_transforms)))

    return augs


def build_test_augmentations(cfg: dict) -> List[Augmentation]:
    """Minimal test-time transforms (resize only)."""
    data_cfg = cfg.get("DATA", {})
    return [
        T.ResizeShortestEdge(
            short_edge_length=data_cfg.get("MIN_SIZE_TEST", 800),
            max_size=data_cfg.get("MAX_SIZE_TEST", 1333),
        )
    ]
