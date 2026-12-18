"""CT scan preprocessing utilities for LUNA16 2D slices and 3D MetaImage (.mhd) volumes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config import IMAGE_TARGET_SIZE, LUNG_WINDOW_LEVEL, LUNG_WINDOW_WIDTH
from utils.image_processing import (
    apply_ct_lung_window,
    extract_bboxes_from_mask,
    preprocess_for_model,
    resize_image_and_boxes,
)


def world_to_voxel(
    world_coord: tuple[float, float, float],
    origin: tuple[float, float, float],
    spacing: tuple[float, float, float],
) -> tuple[int, int, int]:
    """Convert LUNA16 (x, y, z) world coordinates in mm to (x, y, z) voxel indices."""
    vx = int(round((world_coord[0] - origin[0]) / spacing[0]))
    vy = int(round((world_coord[1] - origin[1]) / spacing[1]))
    vz = int(round((world_coord[2] - origin[2]) / spacing[2]))
    return vx, vy, vz


def diameter_mm_to_bbox(
    center_xy: tuple[float, float],
    diameter_mm: float,
    spacing_xy: tuple[float, float],
    image_shape: tuple[int, int],
    pad_px: int = 4,
) -> list[float]:
    """Convert LUNA16 nodule center (col, row) and diameter_mm to [x1, y1, x2, y2]."""
    h, w = image_shape
    rx = max((diameter_mm / 2.0) / max(spacing_xy[0], 1e-4), 4.0) + pad_px
    ry = max((diameter_mm / 2.0) / max(spacing_xy[1], 1e-4), 4.0) + pad_px
    cx, cy = center_xy
    x1 = float(max(0.0, cx - rx))
    y1 = float(max(0.0, cy - ry))
    x2 = float(min(float(w), cx + rx))
    y2 = float(min(float(h), cy + ry))
    return [x1, y1, x2, y2]


def load_mhd_slice_with_window(
    mhd_path: str | Path,
    slice_index: int,
    window_level: float = LUNG_WINDOW_LEVEL,
    window_width: float = LUNG_WINDOW_WIDTH,
) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    """Load an axial slice from a LUNA16 .mhd/.raw volume with lung HU windowing."""
    import SimpleITK as sitk

    itk_img = sitk.ReadImage(str(mhd_path))
    vol = sitk.GetArrayFromImage(itk_img)  # (Z, Y, X)
    origin = tuple(float(v) for v in itk_img.GetOrigin())  # (X, Y, Z)
    spacing = tuple(float(v) for v in itk_img.GetSpacing())  # (X, Y, Z)

    z = int(np.clip(slice_index, 0, vol.shape[0] - 1))
    windowed = apply_ct_lung_window(vol[z], window_level=window_level, window_width=window_width)
    rgb = np.stack([windowed] * 3, axis=-1)
    return rgb, origin, spacing


__all__ = [
    "IMAGE_TARGET_SIZE",
    "apply_ct_lung_window",
    "diameter_mm_to_bbox",
    "extract_bboxes_from_mask",
    "load_mhd_slice_with_window",
    "preprocess_for_model",
    "resize_image_and_boxes",
    "world_to_voxel",
]
