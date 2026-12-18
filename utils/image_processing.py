"""Medical and standard CT image loading, HU lung windowing, and mask-to-bbox utilities."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import IMAGE_TARGET_SIZE, LUNG_WINDOW_LEVEL, LUNG_WINDOW_WIDTH


class ImageLoadError(ValueError):
    """Raised when an uploaded or local CT image cannot be decoded or validated."""


@dataclass
class LoadedCTImage:
    """Container for a decoded 2D CT slice ready for inference and display."""

    rgb_uint8: np.ndarray  # (H, W, 3) uint8 RGB image for visualization and tensor conversion
    pil_image: Image.Image
    original_size: tuple[int, int]  # (width, height)
    source_format: str  # "PNG", "JPEG", "DICOM", etc.
    metadata: dict[str, Any]


def apply_ct_lung_window(
    hu_array: np.ndarray,
    window_level: float = LUNG_WINDOW_LEVEL,
    window_width: float = LUNG_WINDOW_WIDTH,
) -> np.ndarray:
    """Apply Hounsfield Unit lung windowing and normalize to uint8 [0, 255]."""
    arr = hu_array.astype(np.float32)
    low = window_level - window_width / 2.0
    high = window_level + window_width / 2.0
    arr = np.clip(arr, low, high)
    arr = ((arr - low) / max(high - low, 1e-6)) * 255.0
    return np.round(arr).astype(np.uint8)


def _decode_dicom_bytes(raw_bytes: bytes) -> LoadedCTImage:
    """Decode a DICOM CT slice, apply RescaleSlope/Intercept and lung windowing."""
    try:
        import pydicom
        from pydicom.errors import InvalidDicomError
    except ImportError as exc:
        raise ImageLoadError(
            "DICOM support requires pydicom. Please install pydicom in your environment."
        ) from exc

    try:
        ds = pydicom.dcmread(io.BytesIO(raw_bytes), force=False)
        pixel_array = ds.pixel_array
    except InvalidDicomError as exc:
        raise ImageLoadError("Invalid or corrupted DICOM file.") from exc
    except Exception as exc:
        raise ImageLoadError(f"Unable to decode DICOM pixel data: {exc}") from exc

    if pixel_array is None or pixel_array.size == 0:
        raise ImageLoadError("DICOM file contains empty pixel data.")

    # Handle multi-frame or color DICOM gracefully by selecting the middle axial slice
    frame_note = None
    if pixel_array.ndim == 3:
        # Check if (H, W, 3) RGB or (N, H, W) multi-frame
        if pixel_array.shape[-1] in (3, 4):
            rgb = pixel_array[..., :3].astype(np.uint8)
            pil_img = Image.fromarray(rgb)
            h, w = rgb.shape[:2]
            return LoadedCTImage(
                rgb_uint8=rgb,
                pil_image=pil_img,
                original_size=(w, h),
                source_format="DICOM",
                metadata={"modality": str(getattr(ds, "Modality", "CT"))},
            )
        mid_idx = pixel_array.shape[0] // 2
        pixel_array = pixel_array[mid_idx]
        frame_note = f"Multi-frame DICOM: extracted middle slice {mid_idx + 1}"
    elif pixel_array.ndim != 2:
        raise ImageLoadError(
            f"Unsupported DICOM dimensionality ({pixel_array.ndim}D). Expected 2D axial CT slice."
        )

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu = pixel_array.astype(np.float32) * slope + intercept

    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        hu = np.max(hu) - hu

    # If DICOM has explicit window center/width and looks non-HU, still use lung window if HU-like
    if np.min(hu) < -200.0 or np.max(hu) > 255.0:
        uint8_slice = apply_ct_lung_window(hu)
    else:
        # Fallback min-max scaling for pre-windowed secondary capture DICOMs
        lo, hi = float(np.min(hu)), float(np.max(hu))
        if hi > lo:
            uint8_slice = np.round(((hu - lo) / (hi - lo)) * 255.0).astype(np.uint8)
        else:
            uint8_slice = np.zeros_like(hu, dtype=np.uint8)

    rgb = np.stack([uint8_slice] * 3, axis=-1)
    pil_img = Image.fromarray(rgb, mode="RGB")
    h, w = rgb.shape[:2]
    meta = {
        "modality": str(getattr(ds, "Modality", "CT")),
        "slice_thickness": str(getattr(ds, "SliceThickness", "N/A")),
        "pixel_spacing": str(getattr(ds, "PixelSpacing", "N/A")),
    }
    if frame_note:
        meta["note"] = frame_note

    return LoadedCTImage(
        rgb_uint8=rgb,
        pil_image=pil_img,
        original_size=(w, h),
        source_format="DICOM",
        metadata=meta,
    )


def load_ct_image_from_bytes(raw_bytes: bytes, filename: str = "upload.png") -> LoadedCTImage:
    """Load and validate an uploaded CT image (PNG, JPG/JPEG, or DICOM) from raw bytes."""
    if not raw_bytes:
        raise ImageLoadError("Uploaded file is empty (0 bytes).")

    ext = Path(filename).suffix.lower()
    is_dicom_magic = len(raw_bytes) > 132 and raw_bytes[128:132] == b"DICM"

    if ext in {".dcm", ".dicom"} or is_dicom_magic:
        return _decode_dicom_bytes(raw_bytes)

    if ext not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ""}:
        raise ImageLoadError(
            f"Unsupported file format '{ext}'. Please upload a PNG, JPG/JPEG, or DICOM (.dcm) CT image."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            img.load()
            fmt = (img.format or ext.lstrip(".").upper() or "IMAGE").upper()

            if img.mode in ("I;16", "I", "F"):
                arr = np.array(img, dtype=np.float32)
                if np.min(arr) < -200.0:
                    arr_u8 = apply_ct_lung_window(arr)
                else:
                    lo, hi = float(np.min(arr)), float(np.max(arr))
                    arr_u8 = (
                        np.round(((arr - lo) / (hi - lo)) * 255.0).astype(np.uint8)
                        if hi > lo
                        else np.zeros_like(arr, dtype=np.uint8)
                    )
                rgb = np.stack([arr_u8] * 3, axis=-1)
                pil_rgb = Image.fromarray(rgb, mode="RGB")
            else:
                pil_rgb = img.convert("RGB")
                rgb = np.array(pil_rgb, dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise ImageLoadError(
            f"Could not decode '{filename}' as a valid image. Ensure the file is not corrupted."
        ) from exc
    except Exception as exc:
        raise ImageLoadError(f"Failed to read image '{filename}': {exc}") from exc

    h, w = rgb.shape[:2]
    if h < 32 or w < 32:
        raise ImageLoadError(f"Image resolution ({w}x{h}) is too small for CT nodule analysis.")

    return LoadedCTImage(
        rgb_uint8=rgb,
        pil_image=pil_rgb,
        original_size=(w, h),
        source_format=fmt,
        metadata={"width": w, "height": h, "channels": 3},
    )


def load_ct_image_from_path(image_path: str | Path) -> LoadedCTImage:
    """Load a CT image from a local file path."""
    path = Path(image_path)
    if not path.exists():
        raise ImageLoadError(f"Image file not found: {path}")
    return load_ct_image_from_bytes(path.read_bytes(), filename=path.name)


def resize_image_and_boxes(
    rgb_uint8: np.ndarray,
    boxes: list[list[float]],
    target_size: int = IMAGE_TARGET_SIZE,
) -> tuple[np.ndarray, list[list[float]]]:
    """Resize RGB image to (target_size, target_size) and scale [x1, y1, x2, y2] boxes."""
    orig_h, orig_w = rgb_uint8.shape[:2]
    if orig_h == target_size and orig_w == target_size:
        return rgb_uint8, [list(map(float, b)) for b in boxes]

    resized = cv2.resize(
        rgb_uint8, (target_size, target_size), interpolation=cv2.INTER_LINEAR
    )
    sx = target_size / float(orig_w)
    sy = target_size / float(orig_h)
    scaled_boxes: list[list[float]] = []
    for x1, y1, x2, y2 in boxes:
        nx1 = max(0.0, min(float(target_size - 1), x1 * sx))
        ny1 = max(0.0, min(float(target_size - 1), y1 * sy))
        nx2 = max(0.0, min(float(target_size), x2 * sx))
        ny2 = max(0.0, min(float(target_size), y2 * sy))
        if nx2 > nx1 + 1.0 and ny2 > ny1 + 1.0:
            scaled_boxes.append([nx1, ny1, nx2, ny2])
    return resized, scaled_boxes


def extract_bboxes_from_mask(
    mask_array: np.ndarray,
    min_box_size: int = 4,
    pad_px: int = 2,
) -> list[list[float]]:
    """Convert a 2D segmentation mask into tight [x_min, y_min, x_max, y_max] bounding boxes."""
    if mask_array.ndim == 3:
        mask_gray = cv2.cvtColor(mask_array, cv2.COLOR_RGB2GRAY)
    else:
        mask_gray = mask_array

    h, w = mask_gray.shape[:2]
    binary = (mask_gray > 127).astype(np.uint8)
    if np.sum(binary) == 0:
        binary = (mask_gray > 0).astype(np.uint8)
    if np.sum(binary) == 0:
        return []

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes: list[list[float]] = []
    for idx in range(1, num_labels):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw < min_box_size or bh < min_box_size:
            continue
        x1 = float(max(0, x - pad_px))
        y1 = float(max(0, y - pad_px))
        x2 = float(min(w, x + bw + pad_px))
        y2 = float(min(h, y + bh + pad_px))
        if x2 > x1 + 1.0 and y2 > y1 + 1.0:
            boxes.append([x1, y1, x2, y2])
    return boxes


def preprocess_for_model(rgb_uint8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image (H, W, 3) to float32 CHW tensor array in [0.0, 1.0]."""
    arr = rgb_uint8.astype(np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))
