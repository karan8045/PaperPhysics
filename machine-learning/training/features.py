"""Lightweight CPU-only feature extraction for PaperPhysics diagram images.

Uses only OpenCV and NumPy (Apple-Silicon friendly, zero CUDA or deep-learning
dependencies). Works identically during training, standalone evaluation, and
live inference.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

FEATURE_IMAGE_SIZE: int = 160
HOG_IMAGE_SIZE: int = 64
DOWNSAMPLE_SIZE: int = 16

FEATURE_SPEC: dict[str, Any] = {
    "version": "1.0",
    "image_size": FEATURE_IMAGE_SIZE,
    "downsample_size": DOWNSAMPLE_SIZE,
    "hog": {
        "win_size": [HOG_IMAGE_SIZE, HOG_IMAGE_SIZE],
        "block_size": [16, 16],
        "block_stride": [16, 16],
        "cell_size": [8, 8],
        "nbins": 9,
    },
    "components": [
        "downsampled_ink_16x16",
        "hog_64x64_576",
        "hu_moments_7",
        "global_and_bbox_11",
        "spatial_grid_4x4_16",
        "sobel_orientation_8",
        "projections_8",
        "contour_geometry_5",
    ],
}

_HOG_DESCRIPTOR = cv2.HOGDescriptor(
    _winSize=(HOG_IMAGE_SIZE, HOG_IMAGE_SIZE),
    _blockSize=(16, 16),
    _blockStride=(16, 16),
    _cellSize=(8, 8),
    _nbins=9,
)


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[:, :, 0]
    elif image.ndim == 3 and image.shape[2] >= 3:
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _letterbox_resize(gray: np.ndarray, target_size: int = FEATURE_IMAGE_SIZE) -> np.ndarray:
    """Resize preserving aspect ratio, padding with estimated paper tone."""
    h, w = gray.shape[:2]
    if h == target_size and w == target_size:
        return gray
    scale = min(target_size / float(w), target_size / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interp)

    paper_val = int(np.percentile(gray, 88))
    canvas = np.full((target_size, target_size), paper_val, dtype=np.uint8)
    y0 = (target_size - new_h) // 2
    x0 = (target_size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def preprocess_diagram(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return illumination-normalized ``(ink_float_01, binary_mask_u8)``.

    Dark pen strokes on light paper are mapped toward ``1.0`` (foreground ``255``
    in the binary mask). Handles blank pages without amplifying sensor noise.
    """
    gray = _to_grayscale(image)
    gray = _letterbox_resize(gray, FEATURE_IMAGE_SIZE)

    # Background estimation via large Gaussian blur to remove uneven lighting.
    gray_f = gray.astype(np.float32)
    bg = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=17.0, sigmaY=17.0)
    bg = np.maximum(bg, 25.0)
    normalized = np.clip((gray_f / bg) * 255.0, 0.0, 255.0)

    # Invert so strokes are bright; suppress weak background fluctuations.
    ink = np.clip((242.0 - normalized) / 180.0, 0.0, 1.0)
    ink_u8 = (ink * 255.0).astype(np.uint8)

    # Only threshold if there is meaningful contrast (avoid turning blank pages into noise).
    p99 = float(np.percentile(ink_u8, 99.5))
    if p99 < 42.0:
        binary = np.zeros_like(ink_u8)
    else:
        _, binary = cv2.threshold(ink_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Drop isolated 1-pixel specks.
        if cv2.countNonZero(binary) > 20:
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return ink.astype(np.float32), binary


def _signed_log_hu_moments(binary: np.ndarray) -> np.ndarray:
    moments = cv2.moments(binary, binaryImage=True)
    if moments["m00"] <= 1e-6:
        return np.zeros(7, dtype=np.float32)
    hu = cv2.HuMoments(moments).flatten()
    out = np.zeros(7, dtype=np.float32)
    for i, val in enumerate(hu):
        if abs(val) > 1e-18:
            out[i] = float(-math.copysign(1.0, val) * math.log10(abs(val)))
    return np.clip(out, -20.0, 20.0)


def _orientation_histogram(ink_u8: np.ndarray, bins: int = 8) -> np.ndarray:
    gx = cv2.Sobel(ink_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ink_u8, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang = (np.arctan2(gy, gx) + math.pi) % math.pi  # unsigned [0, pi)
    hist, _ = np.histogram(ang, bins=bins, range=(0.0, math.pi), weights=mag)
    total = float(hist.sum())
    if total > 1e-6:
        hist = hist / total
    return hist.astype(np.float32)


def _spatial_grid(ink: np.ndarray, grid: int = 4) -> np.ndarray:
    pooled = cv2.resize(ink, (grid, grid), interpolation=cv2.INTER_AREA)
    return pooled.flatten().astype(np.float32)


def _projection_summaries(ink: np.ndarray) -> np.ndarray:
    h_proj = ink.mean(axis=1)
    v_proj = ink.mean(axis=0)
    h_bins = np.array([chunk.mean() for chunk in np.array_split(h_proj, 4)], dtype=np.float32)
    v_bins = np.array([chunk.mean() for chunk in np.array_split(v_proj, 4)], dtype=np.float32)
    return np.concatenate([h_bins, v_bins])


def _contour_geometry(binary: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(5, dtype=np.float32)

    valid_areas = []
    circularities = []
    circle_like = 0
    for c in contours:
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        if area >= 25.0:
            valid_areas.append(area)
        if area >= 40.0 and perim > 1e-3:
            circ = float(np.clip(4.0 * math.pi * area / (perim * perim), 0.0, 1.5))
            circularities.append(circ)
            if circ >= 0.68:
                circle_like += 1

    contour_count_norm = min(len(contours) / 25.0, 2.0)
    large_count_norm = min(len(valid_areas) / 10.0, 2.0)
    mean_circ = float(np.mean(circularities)) if circularities else 0.0
    max_circ = float(np.max(circularities)) if circularities else 0.0
    circle_like_norm = min(circle_like / 5.0, 2.0)
    return np.array(
        [contour_count_norm, large_count_norm, mean_circ, max_circ, circle_like_norm],
        dtype=np.float32,
    )


def _global_and_bbox_features(ink: np.ndarray, binary: np.ndarray) -> np.ndarray:
    ink_u8 = (ink * 255.0).astype(np.uint8)
    ink_density = float(ink.mean())
    bin_density = float((binary > 0).mean())
    edges = cv2.Canny(ink_u8, 60, 150)
    edge_density = float((edges > 0).mean())

    ys, xs = np.nonzero(binary > 0)
    h, w = binary.shape
    if len(xs) < 5:
        return np.array([ink_density, bin_density, edge_density, 0, 0, 0, 0, 0.5, 0.5, 0, 0], dtype=np.float32)

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    bw = max(1, x_max - x_min + 1)
    bh = max(1, y_max - y_min + 1)
    bbox_w = bw / float(w)
    bbox_h = bh / float(h)
    aspect = float(np.clip(bw / float(bh), 0.1, 5.0))
    extent = float(len(xs)) / float(bw * bh)
    cx = float(xs.mean()) / float(w)
    cy = float(ys.mean()) / float(h)
    sx = float(xs.std()) / float(w)
    sy = float(ys.std()) / float(h)
    return np.array(
        [ink_density, bin_density, edge_density, bbox_w, bbox_h, aspect, extent, cx, cy, sx, sy],
        dtype=np.float32,
    )


def extract_features(image: np.ndarray) -> np.ndarray:
    """Extract a fixed-length ``float32`` feature vector from a diagram image."""
    ink, binary = preprocess_diagram(image)
    ink_u8 = (ink * 255.0).astype(np.uint8)

    # 1. Downsampled ink map (256)
    downsampled = cv2.resize(ink, (DOWNSAMPLE_SIZE, DOWNSAMPLE_SIZE), interpolation=cv2.INTER_AREA).flatten()

    # 2. HOG descriptor on 64x64 ink map (576)
    hog_input = cv2.resize(ink_u8, (HOG_IMAGE_SIZE, HOG_IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    hog_vec = _HOG_DESCRIPTOR.compute(hog_input)
    if hog_vec is None:
        hog_vec = np.zeros(576, dtype=np.float32)
    else:
        hog_vec = hog_vec.flatten().astype(np.float32)

    # 3-8. Compact geometric & edge descriptors
    hu = _signed_log_hu_moments(binary)
    glob = _global_and_bbox_features(ink, binary)
    grid = _spatial_grid(ink, grid=4)
    orient = _orientation_histogram(ink_u8, bins=8)
    proj = _projection_summaries(ink)
    geom = _contour_geometry(binary)

    vec = np.concatenate([downsampled, hog_vec, hu, glob, grid, orient, proj, geom]).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features_from_path(path: str) -> np.ndarray:
    """Load an image from disk and extract its feature vector."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return extract_features(img)
