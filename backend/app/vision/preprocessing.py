from __future__ import annotations

import base64
import io
import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


MAX_IMAGE_SIDE = 1600
SUPPORTED_FORMATS = {"PNG", "JPEG", "JPG", "WEBP", "BMP", "TIFF", "GIF"}


def decode_image(image_bytes: bytes, max_side: int = MAX_IMAGE_SIDE) -> tuple[np.ndarray, list[int]]:
    """Safely decode raw image bytes into a BGR uint8 OpenCV image.

    Handles EXIF orientation, grayscale, palette, and RGBA/LA images (composited
    onto a white background). Resizes oversized images preserving aspect ratio.
    Returns ``(bgr_image, [orig_width, orig_height])``.
    """
    if not image_bytes or len(image_bytes) < 8:
        raise ValueError("Empty or invalid image payload.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt and fmt not in SUPPORTED_FORMATS:
                raise ValueError(f"Unsupported image format: {fmt}")
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA", "PA"):
                bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                rgba = img.convert("RGBA")
                bg.alpha_composite(rgba)
                rgb = bg.convert("RGB")
            elif img.mode != "RGB":
                rgb = img.convert("RGB")
            else:
                rgb = img
            arr = np.array(rgb, dtype=np.uint8)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to decode image bytes: {exc}") from exc

    if arr.size == 0 or arr.ndim != 3:
        raise ValueError("Decoded image has invalid dimensions.")

    orig_h, orig_w = arr.shape[:2]
    if orig_w < 16 or orig_h < 16:
        raise ValueError(f"Image is too small ({orig_w}x{orig_h}). Minimum is 16x16.")

    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    max_dim = max(orig_w, orig_h)
    if max_dim > max_side:
        scale = max_side / float(max_dim)
        new_w = max(16, int(round(orig_w * scale)))
        new_h = max(16, int(round(orig_h * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return bgr, [int(orig_w), int(orig_h)]


def _estimate_noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer robust noise standard deviation estimate."""
    h, w = gray.shape[:2]
    if h < 10 or w < 10:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, kernel)
    inner = conv[2:-2, 2:-2]
    # Use median absolute deviation to stay robust against strong edges/ink strokes
    mad = float(np.median(np.abs(inner)))
    sigma = mad * 1.4826 / 6.0
    return float(sigma)


def _estimate_background(gray: np.ndarray) -> np.ndarray:
    """Estimate smooth illumination field resistant to thin dark ink & noise."""
    h, w = gray.shape[:2]
    # First gently smooth out pixel-level Gaussian noise
    denoised = cv2.medianBlur(gray, 5)
    # Downscale for speed and large receptive field
    scale = 0.25
    sw = max(16, int(w * scale))
    sh = max(16, int(h * scale))
    small = cv2.resize(denoised, (sw, sh), interpolation=cv2.INTER_AREA)

    k = max(9, (min(sw, sh) // 6) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # Close fills dark ink strokes with surrounding bright paper tone
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(closed, (k | 1, k | 1), 0)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_CUBIC)
    return bg


def remove_shadows(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize uneven lighting/shadows via smooth morphological background division.

    Returns ``(normalized_gray, background_field)``.
    """
    bg = _estimate_background(gray)
    # Avoid amplifying noise on nearly uniform dark/light canvases
    bg_safe = np.maximum(bg.astype(np.float32), 20.0)
    norm = (gray.astype(np.float32) / bg_safe) * 245.0
    norm = np.clip(norm, 0, 255).astype(np.uint8)
    return norm, bg


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _angle_between(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    v1 = p0 - p1
    v2 = p2 - p1
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


def detect_paper_quad(bgr: np.ndarray) -> list[list[float]] | None:
    """Detect the largest crisp 4-vertex paper sheet contour if clearly separated."""
    h, w = bgr.shape[:2]
    img_area = float(w * h)
    scale = min(1.0, 800.0 / float(max(w, h)))
    small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    sh, sw = small.shape[:2]
    s_area = float(sw * sh)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 145)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Paper should occupy a meaningful fraction of the frame but not just be the frame border
        if area < 0.25 * s_area or area > 0.96 * s_area:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri < 1e-6:
            continue
        approx = None
        for eps in (0.02, 0.03, 0.04, 0.05):
            cand = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(cand) == 4 and cv2.isContourConvex(cand):
                approx = cand
                break
        if approx is None:
            continue

        pts = approx.reshape(4, 2).astype(np.float32)
        ordered = _order_quad_points(pts)

        # Ensure interior angles are roughly quadrilateral (not a thin sliver or spike)
        angles = [
            _angle_between(ordered[(i - 1) % 4], ordered[i], ordered[(i + 1) % 4])
            for i in range(4)
        ]
        if any(a < 55.0 or a > 125.0 for a in angles):
            continue

        # Verify inside quad is meaningfully brighter than outside background
        mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.fillConvexPoly(mask, ordered.astype(np.int32), 255)
        inside_med = float(np.median(gray[mask == 255]))
        outside_vals = gray[mask == 0]
        if outside_vals.size < 100:
            continue
        outside_med = float(np.median(outside_vals))
        if inside_med - outside_med < 18.0:
            continue

        # Verify contour actually fills most of the image area well
        if (area / s_area) * (img_area / img_area) >= 0.25:
            full_pts = (ordered / scale).tolist()
            return [[round(float(x), 2), round(float(y), 2)] for x, y in full_pts]

    return None


def perspective_warp(bgr: np.ndarray, quad: list[list[float]]) -> np.ndarray:
    """Apply perspective correction using 4 ordered corner points."""
    src = np.array(quad, dtype=np.float32)
    tl, tr, br, bl = src
    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_w = max(64, int(round(max(width_a, width_b))))

    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_h = max(64, int(round(max(height_a, height_b))))

    # Preserve reasonable upper bound
    if max(max_w, max_h) > MAX_IMAGE_SIDE:
        s = MAX_IMAGE_SIDE / float(max(max_w, max_h))
        max_w = int(round(max_w * s))
        max_h = int(round(max_h * s))

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        bgr,
        mat,
        (max_w, max_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return warped


def binarize_and_denoise(
    norm_gray: np.ndarray,
    orig_gray: np.ndarray | None = None,
    bg: np.ndarray | None = None,
    sigma_est: float | None = None,
    options: dict[str, Any] | None = None,
) -> np.ndarray:
    """Produce a clean binary foreground mask (255 = ink, 0 = background)."""
    opts = options or {}
    h, w = norm_gray.shape[:2]

    if sigma_est is None:
        sigma_est = _estimate_noise_sigma(orig_gray if orig_gray is not None else norm_gray)

    # Strong noise reduction when Gaussian noise is present
    if sigma_est > 3.2:
        h_param = min(22.0, max(8.0, sigma_est * 1.15))
        denoised = cv2.fastNlMeansDenoising(norm_gray, None, h=h_param, templateWindowSize=7, searchWindowSize=21)
    elif sigma_est > 1.8:
        denoised = cv2.bilateralFilter(norm_gray, 7, 35, 35)
    else:
        denoised = cv2.GaussianBlur(norm_gray, (3, 3), 0)

    # Adaptive block size scaled gently to image resolution
    block_size = int(opts.get("threshold_block_size") or max(21, min(51, (min(w, h) // 22) | 1)))
    if block_size % 2 == 0:
        block_size += 1
    c_val = float(opts.get("threshold_c") or (14.0 if sigma_est > 2.5 else 11.0))

    adaptive = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        c_val,
    )

    # Combine with illumination-relative contrast mask to avoid specks on blank paper
    if bg is not None:
        if sigma_est > 3.2:
            raw_denoised = cv2.fastNlMeansDenoising(
                orig_gray if orig_gray is not None else norm_gray,
                None,
                h=min(22.0, max(8.0, sigma_est * 1.15)),
                templateWindowSize=7,
                searchWindowSize=21,
            )
        else:
            raw_denoised = cv2.GaussianBlur(orig_gray if orig_gray is not None else norm_gray, (3, 3), 0)
        delta_diff = bg.astype(np.float32) - raw_denoised.astype(np.float32)
        min_delta = float(opts.get("min_ink_contrast") or max(20.0, min(42.0, 2.5 * sigma_est + 16.0)))
        contrast_mask = (delta_diff > min_delta).astype(np.uint8) * 255
        # Keep pixels flagged by adaptive threshold OR strongly darker than background
        # (strong contrast captures thick filled bobs/blocks whose interiors adaptiveThreshold hollows out!)
        strong_fill = (delta_diff > max(48.0, min_delta * 1.65)).astype(np.uint8) * 255
        binary = cv2.bitwise_or(cv2.bitwise_and(adaptive, contrast_mask), strong_fill)
    else:
        # Fallback: simple contrast check against median
        med = float(np.median(denoised))
        contrast_mask = ((med - denoised.astype(np.float32)) > 20.0).astype(np.uint8) * 255
        binary = cv2.bitwise_and(adaptive, contrast_mask)

    # Remove tiny isolated salt/speckle noise via morphological opening / connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_comp_area = int(opts.get("min_component_area") or max(14, int(0.00003 * w * h)))
    cleaned = np.zeros_like(binary)
    for i in range(1, num_labels):
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_comp_area:
            cleaned[labels == i] = 255

    # Close tiny 1px pen gaps
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k, iterations=1)

    return cleaned


def estimate_skew_angle(binary: np.ndarray) -> float:
    """Estimate document skew angle in degrees from dominant long lines.

    Positive angle means lines are tilted clockwise (so rotate by -angle to level).
    Avoids falsely deskewing inclined-plane ramps when strong horizontal/vertical
    reference lines are already present near 0°/90°.
    """
    h, w = binary.shape[:2]
    min_len = max(45, int(0.14 * min(w, h)))
    lines = cv2.HoughLinesP(binary, 1, np.pi / 180.0, threshold=40, minLineLength=min_len, maxLineGap=16)
    if lines is None or len(lines) == 0:
        return 0.0

    # Collect (folded_angle_in_-45_to_45, length)
    entries: list[tuple[float, float]] = []
    for seg in lines[:, 0]:
        x1, y1, x2, y2 = [float(v) for v in seg]
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        # Fold to [-45, 45]
        while ang > 45.0:
            ang -= 90.0
        while ang <= -45.0:
            ang += 90.0
        entries.append((ang, length))

    if not entries:
        return 0.0

    # Check if strong level (0° or 90°) lines already exist — if so, do NOT deskew
    near_zero_weight = sum(L for a, L in entries if abs(a) <= 2.8)
    total_weight = sum(L for _, L in entries)
    if total_weight <= 1e-6:
        return 0.0
    if near_zero_weight / total_weight >= 0.30:
        return 0.0

    # Find dominant cluster using 1-degree bins smoothed by +/- 2 degrees
    hist = np.zeros(91, dtype=np.float64)
    for a, L in entries:
        idx = int(round(a + 45.0))
        idx = max(0, min(90, idx))
        hist[idx] += L

    kernel = np.array([0.5, 0.85, 1.0, 0.85, 0.5], dtype=np.float64)
    smoothed = np.convolve(hist, kernel, mode="same")
    peak_idx = int(np.argmax(smoothed))
    peak_angle = float(peak_idx - 45.0)

    # Require meaningful consensus and avoid rotating by > 35 deg on diagonal drawings
    cluster_weight = sum(L for a, L in entries if abs(a - peak_angle) <= 4.0)
    if abs(peak_angle) < 2.5 or abs(peak_angle) > 35.0:
        return 0.0
    if cluster_weight / total_weight < 0.35:
        return 0.0

    # Weighted refine
    w_sum = sum(L for a, L in entries if abs(a - peak_angle) <= 4.0)
    if w_sum > 0:
        refined = sum(a * L for a, L in entries if abs(a - peak_angle) <= 4.0) / w_sum
        return float(round(refined, 2))
    return float(round(peak_angle, 2))


def rotate_image(image: np.ndarray, angle_deg: float, border_value: int | tuple[int, int, int] = 255) -> np.ndarray:
    """Rotate image counter-clockwise by angle_deg, expanding canvas to avoid clipping."""
    if abs(angle_deg) < 0.25:
        return image
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    new_w = int(round(h * sin + w * cos))
    new_h = int(round(h * cos + w * sin))
    mat[0, 2] += (new_w / 2.0) - center[0]
    mat[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        image,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def compute_quality_metrics(
    orig_gray: np.ndarray,
    binary: np.ndarray,
    sigma_est: float | None = None,
) -> dict[str, float]:
    """Compute interpretable image quality metrics for guidance & rejection."""
    h, w = orig_gray.shape[:2]
    total_px = float(max(1, w * h))
    brightness = float(np.mean(orig_gray))
    contrast = float(np.std(orig_gray))
    lap = cv2.Laplacian(orig_gray, cv2.CV_64F)
    blur_score = float(lap.var())

    ink_px = float(np.count_nonzero(binary))
    ink_ratio = ink_px / total_px

    edges = cv2.Canny(orig_gray, 50, 150)
    edge_density = float(np.count_nonzero(edges)) / total_px

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comp_count = max(0, num_labels - 1)
    largest_area = float(np.max(stats[1:, cv2.CC_STAT_AREA])) if comp_count > 0 else 0.0
    largest_comp_ratio = largest_area / total_px

    if sigma_est is None:
        sigma_est = _estimate_noise_sigma(orig_gray)

    skew_angle = estimate_skew_angle(binary) if ink_ratio >= 0.002 else 0.0

    # Overall quality heuristic 0..1
    q = 1.0
    if brightness < 80:
        q -= 0.25
    elif brightness > 245:
        q -= 0.1
    if contrast < 12:
        q -= 0.35
    if blur_score < 40:
        q -= 0.25
    if sigma_est > 5.0:
        q -= 0.15
    q = max(0.0, min(1.0, q))

    return {
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "blur_score": round(blur_score, 2),
        "ink_ratio": round(ink_ratio, 5),
        "edge_density": round(edge_density, 5),
        "noise_estimate": round(float(sigma_est), 2),
        "skew_angle_deg": round(skew_angle, 2),
        "component_count": float(comp_count),
        "largest_component_area_ratio": round(largest_comp_ratio, 5),
        "overall_quality": round(q, 3),
    }


def detect_blank_page(metrics: dict[str, float]) -> bool:
    """Detect blank or near-empty paper pages reliably."""
    ink = metrics["ink_ratio"]
    largest = metrics["largest_component_area_ratio"]
    contrast = metrics["contrast"]
    comp_count = metrics["component_count"]

    if ink < 0.0018:
        return True
    if comp_count == 0:
        return True
    if ink < 0.0038 and largest < 0.0004:
        return True
    if contrast < 6.0 and ink < 0.005:
        return True
    return False


def generate_guidance(metrics: dict[str, float], is_blank: bool, paper_found: bool) -> list[str]:
    messages: list[str] = []
    if is_blank:
        messages.append("Blank page detected. Place a clear drawing in the frame and try again.")
        return messages

    if metrics["brightness"] < 85.0:
        messages.append("Improve lighting — the image appears too dark.")
    elif metrics["brightness"] > 248.0 and metrics["contrast"] < 20.0:
        messages.append("Reduce glare — the image appears overexposed.")

    if metrics["blur_score"] < 45.0:
        messages.append("Image appears blurry — hold steady.")

    if metrics["noise_estimate"] > 6.5:
        messages.append("High image noise detected — use brighter, even lighting.")

    if metrics["ink_ratio"] < 0.005:
        messages.append("Move the paper closer or draw with darker ink strokes.")
    elif metrics["ink_ratio"] > 0.25:
        messages.append("Very dense foreground detected — ensure background clutter is minimized.")

    if abs(metrics["skew_angle_deg"]) >= 6.0:
        messages.append(f"Diagram appears tilted (~{metrics['skew_angle_deg']:.1f}°) — auto-alignment applied.")

    if not paper_found and metrics["edge_density"] > 0.08:
        messages.append("Busy background detected — frame only the paper sheet if possible.")

    if not messages:
        messages.append("Drawing detected clearly.")
    return messages


def encode_png_base64(image: np.ndarray) -> str:
    """Encode an OpenCV grayscale or BGR uint8 image as a raw PNG base64 string."""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Failed to encode PNG image.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


_KIND_COLORS: dict[str, tuple[int, int, int]] = {
    "circle": (52, 168, 83),
    "wheel": (16, 163, 152),
    "rectangle": (219, 108, 42),
    "triangle": (0, 140, 255),
    "spring": (180, 70, 190),
    "string": (200, 140, 30),
    "line": (140, 130, 110),
    "ground": (60, 140, 190),
    "inclined_surface": (45, 55, 220),
    "arrow": (190, 40, 210),
    "pivot": (80, 40, 220),
    "support": (100, 110, 180),
    "curved_line": (220, 160, 40),
    "mass": (200, 90, 30),
}


def draw_annotations(
    bgr: np.ndarray,
    primitives: list[dict[str, Any]],
    paper_quad: list[list[float]] | None = None,
) -> np.ndarray:
    """Overlay detected primitives and labels on top of the processed BGR image."""
    canvas = bgr.copy()
    if paper_quad and len(paper_quad) == 4:
        pts = np.array(paper_quad, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], True, (220, 180, 0), 2, cv2.LINE_AA)

    for prim in primitives:
        kind = str(prim.get("kind", "line"))
        color = _KIND_COLORS.get(kind, (120, 120, 120))
        pts = prim.get("points") or []
        center = prim.get("center") or []
        bbox = prim.get("bbox") or []
        radius = prim.get("radius")

        if kind in ("circle", "wheel") and len(center) == 2 and radius:
            cx, cy = int(round(center[0])), int(round(center[1]))
            r = int(round(radius))
            cv2.circle(canvas, (cx, cy), r, color, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 3, color, -1)
            label_pt = (cx - r, max(16, cy - r - 6))
        elif kind == "pivot" and len(center) == 2:
            cx, cy = int(round(center[0])), int(round(center[1]))
            cv2.circle(canvas, (cx, cy), 7, color, 2, cv2.LINE_AA)
            label_pt = (cx + 9, max(16, cy - 6))
        elif kind == "arrow" and len(pts) >= 2:
            p1 = (int(round(pts[0][0])), int(round(pts[0][1])))
            p2 = (int(round(pts[-1][0])), int(round(pts[-1][1])))
            cv2.arrowedLine(canvas, p1, p2, color, 2, cv2.LINE_AA, tipLength=0.18)
            label_pt = ((p1[0] + p2[0]) // 2, max(16, (p1[1] + p2[1]) // 2 - 8))
        elif kind in ("line", "string", "ground", "inclined_surface", "spring") and len(pts) >= 2:
            poly = np.array([[int(round(p[0])), int(round(p[1]))] for p in pts], dtype=np.int32)
            cv2.polylines(canvas, [poly], False, color, 2, cv2.LINE_AA)
            if kind == "spring" and len(bbox) == 4:
                x, y, bw, bh = [int(round(v)) for v in bbox]
                cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, 1, cv2.LINE_AA)
            label_pt = (int(poly[0][0]), max(16, int(poly[0][1]) - 6))
        elif len(bbox) == 4:
            x, y, bw, bh = [int(round(v)) for v in bbox]
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, 2, cv2.LINE_AA)
            label_pt = (x, max(16, y - 6))
        else:
            continue

        conf = float(prim.get("confidence", 0.0))
        tag = f"{kind} ({conf:.2f})"
        cv2.putText(
            canvas,
            tag,
            label_pt,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            tag,
            label_pt,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            color,
            1,
            cv2.LINE_AA,
        )

    return canvas


def preprocess_image(
    image_bytes: bytes,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full preprocessing pipeline from raw image bytes to clean binary & metrics.

    Supported options:
    - ``crop``: ``[x, y, w, h]`` manual pixel crop
    - ``rotation_deg``: explicit rotation override (counter-clockwise degrees)
    - ``auto_perspective``: bool (default True)
    - ``auto_deskew``: bool (default True)
    - ``threshold_block_size``: int (odd)
    - ``threshold_c``: float
    - ``min_ink_contrast``: float
    """
    opts = options or {}
    bgr, orig_size = decode_image(image_bytes)

    # Optional manual crop
    crop = opts.get("crop")
    if crop and len(crop) == 4:
        ch, cw = bgr.shape[:2]
        cx = max(0, min(cw - 16, int(round(crop[0]))))
        cy = max(0, min(ch - 16, int(round(crop[1]))))
        c_w = max(16, min(cw - cx, int(round(crop[2]))))
        c_h = max(16, min(ch - cy, int(round(crop[3]))))
        bgr = bgr[cy : cy + c_h, cx : cx + c_w]

    # Automatic paper boundary detection & perspective warp
    paper_quad: list[list[float]] | None = None
    if opts.get("auto_perspective", True) and not crop:
        paper_quad = detect_paper_quad(bgr)
        if paper_quad is not None:
            bgr = perspective_warp(bgr, paper_quad)

    # Convert to grayscale; invert if dark background (e.g., blackboard)
    orig_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(np.median(orig_gray)) < 85.0 and float(np.std(orig_gray)) > 15.0:
        orig_gray = 255 - orig_gray
        bgr = 255 - bgr

    sigma_est = _estimate_noise_sigma(orig_gray)
    norm_gray, bg = remove_shadows(orig_gray)
    binary = binarize_and_denoise(norm_gray, orig_gray=orig_gray, bg=bg, sigma_est=sigma_est, options=opts)

    # Compute initial quality metrics
    metrics = compute_quality_metrics(orig_gray, binary, sigma_est=sigma_est)
    is_blank = detect_blank_page(metrics)

    # Optional explicit rotation or automatic deskew
    rotation_applied = 0.0
    if opts.get("rotation_deg") is not None:
        rotation_applied = float(opts["rotation_deg"])
    elif opts.get("auto_deskew", True) and not is_blank:
        skew = metrics["skew_angle_deg"]
        if abs(skew) >= 2.5:
            rotation_applied = skew

    if abs(rotation_applied) >= 0.25:
        bgr = rotate_image(bgr, rotation_applied, border_value=(255, 255, 255))
        orig_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        norm_gray, bg = remove_shadows(orig_gray)
        binary = binarize_and_denoise(norm_gray, orig_gray=orig_gray, bg=bg, sigma_est=sigma_est, options=opts)
        metrics["deskew_applied_deg"] = round(rotation_applied, 2)
        metrics["ink_ratio"] = round(float(np.count_nonzero(binary)) / float(max(1, binary.size)), 5)
    else:
        metrics["deskew_applied_deg"] = 0.0

    # Prepare visual processed preview (clean black ink on crisp white background)
    processed_preview = 255 - binary
    corrected_h, corrected_w = binary.shape[:2]
    guidance = generate_guidance(metrics, is_blank=is_blank, paper_found=paper_quad is not None)

    return {
        "bgr": bgr,
        "gray": orig_gray,
        "norm_gray": norm_gray,
        "binary": binary,
        "processed_preview": processed_preview,
        "original_size": orig_size,
        "corrected_size": [int(corrected_w), int(corrected_h)],
        "paper_quad": paper_quad,
        "quality_metrics": metrics,
        "guidance_messages": guidance,
        "is_blank": is_blank,
        "sigma_est": sigma_est,
    }
