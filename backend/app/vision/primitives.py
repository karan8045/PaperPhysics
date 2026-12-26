from __future__ import annotations

import math
import time
import uuid
from collections import Counter
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

from app.schemas.models import DetectedPrimitive, ScanResponse
from app.vision.preprocessing import (
    draw_annotations,
    encode_png_base64,
    preprocess_image,
)


def _dist(p1: tuple[float, float] | list[float], p2: tuple[float, float] | list[float]) -> float:
    return math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1]))


def _point_to_segment_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx = x2 - x1
    dy = y2 - y1
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-8:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / len_sq))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def _bbox_iou(b1: list[float], b2: list[float]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1 = max(x1, x2)
    iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h1, y2 + h2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = w1 * h1 + w2 * h2 - inter
    return inter / max(union, 1e-6)


def _angle_deg_diff(a: float, b: float) -> float:
    """Unsigned angle difference in degrees between two undirected line orientations [0, 90]."""
    d = abs(a - b) % 180.0
    if d > 90.0:
        d = 180.0 - d
    return d


def _line_angle_deg(x1: float, y1: float, x2: float, y2: float) -> float:
    """Undirected orientation in [0, 180)."""
    ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
    return ang


def _contour_circularity(cnt: np.ndarray) -> float:
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    if peri < 1e-6 or area <= 0.0:
        return 0.0
    return float(min(1.0, (4.0 * math.pi * area) / (peri * peri)))


def _detect_closed_shapes(
    binary: np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray, list[np.ndarray]]:
    """Detect circles, wheels, pivots, rectangles, and triangles using RETR_TREE contours.

    Returns ``(shapes, claimed_shape_mask, ramp_masks)``.
    """
    h, w = binary.shape[:2]
    img_area = float(w * h)
    min_dim = float(min(w, h))

    # Slight close so nearly-closed hand-drawn shapes still form clean holes
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k, iterations=1)

    contours, hierarchy = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return [], np.zeros_like(binary), []

    hier = hierarchy[0]
    raw_circles: list[dict[str, Any]] = []
    raw_pivots: list[dict[str, Any]] = []
    raw_rects: list[dict[str, Any]] = []
    raw_tris: list[dict[str, Any]] = []
    raw_ramps: list[dict[str, Any]] = []

    def _has_inner_dot(parent_idx: int, cx: float, cy: float, r: float) -> bool:
        child = int(hier[parent_idx][2])
        while child != -1:
            cc = contours[child]
            ca = cv2.contourArea(cc)
            if 8.0 <= ca <= 0.25 * math.pi * r * r:
                (ccx, ccy), cr = cv2.minEnclosingCircle(cc)
                if math.hypot(ccx - cx, ccy - cy) <= 0.35 * r:
                    circ = _contour_circularity(cc)
                    if circ >= 0.45:
                        return True
            child = int(hier[child][0])
        return False

    def _large_hole_ratio(idx: int) -> float:
        parent_area = cv2.contourArea(contours[idx])
        if parent_area <= 1e-6:
            return 0.0
        child = int(hier[idx][2])
        hole_sum = 0.0
        while child != -1:
            hole_sum += cv2.contourArea(contours[child])
            child = int(hier[child][0])
        return hole_sum / parent_area

    # Limit contour count on extremely chaotic images to avoid wasting time
    n_contours = len(contours)
    order = sorted(range(n_contours), key=lambda i: cv2.contourArea(contours[i]), reverse=True)[:180]

    for idx in order:
        cnt = contours[idx]
        area = cv2.contourArea(cnt)
        if area < 20.0 or area > 0.40 * img_area:
            continue

        parent_idx = int(hier[idx][3])
        is_hole = parent_idx != -1

        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 5 or bh < 5:
            continue
        aspect = float(max(bw, bh)) / float(max(1, min(bw, bh)))
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / max(hull_area, 1e-6)
        circ = _contour_circularity(cnt)
        hull_circ = _contour_circularity(hull)
        peri = cv2.arcLength(cnt, True)

        # Skip giant frame-border holes
        if bw > 0.94 * w and bh > 0.94 * h:
            continue

        # 1. Small filled dot -> pivot
        if not is_hole and 22.0 <= area <= max(520.0, 0.0018 * img_area):
            if solidity >= 0.78 and circ >= 0.62 and aspect <= 1.65:
                (cx, cy), r = cv2.minEnclosingCircle(cnt)
                if r <= max(13.0, 0.022 * min_dim):
                    mask_tmp = np.zeros((bh, bw), dtype=np.uint8)
                    cv2.drawContours(mask_tmp, [cnt - [x, y]], -1, 255, -1)
                    ink_fill = float(np.count_nonzero(binary[y : y + bh, x : x + bw][mask_tmp == 255])) / max(1.0, float(np.count_nonzero(mask_tmp)))
                    if ink_fill >= 0.68:
                        raw_pivots.append({
                            "kind": "pivot",
                            "bbox": [float(x), float(y), float(bw), float(bh)],
                            "center": [float(cx), float(cy)],
                            "points": [[float(cx), float(cy)]],
                            "radius": float(r),
                            "confidence": round(min(0.95, 0.55 + 0.35 * circ), 3),
                            "metadata": {"shape": "dot", "filled": True},
                            "_contour": cnt,
                            "_area": area,
                        })
                        continue

        # Compute minAreaRect & polygon approximations
        rect = cv2.minAreaRect(cnt)
        (rcx, rcy), (rw, rh), r_ang = rect
        rect_area = max(rw * rh, 1e-6)
        rect_fill = area / rect_area
        hull_rect_fill = hull_area / rect_area

        # Triangle approximation test
        tri_area_val = 0.0
        tri_pts = None
        if solidity >= 0.78 and area >= max(90.0, 0.00018 * img_area):
            try:
                t_area, t_pts = cv2.minEnclosingTriangle(cnt)
                if t_area > 1e-6:
                    tri_area_val = area / float(t_area)
                    tri_pts = t_pts.reshape(3, 2)
            except cv2.error:
                pass

        approx_tri = None
        for eps in (0.04, 0.06, 0.08):
            ap = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
            if len(ap) == 3:
                approx_tri = ap.reshape(3, 2)
                break

        # 2. Triangle detection (check before rect/circle because right triangles have solidity~1)
        is_tri = (
            tri_area_val >= 0.72
            and hull_rect_fill < 0.72
            and (approx_tri is not None or tri_area_val >= 0.78)
            and aspect <= 4.5
        )
        if is_tri and (tri_pts is not None or approx_tri is not None):
            verts = (approx_tri if approx_tri is not None else tri_pts).astype(np.float32)
            # Classify edges to detect inclined plane ramp vs small support triangle
            edges = []
            for i in range(3):
                p1 = verts[i]
                p2 = verts[(i + 1) % 3]
                dx = float(p2[0] - p1[0])
                dy = float(p2[1] - p1[1])
                elen = math.hypot(dx, dy)
                ang = _line_angle_deg(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]))
                slope = min(ang, 180.0 - ang)  # 0=horiz, 90=vert
                edges.append((elen, slope, p1, p2))

            max_side = max(e[0] for e in edges)
            sloped_edges = [e for e in edges if 10.0 <= e[1] <= 75.0 and e[0] >= 0.14 * min_dim]
            horiz_edges = [e for e in edges if e[1] <= 14.0]
            if max_side >= 0.16 * min_dim and sloped_edges and horiz_edges and area >= 0.008 * img_area:
                # Large right-triangle ramp -> inclined_surface!
                best_slope = max(sloped_edges, key=lambda e: e[0])
                _, slope_deg, sp1, sp2 = best_slope
                # Order from lower point (larger y) to upper point (smaller y)
                if sp1[1] < sp2[1]:
                    low_p, high_p = sp2, sp1
                else:
                    low_p, high_p = sp1, sp2
                raw_ramps.append({
                    "kind": "inclined_surface",
                    "bbox": [float(x), float(y), float(bw), float(bh)],
                    "center": [float((low_p[0] + high_p[0]) / 2.0), float((low_p[1] + high_p[1]) / 2.0)],
                    "points": [
                        [round(float(low_p[0]), 2), round(float(low_p[1]), 2)],
                        [round(float(high_p[0]), 2), round(float(high_p[1]), 2)],
                    ],
                    "length_px": round(float(best_slope[0]), 2),
                    "angle_rad": round(math.radians(slope_deg), 4),
                    "confidence": round(min(0.95, 0.65 + 0.25 * tri_area_val), 3),
                    "metadata": {
                        "is_ramp": True,
                        "source_shape": "triangle",
                        "slope_deg": round(slope_deg, 2),
                        "vertices": [[round(float(vx), 1), round(float(vy), 1)] for vx, vy in verts],
                    },
                    "_contour": cnt,
                    "_area": area,
                })
                continue
            elif max(bw, bh) <= 0.13 * min_dim:
                raw_pivots.append({
                    "kind": "pivot",
                    "bbox": [float(x), float(y), float(bw), float(bh)],
                    "center": [float(np.mean(verts[:, 0])), float(np.mean(verts[:, 1]))],
                    "points": [[round(float(vx), 1), round(float(vy), 1)] for vx, vy in verts],
                    "confidence": round(min(0.90, 0.55 + 0.30 * tri_area_val), 3),
                    "metadata": {"shape": "triangle", "filled": not is_hole},
                    "_contour": cnt,
                    "_area": area,
                })
                continue
            else:
                raw_tris.append({
                    "kind": "triangle",
                    "bbox": [float(x), float(y), float(bw), float(bh)],
                    "center": [float(np.mean(verts[:, 0])), float(np.mean(verts[:, 1]))],
                    "points": [[round(float(vx), 1), round(float(vy), 1)] for vx, vy in verts],
                    "confidence": round(min(0.90, 0.55 + 0.30 * tri_area_val), 3),
                    "metadata": {"filled": not is_hole},
                    "_contour": cnt,
                    "_area": area,
                })
                continue

        # 3. Rectangle / square detection (CHECK BEFORE circle because a square has circ≈0.785 and circle_fill≈0.64!)
        min_rect_side = max(14.0, 0.022 * min_dim)
        encl_cx_cy_r = cv2.minEnclosingCircle(cnt)
        (_ecx, _ecy), _er = encl_cx_cy_r
        _circle_fill_check = area / max(math.pi * _er * _er, 1e-6)
        if (
            min(rw, rh) >= min_rect_side
            and max(rw, rh) / max(min(rw, rh), 1e-6) <= 4.5
            and area >= max(240.0, 0.0005 * img_area)
            and rect_fill >= 0.80
            and solidity >= 0.84
            and (_circle_fill_check < 0.78 or hull_circ < 0.82 or rect_fill > _circle_fill_check + 0.12)
        ):
            hole_ratio = _large_hole_ratio(idx)
            is_valid_rect = False
            if is_hole:
                is_valid_rect = True
            elif hole_ratio < 0.25:
                mask_tmp = np.zeros((bh, bw), dtype=np.uint8)
                cv2.drawContours(mask_tmp, [cnt - [x, y]], -1, 255, -1)
                ink_fill = float(np.count_nonzero(binary[y : y + bh, x : x + bw][mask_tmp == 255])) / max(1.0, float(np.count_nonzero(mask_tmp)))
                is_valid_rect = ink_fill >= 0.65
            if is_valid_rect:
                box_pts = cv2.boxPoints(rect)
                e1 = box_pts[1] - box_pts[0]
                e2 = box_pts[2] - box_pts[1]
                long_e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
                rect_ang = math.atan2(float(long_e[1]), float(long_e[0]))
                conf = min(0.95, 0.50 + 0.40 * rect_fill)
                raw_rects.append({
                    "kind": "rectangle",
                    "bbox": [float(x), float(y), float(bw), float(bh)],
                    "center": [round(float(rcx), 2), round(float(rcy), 2)],
                    "points": [[round(float(px), 1), round(float(py), 1)] for px, py in box_pts],
                    "angle_rad": round(float(rect_ang), 4),
                    "confidence": round(conf, 3),
                    "metadata": {
                        "filled": not is_hole,
                        "width_px": round(float(max(rw, rh)), 1),
                        "height_px": round(float(min(rw, rh)), 1),
                        "rect_fill": round(float(rect_fill), 3),
                    },
                    "_contour": cnt,
                    "_area": area,
                })
                continue

        # 4. Circle detection (filled external OR clean hollow hole)
        min_circle_area = max(140.0, 0.00025 * img_area)
        if area >= min_circle_area and aspect <= 1.50 and solidity >= 0.82:
            (cx, cy), r = encl_cx_cy_r
            encl_area = math.pi * r * r
            circle_fill = area / max(encl_area, 1e-6)
            if is_hole and r >= max(9.0, 0.012 * min_dim) and circ >= 0.72 and circle_fill >= 0.72:
                has_dot = _has_inner_dot(idx, cx, cy, r)
                kind = "wheel" if has_dot else "circle"
                conf = min(0.97, 0.55 + 0.25 * circ + 0.20 * circle_fill)
                raw_circles.append({
                    "kind": kind,
                    "bbox": [float(x), float(y), float(bw), float(bh)],
                    "center": [round(float(cx), 2), round(float(cy), 2)],
                    "points": [],
                    "radius": round(float(r), 2),
                    "confidence": round(conf, 3),
                    "metadata": {"filled": False, "has_inner_dot": has_dot, "circularity": round(circ, 3)},
                    "_contour": cnt,
                    "_area": area,
                })
                continue
            elif not is_hole and _large_hole_ratio(idx) < 0.22 and r >= max(9.0, 0.012 * min_dim):
                if circ >= 0.72 and circle_fill >= 0.72:
                    mask_tmp = np.zeros((bh, bw), dtype=np.uint8)
                    cv2.drawContours(mask_tmp, [cnt - [x, y]], -1, 255, -1)
                    ink_fill = float(np.count_nonzero(binary[y : y + bh, x : x + bw][mask_tmp == 255])) / max(1.0, float(np.count_nonzero(mask_tmp)))
                    if ink_fill >= 0.65:
                        conf = min(0.96, 0.55 + 0.25 * circ + 0.20 * circle_fill)
                        raw_circles.append({
                            "kind": "circle",
                            "bbox": [float(x), float(y), float(bw), float(bh)],
                            "center": [round(float(cx), 2), round(float(cy), 2)],
                            "points": [],
                            "radius": round(float(r), 2),
                            "confidence": round(conf, 3),
                            "metadata": {"filled": True, "has_inner_dot": False, "circularity": round(circ, 3)},
                            "_contour": cnt,
                            "_area": area,
                        })
                        continue

    # Deduplicate overlapping circles (keep wheel or higher-conf/inner-cleanest)
    circles_kept: list[dict[str, Any]] = []
    raw_circles.sort(key=lambda d: (1 if d["kind"] == "wheel" else 0, d["confidence"], d["_area"]), reverse=True)
    for c in raw_circles:
        dup = False
        for k in circles_kept:
            d = _dist(c["center"], k["center"])
            if d < 0.65 * max(c["radius"], k["radius"]) or _bbox_iou(c["bbox"], k["bbox"]) > 0.45:
                dup = True
                break
        if not dup:
            circles_kept.append(c)

    # HoughCircles fallback for broken/slightly open hand-drawn circles
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ink_dilated = cv2.dilate(binary, dil_k, iterations=1)
    blur = cv2.GaussianBlur(binary, (9, 9), 2.0)
    min_r = max(12, int(0.018 * min_dim))
    max_r = max(min_r + 10, int(0.22 * min_dim))
    hc = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(30, int(0.06 * min_dim)),
        param1=90,
        param2=32,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if hc is not None:
        angles = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        for cx, cy, r in hc[0][:12]:
            cx_f, cy_f, r_f = float(cx), float(cy), float(r)
            if cx_f - r_f < -5 or cy_f - r_f < -5 or cx_f + r_f > w + 5 or cy_f + r_f > h + 5:
                continue
            # Check perimeter ink support strongly to avoid false Hough circles!
            xs = np.clip(np.round(cx_f + r_f * cos_a).astype(np.int32), 0, w - 1)
            ys = np.clip(np.round(cy_f + r_f * sin_a).astype(np.int32), 0, h - 1)
            coverage = float(np.mean(ink_dilated[ys, xs] > 0))
            if coverage < 0.72:
                continue
            # Avoid duplicates with existing circles
            if any(_dist([cx_f, cy_f], k["center"]) < 0.65 * max(r_f, k["radius"]) for k in circles_kept):
                continue
            # Also make sure it isn't actually a square/rectangle!
            skip_rect = False
            for rc in raw_rects:
                if _dist([cx_f, cy_f], rc["center"]) < 0.55 * max(rc["bbox"][2], rc["bbox"][3]):
                    skip_rect = True
                    break
            if skip_rect:
                continue
            circles_kept.append({
                "kind": "circle",
                "bbox": [round(cx_f - r_f, 1), round(cy_f - r_f, 1), round(2 * r_f, 1), round(2 * r_f, 1)],
                "center": [round(cx_f, 2), round(cy_f, 2)],
                "points": [],
                "radius": round(r_f, 2),
                "confidence": round(min(0.86, 0.45 + 0.40 * coverage), 3),
                "metadata": {"filled": False, "has_inner_dot": False, "source": "hough", "coverage": round(coverage, 3)},
                "_contour": None,
                "_area": math.pi * r_f * r_f,
            })

    # Deduplicate rectangles (avoid matching inside circles or ramps)
    rects_kept: list[dict[str, Any]] = []
    raw_rects.sort(key=lambda d: (d["confidence"], d["_area"]), reverse=True)
    for r in raw_rects:
        if any(_bbox_iou(r["bbox"], c["bbox"]) > 0.45 for c in circles_kept):
            continue
        if any(_bbox_iou(r["bbox"], rm["bbox"]) > 0.50 for rm in raw_ramps):
            continue
        if any(_bbox_iou(r["bbox"], k["bbox"]) > 0.40 for k in rects_kept):
            continue
        rects_kept.append(r)

    # Deduplicate ramps
    ramps_kept: list[dict[str, Any]] = []
    raw_ramps.sort(key=lambda d: d["_area"], reverse=True)
    for rm in raw_ramps:
        if any(_bbox_iou(rm["bbox"], k["bbox"]) > 0.45 for k in ramps_kept):
            continue
        ramps_kept.append(rm)

    # Deduplicate triangles (not overlapping ramps/rects/circles)
    tris_kept: list[dict[str, Any]] = []
    for t in raw_tris:
        if any(_bbox_iou(t["bbox"], k["bbox"]) > 0.40 for k in ramps_kept + rects_kept + circles_kept + tris_kept):
            continue
        tris_kept.append(t)

    # Deduplicate pivots (ignore small dots sitting inside a circle wheel center — wheel already captured it!)
    pivots_kept: list[dict[str, Any]] = []
    raw_pivots.sort(key=lambda d: d["confidence"], reverse=True)
    for p in raw_pivots:
        inside_circle = False
        for c in circles_kept:
            if _dist(p["center"], c["center"]) < 0.85 * c["radius"]:
                inside_circle = True
                if c["kind"] == "circle" and _dist(p["center"], c["center"]) < 0.45 * c["radius"]:
                    c["kind"] = "wheel"
                    c["metadata"]["has_inner_dot"] = True
                break
        if inside_circle:
            continue
        if any(_dist(p["center"], k["center"]) < 14.0 for k in pivots_kept):
            continue
        pivots_kept.append(p)

    # Build claimed mask covering detected shapes + thin dilated perimeter
    claimed = np.zeros_like(binary)
    ramp_masks: list[np.ndarray] = []

    for c in circles_kept:
        cx, cy = int(round(c["center"][0])), int(round(c["center"][1]))
        r = int(round(c["radius"]))
        # Mask out the circle ring + interior carefully (small padding for clean line extraction)
        cv2.circle(claimed, (cx, cy), r + 6, 255, -1)

    for rc in rects_kept:
        pts = np.array(rc["points"], dtype=np.int32)
        cv2.fillConvexPoly(claimed, pts, 255)
        cv2.polylines(claimed, [pts], True, 255, 21)

    for rm in ramps_kept:
        rm_mask = np.zeros_like(binary)
        pts = np.array(rm["metadata"]["vertices"], dtype=np.int32)
        cv2.fillConvexPoly(rm_mask, pts, 255)
        cv2.polylines(rm_mask, [pts], True, 255, 19)
        ramp_masks.append(rm_mask)
        claimed = cv2.bitwise_or(claimed, rm_mask)

    for t in tris_kept:
        pts = np.array(t["points"], dtype=np.int32)
        cv2.fillConvexPoly(claimed, pts, 255)
        cv2.polylines(claimed, [pts], True, 255, 9)

    for p in pivots_kept:
        cx, cy = int(round(p["center"][0])), int(round(p["center"][1]))
        if p["metadata"].get("shape") == "triangle":
            pts = np.array(p["points"], dtype=np.int32)
            cv2.fillConvexPoly(claimed, pts, 255)
            cv2.polylines(claimed, [pts], True, 255, 7)
        else:
            r = int(round(p.get("radius", 6.0)))
            cv2.circle(claimed, (cx, cy), r + 4, 255, -1)

    all_shapes = circles_kept + rects_kept + ramps_kept + tris_kept + pivots_kept
    return all_shapes, claimed, ramp_masks


def _analyze_zigzag_points(pts_xy: np.ndarray, min_dim: float) -> dict[str, Any] | None:
    """Analyze a set of 2D skeleton/ink points for a periodic zigzag spring pattern."""
    if len(pts_xy) < 40:
        return None

    pts = pts_xy.astype(np.float64)
    mean = pts.mean(axis=0)
    centered = pts - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis_u = vt[0]
    axis_v = vt[1]

    u = centered @ axis_u
    v = centered @ axis_v

    u_min, u_max = float(u.min()), float(u.max())
    length = u_max - u_min
    v_span = float(v.max() - v.min())
    if length < max(48.0, 0.075 * min_dim):
        return None
    aspect = v_span / max(length, 1e-6)
    if aspect < 0.07 or aspect > 0.75:
        return None

    # Bin along u into smooth 1D signal v(u) — handles thick lines & pen jitter
    n_bins = max(24, min(120, int(length / 3.0)))
    bin_edges = np.linspace(u_min, u_max, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    v_mean = np.full(n_bins, np.nan, dtype=np.float64)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (u >= bin_edges[i]) & (u <= bin_edges[i + 1])
        else:
            mask = (u >= bin_edges[i]) & (u < bin_edges[i + 1])
        if np.any(mask):
            v_mean[i] = float(np.median(v[mask]))

    valid = np.isfinite(v_mean)
    coverage = float(np.mean(valid))
    if coverage < 0.65:
        return None
    # Interpolate small missing bins
    v_interp = np.interp(bin_centers, bin_centers[valid], v_mean[valid])
    # Smooth lightly to suppress 1px jitter
    v_smooth = np.convolve(v_interp, np.array([0.2, 0.6, 0.2]), mode="same")
    # Center vertically
    v_centered = v_smooth - float(np.mean(v_smooth))

    # Measure arc-length vs straight chord ratio along sampled curve
    diffs_u = np.diff(bin_centers)
    diffs_v = np.diff(v_centered)
    arc_len = float(np.sum(np.hypot(diffs_u, diffs_v)))
    arc_ratio = arc_len / max(length, 1e-6)
    if arc_ratio < 1.28:
        return None

    # Find local extrema with minimum prominence
    amp_thresh = max(5.0, 0.055 * length, 0.28 * float(np.std(v_centered)))
    extrema: list[tuple[int, float, int]] = []  # (idx, value, sign)
    for i in range(1, len(v_centered) - 1):
        if v_centered[i] >= v_centered[i - 1] and v_centered[i] >= v_centered[i + 1] and v_centered[i] >= amp_thresh:
            if extrema and extrema[-1][2] == 1:
                if v_centered[i] > extrema[-1][1]:
                    extrema[-1] = (i, float(v_centered[i]), 1)
            else:
                extrema.append((i, float(v_centered[i]), 1))
        elif v_centered[i] <= v_centered[i - 1] and v_centered[i] <= v_centered[i + 1] and v_centered[i] <= -amp_thresh:
            if extrema and extrema[-1][2] == -1:
                if v_centered[i] < extrema[-1][1]:
                    extrema[-1] = (i, float(v_centered[i]), -1)
            else:
                extrema.append((i, float(v_centered[i]), -1))

    if len(extrema) < 5:
        return None

    amps = np.array([abs(e[1]) for e in extrema], dtype=np.float64)
    mean_amp = float(np.mean(amps))
    amp_cv = float(np.std(amps) / max(mean_amp, 1e-6))
    if amp_cv > 0.50:
        return None

    # Require balanced positive AND negative oscillations (rejects line+hatches or line+arrow!)
    pos_ext = [e for e in extrema if e[2] > 0]
    neg_ext = [e for e in extrema if e[2] < 0]
    if len(pos_ext) < 2 or len(neg_ext) < 2:
        return None
    if abs(len(pos_ext) - len(neg_ext)) > 2:
        return None

    # Reject components dominated by a single flat horizontal/vertical baseline (e.g., ground + hatches)
    v_hist, _ = np.histogram(v, bins=20)
    if float(np.max(v_hist)) / max(float(len(v)), 1.0) > 0.34:
        return None

    # Check regular spacing of extrema along u
    idxs = np.array([bin_centers[e[0]] for e in extrema], dtype=np.float64)
    gaps = np.diff(idxs)
    if len(gaps) < 4:
        return None
    gap_cv = float(np.std(gaps) / max(float(np.mean(gaps)), 1e-6))
    if gap_cv > 0.50:
        return None

    # Reject random scribbles: ensure mean residual from a piecewise zigzag isn't wild
    # Count sign changes in dv/du — should be close to len(extrema)
    # Build ordered endpoints in image coords
    p_start = mean + u_min * axis_u
    p_end = mean + u_max * axis_u
    ang = math.atan2(float(p_end[1] - p_start[1]), float(p_end[0] - p_start[0]))
    ang_deg = abs(math.degrees(ang)) % 180.0
    if ang_deg <= 20.0 or ang_deg >= 160.0:
        orientation = "horizontal"
    elif 70.0 <= ang_deg <= 110.0:
        orientation = "vertical"
    else:
        orientation = "tilted"

    conf = min(
        0.96,
        0.48
        + 0.18 * max(0.0, 1.0 - amp_cv)
        + 0.18 * max(0.0, 1.0 - gap_cv)
        + min(0.14, 0.025 * len(extrema)),
    )

    x_min_f, y_min_f = float(pts[:, 0].min()), float(pts[:, 1].min())
    x_max_f, y_max_f = float(pts[:, 0].max()), float(pts[:, 1].max())

    return {
        "kind": "spring",
        "bbox": [round(x_min_f, 1), round(y_min_f, 1), round(x_max_f - x_min_f, 1), round(y_max_f - y_min_f, 1)],
        "center": [round(float(mean[0]), 2), round(float(mean[1]), 2)],
        "points": [
            [round(float(p_start[0]), 2), round(float(p_start[1]), 2)],
            [round(float(p_end[0]), 2), round(float(p_end[1]), 2)],
        ],
        "angle_rad": round(float(ang), 4),
        "length_px": round(float(length), 2),
        "confidence": round(conf, 3),
        "metadata": {
            "peaks": len(extrema),
            "amplitude_px": round(mean_amp, 2),
            "arc_ratio": round(arc_ratio, 3),
            "amp_cv": round(amp_cv, 3),
            "gap_cv": round(gap_cv, 3),
            "orientation": orientation,
        },
    }


def _detect_springs(
    ink_no_shapes: np.ndarray,
    full_binary: np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Detect zigzag springs both from isolated components and alternating Hough segments."""
    h, w = ink_no_shapes.shape[:2]
    min_dim = float(min(w, h))
    springs: list[dict[str, Any]] = []
    spring_mask = np.zeros_like(ink_no_shapes)

    # First suppress very long straight horizontal/vertical ground/wall bars before spring CC analysis
    # so horizontal arrow shafts + hatched floors never fuse into a fake zigzag component.
    bar_mask = np.zeros_like(ink_no_shapes)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(45, int(0.08 * w)), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(45, int(0.08 * h))))
    h_bars = cv2.morphologyEx(ink_no_shapes, cv2.MORPH_OPEN, h_kernel)
    v_bars = cv2.morphologyEx(ink_no_shapes, cv2.MORPH_OPEN, v_kernel)
    bar_mask = cv2.dilate(cv2.bitwise_or(h_bars, v_bars), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    spring_src = cv2.bitwise_and(ink_no_shapes, cv2.bitwise_not(bar_mask))

    # Gently bridge 1-3px jitter breaks inside spring coils
    bridge_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    spring_cc_src = cv2.morphologyEx(spring_src, cv2.MORPH_CLOSE, bridge_k, iterations=1)

    # Pass A: Analyze connected components of spring_cc_src
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(spring_cc_src, connectivity=8)
    for i in range(1, num_labels):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if max(bw, bh) < max(48, int(0.075 * min_dim)):
            continue
        if area < 60:
            continue
        ys, xs = np.where((labels == i) & (spring_src > 0))
        if len(xs) < 45:
            continue
        pts_xy = np.column_stack((xs, ys))
        res = _analyze_zigzag_points(pts_xy, min_dim)
        if res is not None:
            springs.append(res)
            spring_mask[(labels == i) & (spring_src > 0)] = 255

    # Pass B: If a spring stayed attached to a straight wall/floor line, detect alternating short Hough segments
    rem = cv2.bitwise_and(spring_src, cv2.bitwise_not(spring_mask))
    segs = cv2.HoughLinesP(
        rem,
        1,
        np.pi / 180.0,
        threshold=14,
        minLineLength=max(10, int(0.015 * min_dim)),
        maxLineGap=6,
    )
    if segs is not None and len(segs) >= 5:
        short_segs: list[dict[str, Any]] = []
        for s in segs[:, 0]:
            x1, y1, x2, y2 = [float(v) for v in s]
            L = math.hypot(x2 - x1, y2 - y1)
            if max(10.0, 0.014 * min_dim) <= L <= 0.16 * min_dim:
                short_segs.append({
                    "p1": (x1, y1),
                    "p2": (x2, y2),
                    "mid": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    "len": L,
                    "ang": _line_angle_deg(x1, y1, x2, y2),
                })

        # Cluster nearby short segments whose midpoints lie along a horizontal or vertical band
        used = [False] * len(short_segs)
        for idx, seed in enumerate(short_segs):
            if used[idx]:
                continue
            # Check horizontal band (coils vertical/diagonal) and vertical band (coils horizontal/diagonal)
            for mode in ("h", "v"):
                band = max(24.0, 0.055 * min_dim)
                if mode == "h":
                    # Coils must be sloped (not flat horizontal ground segments)
                    if min(seed["ang"], 180.0 - seed["ang"]) < 20.0:
                        continue
                    cluster = [
                        (j, seg)
                        for j, seg in enumerate(short_segs)
                        if not used[j]
                        and min(seg["ang"], 180.0 - seg["ang"]) >= 20.0
                        and abs(seg["mid"][1] - seed["mid"][1]) <= band
                    ]
                    cluster.sort(key=lambda t: t[1]["mid"][0])
                else:
                    if abs(seed["ang"] - 90.0) < 20.0:
                        continue
                    cluster = [
                        (j, seg)
                        for j, seg in enumerate(short_segs)
                        if not used[j]
                        and abs(seg["ang"] - 90.0) >= 20.0
                        and abs(seg["mid"][0] - seed["mid"][0]) <= band
                    ]
                    cluster.sort(key=lambda t: t[1]["mid"][1])

                # Split cluster into spatially contiguous runs
                run: list[tuple[int, dict[str, Any]]] = []
                runs: list[list[tuple[int, dict[str, Any]]]] = []
                for item in cluster:
                    if not run:
                        run.append(item)
                    else:
                        prev_m = run[-1][1]["mid"]
                        cur_m = item[1]["mid"]
                        if _dist(prev_m, cur_m) <= max(46.0, 0.08 * min_dim):
                            run.append(item)
                        else:
                            if len(run) >= 5:
                                runs.append(run)
                            run = [item]
                if len(run) >= 5:
                    runs.append(run)

                for r_items in runs:
                    # Check alternating slope signs (positive vs negative tilt relative to band axis)
                    signed_angs = []
                    for _, seg in r_items:
                        dx = seg["p2"][0] - seg["p1"][0]
                        dy = seg["p2"][1] - seg["p1"][1]
                        if mode == "h":
                            if dx < 0:
                                dx, dy = -dx, -dy
                            signed_angs.append(math.degrees(math.atan2(dy, dx)))
                        else:
                            if dy < 0:
                                dx, dy = -dx, -dy
                            signed_angs.append(math.degrees(math.atan2(dx, dy)))
                    # Compress consecutive same-sign segments
                    compressed_signs: list[int] = []
                    for sa in signed_angs:
                        if abs(sa) < 12.0:
                            continue
                        sgn = 1 if sa > 0 else -1
                        if not compressed_signs or compressed_signs[-1] != sgn:
                            compressed_signs.append(sgn)
                    if len(compressed_signs) < 5:
                        continue

                    xs = [p[0] for _, seg in r_items for p in (seg["p1"], seg["p2"])]
                    ys = [p[1] for _, seg in r_items for p in (seg["p1"], seg["p2"])]
                    bx1, by1, bx2, by2 = min(xs), min(ys), max(xs), max(ys)
                    cand_bbox = [bx1, by1, bx2 - bx1, by2 - by1]
                    if any(_bbox_iou(cand_bbox, sp["bbox"]) > 0.25 for sp in springs):
                        continue

                    # Verify actual ink points in this box pass our zigzag check
                    crop = ink_no_shapes[max(0, int(by1) - 4) : min(h, int(by2) + 5), max(0, int(bx1) - 4) : min(w, int(bx2) + 5)]
                    cys, cxs = np.where(crop > 0)
                    if len(cxs) >= 40:
                        pts_xy = np.column_stack((cxs + max(0, int(bx1) - 4), cys + max(0, int(by1) - 4)))
                        res = _analyze_zigzag_points(pts_xy, min_dim)
                        if res is not None:
                            springs.append(res)
                            x0, y0, bw_s, bh_s = [int(round(v)) for v in res["bbox"]]
                            spring_mask[max(0, y0 - 4) : min(h, y0 + bh_s + 5), max(0, x0 - 4) : min(w, x0 + bw_s + 5)] = cv2.bitwise_or(
                                spring_mask[max(0, y0 - 4) : min(h, y0 + bh_s + 5), max(0, x0 - 4) : min(w, x0 + bw_s + 5)],
                                ink_no_shapes[max(0, y0 - 4) : min(h, y0 + bh_s + 5), max(0, x0 - 4) : min(w, x0 + bw_s + 5)],
                            )
                            for j, _ in r_items:
                                used[j] = True

    # Deduplicate overlapping springs and merge immediately adjacent collinear halves
    kept: list[dict[str, Any]] = []
    springs.sort(key=lambda s: (s["confidence"], s["length_px"]), reverse=True)
    for sp in springs:
        if any(_bbox_iou(sp["bbox"], k["bbox"]) > 0.35 for k in kept):
            continue
        merged_half = False
        for k in kept:
            if k["metadata"].get("orientation") != sp["metadata"].get("orientation"):
                continue
            d_centers = _dist(k["center"], sp["center"])
            # Check collinear alignment along same horizontal/vertical line
            if k["metadata"].get("orientation") == "horizontal":
                same_axis = abs(k["center"][1] - sp["center"][1]) <= 22.0
                gap = max(0.0, max(k["bbox"][0], sp["bbox"][0]) - min(k["bbox"][0] + k["bbox"][2], sp["bbox"][0] + sp["bbox"][2]))
            elif k["metadata"].get("orientation") == "vertical":
                same_axis = abs(k["center"][0] - sp["center"][0]) <= 22.0
                gap = max(0.0, max(k["bbox"][1], sp["bbox"][1]) - min(k["bbox"][1] + k["bbox"][3], sp["bbox"][1] + sp["bbox"][3]))
            else:
                same_axis = False
                gap = 999.0
            if same_axis and gap <= 32.0 and d_centers <= 0.65 * max(w, h):
                x0 = min(k["bbox"][0], sp["bbox"][0])
                y0 = min(k["bbox"][1], sp["bbox"][1])
                x1 = max(k["bbox"][0] + k["bbox"][2], sp["bbox"][0] + sp["bbox"][2])
                y1 = max(k["bbox"][1] + k["bbox"][3], sp["bbox"][1] + sp["bbox"][3])
                k["bbox"] = [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)]
                k["center"] = [round((x0 + x1) / 2.0, 2), round((y0 + y1) / 2.0, 2)]
                k["length_px"] = round(max(x1 - x0, y1 - y0), 2)
                k["metadata"]["peaks"] = int(k["metadata"].get("peaks", 0)) + int(sp["metadata"].get("peaks", 0))
                k["confidence"] = round(max(k["confidence"], sp["confidence"]), 3)
                merged_half = True
                break
        if not merged_half:
            kept.append(sp)

    # Dilate mask slightly to cover spring strokes cleanly
    if np.any(spring_mask):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        spring_mask = cv2.dilate(spring_mask, k, iterations=1)

    return kept, spring_mask


def _merge_collinear_segments(
    segments: list[tuple[float, float, float, float]],
    angle_tol_deg: float = 8.0,
    perp_tol_px: float = 10.0,
    gap_tol_px: float = 24.0,
) -> list[tuple[float, float, float, float]]:
    """Merge collinear overlapping or nearby line segments cleanly."""
    if not segments:
        return []

    # Sort longest first
    segs = sorted(
        segments,
        key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]),
        reverse=True,
    )
    merged: list[tuple[float, float, float, float]] = []

    for s in segs:
        x1, y1, x2, y2 = s
        ang = _line_angle_deg(x1, y1, x2, y2)
        did_merge = False
        for i, m in enumerate(merged):
            mx1, my1, mx2, my2 = m
            mang = _line_angle_deg(mx1, my1, mx2, my2)
            if _angle_deg_diff(ang, mang) > angle_tol_deg:
                continue
            # Distance of segment endpoints to infinite line of m
            mlen = math.hypot(mx2 - mx1, my2 - my1)
            if mlen < 1e-6:
                continue
            ux, uy = (mx2 - mx1) / mlen, (my2 - my1) / mlen
            d1 = abs(-(x1 - mx1) * uy + (y1 - my1) * ux)
            d2 = abs(-(x2 - mx1) * uy + (y2 - my1) * ux)
            if max(d1, d2) > perp_tol_px:
                continue
            # Project onto m's axis and check overlap / gap
            t1 = (x1 - mx1) * ux + (y1 - my1) * uy
            t2 = (x2 - mx1) * ux + (y2 - my1) * uy
            s_min, s_max = min(t1, t2), max(t1, t2)
            if s_max < -gap_tol_px or s_min > mlen + gap_tol_px:
                continue
            new_min = min(0.0, s_min)
            new_max = max(mlen, s_max)
            merged[i] = (
                mx1 + new_min * ux,
                my1 + new_min * uy,
                mx1 + new_max * ux,
                my1 + new_max * uy,
            )
            did_merge = True
            break
        if not did_merge:
            merged.append(s)

    return merged


def _segment_ink_coverage(x1: float, y1: float, x2: float, y2: float, binary: np.ndarray, tol_px: int = 2) -> float:
    """Measure fraction of sampled points along a straight segment that lie on ink."""
    h, w = binary.shape[:2]
    L = math.hypot(x2 - x1, y2 - y1)
    n = max(12, min(80, int(L / 4.0)))
    xs = np.linspace(x1, x2, n)
    ys = np.linspace(y1, y2, n)
    hits = 0
    for x, y in zip(xs, ys):
        ix, iy = int(round(x)), int(round(y))
        x0, x1w = max(0, ix - tol_px), min(w, ix + tol_px + 1)
        y0, y1w = max(0, iy - tol_px), min(h, iy + tol_px + 1)
        if x1w > x0 and y1w > y0 and np.any(binary[y0:y1w, x0:x1w] > 0):
            hits += 1
    return hits / float(n)


def _check_arrowhead_at_endpoint(
    tip: tuple[float, float],
    other: tuple[float, float],
    short_segments: list[tuple[float, float, float, float]],
    binary: np.ndarray,
    shapes: list[dict[str, Any]] | None = None,
    ground_lines: list[tuple[float, float, float, float]] | None = None,
) -> tuple[bool, float, list[int]]:
    """Check whether a line endpoint carries a V-shaped or triangular arrowhead.

    Explicitly rejects endpoints sitting directly on a circle rim, ceiling/ground line,
    or rectangle corner so pendulum strings and pulley ropes are never misclassified as arrows!
    """
    tx, ty = tip
    ox, oy = other
    dx = ox - tx  # Unit vector pointing BACKWARD along the shaft (from tip toward tail)
    dy = oy - ty
    slen = math.hypot(dx, dy)
    if slen < 18.0:
        return False, 0.0, []
    bx, by = dx / slen, dy / slen

    # Reject if tip sits inside or right on a known circle/wheel/rectangle/pivot/ground line
    for s in shapes or []:
        if s["kind"] in ("circle", "wheel") and s.get("radius"):
            if _dist([tx, ty], s["center"]) <= float(s["radius"]) + 14.0:
                return False, 0.0, []
        elif s["kind"] == "pivot":
            if _dist([tx, ty], s["center"]) <= 18.0:
                return False, 0.0, []
        elif s["kind"] == "rectangle" and len(s.get("bbox", [])) == 4:
            rx, ry, rw, rh = s["bbox"]
            if rx - 12.0 <= tx <= rx + rw + 12.0 and ry - 12.0 <= ty <= ry + rh + 12.0:
                return False, 0.0, []
    for gx1, gy1, gx2, gy2 in ground_lines or []:
        if _point_to_segment_dist(tx, ty, gx1, gy1, gx2, gy2) <= 14.0:
            return False, 0.0, []

    left_wings: list[tuple[int, float, float]] = []
    right_wings: list[tuple[int, float, float]] = []

    for idx, (x1, y1, x2, y2) in enumerate(short_segments):
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 8.0 or L > min(44.0, 0.48 * slen):
            continue
        d_start = math.hypot(x1 - tx, y1 - ty)
        d_end = math.hypot(x2 - tx, y2 - ty)
        if min(d_start, d_end) > 13.0:
            continue
        if d_start <= d_end:
            wx, wy = (x2 - x1) / L, (y2 - y1) / L
        else:
            wx, wy = (x1 - x2) / L, (y1 - y2) / L
        # Angle relative to backward shaft direction
        dot = max(-1.0, min(1.0, wx * bx + wy * by))
        ang_deg = math.degrees(math.acos(dot))
        if 15.0 <= ang_deg <= 60.0:
            cross = bx * wy - by * wx
            if cross >= 0:
                left_wings.append((idx, ang_deg, L))
            else:
                right_wings.append((idx, ang_deg, L))

    if left_wings and right_wings:
        best_l = max(left_wings, key=lambda t: t[2])
        best_r = max(right_wings, key=lambda t: t[2])
        ratio = min(best_l[2], best_r[2]) / max(best_l[2], best_r[2], 1e-6)
        sym_err = abs(best_l[1] - best_r[1])
        if ratio >= 0.48 and sym_err <= 28.0:
            conf = min(0.95, 0.68 + 0.14 * ratio + 0.13 * max(0.0, 1.0 - sym_err / 30.0))
            return True, conf, [best_l[0], best_r[0]]

    # Robust pixel-level bilateral V-wing probe (checks near the tip and slightly inward along shaft
    # in case a dashed arc extended past the apex or thick pen rounded the tip!)
    h, w = binary.shape[:2]
    px, py = -by, bx
    best_probe_hits = 0
    best_shift = 0.0

    # Check both exact tip and inward shifts up to 36px (only if shaft is long enough)
    max_shift = min(40.0, 0.30 * slen)
    shifts = [0.0, 3.0, 6.0]
    if max_shift >= 12.0:
        s_val = 12.0
        while s_val <= max_shift:
            shifts.append(s_val)
            s_val += 4.0

    for sh in shifts:
        ax = tx + sh * bx
        ay = ty + sh * by
        # For shift==0, ensure no continuous wall runs sideways through apex
        flank_l_x, flank_l_y = int(round(ax + 1.0 * bx + 20.0 * px)), int(round(ay + 1.0 * by + 20.0 * py))
        flank_r_x, flank_r_y = int(round(ax + 1.0 * bx - 20.0 * px)), int(round(ay + 1.0 * by - 20.0 * py))
        if (0 <= flank_l_x < w and 0 <= flank_l_y < h and binary[flank_l_y, flank_l_x] > 0) or (
            0 <= flank_r_x < w and 0 <= flank_r_y < h and binary[flank_r_y, flank_r_x] > 0
        ):
            continue
        # Ensure we didn't walk onto a known circle/ground/rect
        if sh > 0:
            near_shape = False
            for s in shapes or []:
                if s["kind"] in ("circle", "wheel") and s.get("radius") and _dist([ax, ay], s["center"]) <= float(s["radius"]) + 14.0:
                    near_shape = True
                    break
                if s["kind"] == "rectangle" and len(s.get("bbox", [])) == 4:
                    rx, ry, rw, rh = s["bbox"]
                    if rx - 10.0 <= ax <= rx + rw + 10.0 and ry - 10.0 <= ay <= ry + rh + 10.0:
                        near_shape = True
                        break
            if near_shape:
                continue

        # Also check that a genuine V-shape has EMPTY background BETWEEN the shaft and the wing
        # (prevents solid triangles/blobs/thick joints from firing!)
        left_hits = 0
        right_hits = 0
        for dist_back in (11.0, 15.0, 19.0, 23.0):
            l_hit = False
            r_hit = False
            for side_deg in (22.0, 28.0, 34.0, 40.0):
                rad = math.radians(side_deg)
                c, s = math.cos(rad), math.sin(rad)
                lx = int(round(ax + dist_back * (c * bx + s * px)))
                ly = int(round(ay + dist_back * (c * by + s * py)))
                rx = int(round(ax + dist_back * (c * bx - s * px)))
                ry = int(round(ay + dist_back * (c * by - s * py)))
                if 0 <= lx < w and 0 <= ly < h and binary[ly, lx] > 0:
                    l_hit = True
                if 0 <= rx < w and 0 <= ry < h and binary[ry, rx] > 0:
                    r_hit = True
            if l_hit:
                left_hits += 1
            if r_hit:
                right_hits += 1

        # Verify empty gap just off-axis (solid blobs fail this, thick jittered shafts pass!)
        gap_l_x, gap_l_y = int(round(ax + 21.0 * bx + 6.5 * px)), int(round(ay + 21.0 * by + 6.5 * py))
        gap_r_x, gap_r_y = int(round(ax + 21.0 * bx - 6.5 * px)), int(round(ay + 21.0 * by - 6.5 * py))
        cl_l = not (0 <= gap_l_x < w and 0 <= gap_l_y < h and binary[gap_l_y, gap_l_x] > 0)
        cl_r = not (0 <= gap_r_x < w and 0 <= gap_r_y < h and binary[gap_r_y, gap_r_x] > 0)

        # Also verify no T-junction: nothing continuing perpendicular far behind
        far_l_x, far_l_y = int(round(ax + 20.0 * bx + 28.0 * px)), int(round(ay + 20.0 * by + 28.0 * py))
        far_r_x, far_r_y = int(round(ax + 20.0 * bx - 28.0 * px)), int(round(ay + 20.0 * by - 28.0 * py))
        not_wide_wall = not (
            (0 <= far_l_x < w and 0 <= far_l_y < h and binary[far_l_y, far_l_x] > 0)
            and (0 <= far_r_x < w and 0 <= far_r_y < h and binary[far_r_y, far_r_x] > 0)
        )

        # For sh==0 allow forward-check skip only when hits are very strong (4/4 both sides!)
        total_hits = left_hits + right_hits
        if left_hits >= 3 and right_hits >= 3 and cl_l and cl_r and not_wide_wall:
            if total_hits > best_probe_hits:
                best_probe_hits = total_hits
                best_shift = sh

    if best_probe_hits >= 6:
        conf = min(0.90, 0.58 + 0.04 * best_probe_hits)
        return True, conf, []

    return False, 0.0, []


def _detect_lines_arrows_surfaces(
    ink_no_shapes: np.ndarray,
    full_binary: np.ndarray,
    shapes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Detect ground lines, vertical walls, inclined surfaces, arrows, strings, and lines."""
    h, w = ink_no_shapes.shape[:2]
    min_dim = float(min(w, h))

    # Detect short segments first for arrowhead wings and hatch marks
    raw_short = cv2.HoughLinesP(
        full_binary,
        1,
        np.pi / 180.0,
        threshold=10,
        minLineLength=7,
        maxLineGap=4,
    )
    short_segs: list[tuple[float, float, float, float]] = []
    if raw_short is not None:
        for s in raw_short[:, 0]:
            x1, y1, x2, y2 = [float(v) for v in s]
            L = math.hypot(x2 - x1, y2 - y1)
            if 7.0 <= L <= 52.0:
                short_segs.append((x1, y1, x2, y2))

    # Detect main straight lines on residual mask (shapes + springs already removed)
    # Keep maxLineGap tight (7px) so dashed trajectory curves stay intact for curved_line detection!
    raw_lines = cv2.HoughLinesP(
        ink_no_shapes,
        1,
        np.pi / 180.0,
        threshold=24,
        minLineLength=max(26, int(0.04 * min_dim)),
        maxLineGap=7,
    )
    candidates: list[tuple[float, float, float, float]] = []
    if raw_lines is not None:
        for s in raw_lines[:, 0]:
            x1, y1, x2, y2 = [float(v) for v in s]
            if math.hypot(x2 - x1, y2 - y1) >= max(26.0, 0.04 * min_dim):
                if _segment_ink_coverage(x1, y1, x2, y2, ink_no_shapes, tol_px=2) >= 0.72:
                    candidates.append((x1, y1, x2, y2))

    merged = _merge_collinear_segments(candidates, angle_tol_deg=7.0, perp_tol_px=9.0, gap_tol_px=11.0)
    # Filter merged segments for continuous ink support (rejects any accidentally bridged dashed curves)
    merged = [
        s for s in merged
        if _segment_ink_coverage(s[0], s[1], s[2], s[3], full_binary, tol_px=3) >= 0.74
    ]

    # Also keep track of existing circles/rectangles/pivots/ramps for role classification
    circles = [s for s in shapes if s["kind"] in ("circle", "wheel")]
    rects = [s for s in shapes if s["kind"] == "rectangle"]
    pivots = [s for s in shapes if s["kind"] == "pivot"]
    ramps = [s for s in shapes if s["kind"] == "inclined_surface"]

    def _near_shape(px: float, py: float, target_list: list[dict[str, Any]], tol: float = 28.0) -> bool:
        for s in target_list:
            if s["kind"] in ("circle", "wheel") and s.get("radius"):
                if abs(_dist([px, py], s["center"]) - s["radius"]) <= tol or _dist([px, py], s["center"]) <= s["radius"] + tol:
                    return True
            elif s["kind"] == "pivot":
                if _dist([px, py], s["center"]) <= max(tol, 24.0):
                    return True
            elif len(s.get("bbox", [])) == 4:
                bx, by, bw, bh = s["bbox"]
                if bx - tol <= px <= bx + bw + tol and by - tol <= py <= by + bh + tol:
                    return True
        return False

    def _count_hatch_ticks(x1: float, y1: float, x2: float, y2: float) -> int:
        ang = _line_angle_deg(x1, y1, x2, y2)
        slen = max(1.0, math.hypot(x2 - x1, y2 - y1))
        ux, uy = (x2 - x1) / slen, (y2 - y1) / slen
        count = 0
        for sx1, sy1, sx2, sy2 in short_segs:
            sL = math.hypot(sx2 - sx1, sy2 - sy1)
            if sL < 8.0 or sL > 40.0:
                continue
            sang = _line_angle_deg(sx1, sy1, sx2, sy2)
            diff = _angle_deg_diff(ang, sang)
            if 22.0 <= diff <= 76.0:
                d1 = _point_to_segment_dist(sx1, sy1, x1, y1, x2, y2)
                d2 = _point_to_segment_dist(sx2, sy2, x1, y1, x2, y2)
                if min(d1, d2) <= 9.0 and max(d1, d2) >= 7.0:
                    # Attachment point must lie strictly in interior [0.12, 0.88] (away from block/wheel ends!)
                    ax, ay = (sx1, sy1) if d1 <= d2 else (sx2, sy2)
                    t = ((ax - x1) * ux + (ay - y1) * uy) / slen
                    if 0.12 <= t <= 0.88:
                        count += 1
        return count

    # Pre-detect long horizontal/vertical ground lines so arrowhead check knows about them
    prelim_grounds: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in merged:
        L = math.hypot(x2 - x1, y2 - y1)
        ang = _line_angle_deg(x1, y1, x2, y2)
        slope_deg = min(ang, 180.0 - ang)
        if slope_deg <= 12.0 and L >= 0.18 * w:
            prelim_grounds.append((x1, y1, x2, y2))

    results: list[dict[str, Any]] = []
    consumed_short_indices: set[int] = set()
    line_mask = np.zeros_like(ink_no_shapes)
    ground_lines: list[tuple[float, float, float, float]] = list(prelim_grounds)

    # Sort longer lines first so grounds/walls/shafts claim pixels cleanly before tiny fragments
    merged_sorted = sorted(merged, key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]), reverse=True)

    for x1, y1, x2, y2 in merged_sorted:
        L = math.hypot(x2 - x1, y2 - y1)
        if L < max(26.0, 0.038 * min_dim):
            continue
        ang = _line_angle_deg(x1, y1, x2, y2)
        slope_deg = min(ang, 180.0 - ang)  # 0 = horiz, 90 = vert
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        # Skip short hatch ticks that touch an already-identified ground/wall line
        is_hatch = False
        if L <= 46.0:
            for gx1, gy1, gx2, gy2 in ground_lines:
                gang = _line_angle_deg(gx1, gy1, gx2, gy2)
                if 20.0 <= _angle_deg_diff(ang, gang) <= 78.0:
                    d1 = _point_to_segment_dist(x1, y1, gx1, gy1, gx2, gy2)
                    d2 = _point_to_segment_dist(x2, y2, gx1, gy1, gx2, gy2)
                    if min(d1, d2) <= 12.0:
                        is_hatch = True
                        break
        if is_hatch:
            continue

        # 1. Arrowhead check (strictly protects circle rims, ground lines, pivots, rects!)
        hatches = _count_hatch_ticks(x1, y1, x2, y2) if (slope_deg <= 12.0 or slope_deg >= 78.0) else 0
        if hatches < 2 and L >= max(30.0, 0.044 * min_dim) and L <= 0.48 * max(w, h):
            # Ignore long horizontal ground/ceiling lines
            is_long_ground = slope_deg <= 12.0 and L >= 0.22 * w
            if not is_long_ground:
                ok2, c2, idxs2 = _check_arrowhead_at_endpoint((x2, y2), (x1, y1), short_segs, full_binary, shapes=shapes, ground_lines=prelim_grounds)
                ok1, c1, idxs1 = _check_arrowhead_at_endpoint((x1, y1), (x2, y2), short_segs, full_binary, shapes=shapes, ground_lines=prelim_grounds)
                if ok2 and (not ok1 or c2 > c1 + 0.12):
                    tail, head = (x1, y1), (x2, y2)
                    dir_rad = math.atan2(head[1] - tail[1], head[0] - tail[0])
                    results.append({
                        "kind": "arrow",
                        "bbox": [round(min(x1, x2), 1), round(min(y1, y2), 1), round(abs(x2 - x1), 1), round(abs(y2 - y1), 1)],
                        "center": [round(mx, 2), round(my, 2)],
                        "points": [[round(tail[0], 2), round(tail[1], 2)], [round(head[0], 2), round(head[1], 2)]],
                        "angle_rad": round(dir_rad, 4),
                        "length_px": round(L, 2),
                        "confidence": round(c2, 3),
                        "metadata": {
                            "direction": [round(math.cos(dir_rad), 4), round(math.sin(dir_rad), 4)],
                            "launch_angle_deg": round(math.degrees(math.atan2(-(head[1] - tail[1]), head[0] - tail[0])), 2),
                        },
                    })
                    consumed_short_indices.update(idxs2)
                    cv2.line(line_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 7)
                    continue
                elif ok1 and (not ok2 or c1 > c2 + 0.12):
                    tail, head = (x2, y2), (x1, y1)
                    dir_rad = math.atan2(head[1] - tail[1], head[0] - tail[0])
                    results.append({
                        "kind": "arrow",
                        "bbox": [round(min(x1, x2), 1), round(min(y1, y2), 1), round(abs(x2 - x1), 1), round(abs(y2 - y1), 1)],
                        "center": [round(mx, 2), round(my, 2)],
                        "points": [[round(tail[0], 2), round(tail[1], 2)], [round(head[0], 2), round(head[1], 2)]],
                        "angle_rad": round(dir_rad, 4),
                        "length_px": round(L, 2),
                        "confidence": round(c1, 3),
                        "metadata": {
                            "direction": [round(math.cos(dir_rad), 4), round(math.sin(dir_rad), 4)],
                            "launch_angle_deg": round(math.degrees(math.atan2(-(head[1] - tail[1]), head[0] - tail[0])), 2),
                        },
                    })
                    consumed_short_indices.update(idxs1)
                    cv2.line(line_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 7)
                    continue

        # 2. Horizontal ground / ceiling line
        if slope_deg <= 12.0 and (L >= 0.18 * w or (L >= 0.12 * w and hatches >= 2)):
            role = "ceiling" if my < 0.35 * h else ("floor" if my > 0.55 * h else "horizontal_surface")
            conf = min(0.95, 0.65 + 0.06 * min(hatches, 4) + 0.10 * min(1.0, L / (0.4 * w)))
            results.append({
                "kind": "ground",
                "bbox": [round(min(x1, x2), 1), round(min(y1, y2), 1), round(abs(x2 - x1), 1), round(abs(y2 - y1) + 4, 1)],
                "center": [round(mx, 2), round(my, 2)],
                "points": [[round(min(x1, x2), 2), round(y1 if x1 <= x2 else y2, 2)], [round(max(x1, x2), 2), round(y2 if x1 <= x2 else y1, 2)]],
                "angle_rad": round(math.radians(slope_deg), 4),
                "length_px": round(L, 2),
                "confidence": round(conf, 3),
                "metadata": {"orientation": "horizontal", "role": role, "hatch_count": hatches},
            })
            ground_lines.append((x1, y1, x2, y2))
            cv2.line(line_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 9)
            continue

        # 3. Vertical support / wall line (never classify pulley ropes connecting wheel -> mass as walls!)
        p_top_v = (x1, y1) if y1 <= y2 else (x2, y2)
        p_bot_v = (x2, y2) if y1 <= y2 else (x1, y1)
        is_hanging_rope = (
            _near_shape(p_top_v[0], p_top_v[1], circles, tol=30.0)
            and _near_shape(p_bot_v[0], p_bot_v[1], rects + circles, tol=30.0)
        )
        if slope_deg >= 78.0 and not is_hanging_rope and (hatches >= 3 or (L >= 0.18 * h and (mx < 0.30 * w or mx > 0.70 * w))):
            conf = min(0.93, 0.62 + 0.06 * min(hatches, 4))
            results.append({
                "kind": "support",
                "bbox": [round(min(x1, x2), 1), round(min(y1, y2), 1), round(abs(x2 - x1) + 4, 1), round(abs(y2 - y1), 1)],
                "center": [round(mx, 2), round(my, 2)],
                "points": [[round(p_top_v[0], 2), round(p_top_v[1], 2)], [round(p_bot_v[0], 2), round(p_bot_v[1], 2)]],
                "angle_rad": round(math.radians(90.0), 4),
                "length_px": round(L, 2),
                "confidence": round(conf, 3),
                "metadata": {"orientation": "vertical_wall", "hatch_count": hatches},
            })
            ground_lines.append((x1, y1, x2, y2))
            cv2.line(line_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 9)
            continue

        # 4. Standalone inclined surface (long sloped line NOT ending inside a circle bob)
        if not ramps and 11.0 <= slope_deg <= 74.0 and L >= 0.24 * min_dim:
            p_low = (x1, y1) if y1 >= y2 else (x2, y2)
            p_high = (x2, y2) if y1 >= y2 else (x1, y1)
            ends_at_bob = _near_shape(p_low[0], p_low[1], circles, tol=30.0) and _near_shape(p_high[0], p_high[1], pivots, tol=32.0)
            if not ends_at_bob and any(
                _dist(p_low, [r["center"][0], r["center"][1]]) < 0.45 * w for r in rects
            ):
                # Likely a line-drawn inclined plane (with a block resting near it)
                results.append({
                    "kind": "inclined_surface",
                    "bbox": [round(min(x1, x2), 1), round(min(y1, y2), 1), round(abs(x2 - x1), 1), round(abs(y2 - y1), 1)],
                    "center": [round(mx, 2), round(my, 2)],
                    "points": [[round(p_low[0], 2), round(p_low[1], 2)], [round(p_high[0], 2), round(p_high[1], 2)]],
                    "angle_rad": round(math.radians(slope_deg), 4),
                    "length_px": round(L, 2),
                    "confidence": 0.72,
                    "metadata": {"is_ramp": True, "source_shape": "line", "slope_deg": round(slope_deg, 2)},
                })
                cv2.line(line_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 7)
                continue

        # 5. String / rod vs generic line
        touches_anchor_or_body = (
            _near_shape(x1, y1, circles + rects + pivots, tol=30.0)
            or _near_shape(x2, y2, circles + rects + pivots, tol=30.0)
        )
        kind = "string" if (touches_anchor_or_body and L >= 0.055 * min_dim) else "line"
        conf = 0.80 if kind == "string" else 0.58
        p_top = (x1, y1) if y1 <= y2 else (x2, y2)
        p_bot = (x2, y2) if y1 <= y2 else (x1, y1)
        vec_ang = math.atan2(p_bot[1] - p_top[1], p_bot[0] - p_top[0])
        results.append({
            "kind": kind,
            "bbox": [round(min(x1, x2), 1), round(min(y1, y2), 1), round(abs(x2 - x1), 1), round(abs(y2 - y1), 1)],
            "center": [round(mx, 2), round(my, 2)],
            "points": [[round(p_top[0], 2), round(p_top[1], 2)], [round(p_bot[0], 2), round(p_bot[1], 2)]],
            "angle_rad": round(float(vec_ang), 4),
            "length_px": round(L, 2),
            "confidence": conf,
            "metadata": {"slope_deg": round(slope_deg, 2)},
        })
        cv2.line(line_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 7)

    # Filter out spurious short "lines" that are actually arrowhead wings or hatch marks
    filtered: list[dict[str, Any]] = []
    for item in results:
        if item["kind"] == "line":
            L = item["length_px"]
            x1, y1 = item["points"][0]
            x2, y2 = item["points"][1]
            # Drop hatch ticks adjacent to grounds/supports
            if L <= 54.0 and any(
                min(
                    _point_to_segment_dist(x1, y1, gx1, gy1, gx2, gy2),
                    _point_to_segment_dist(x2, y2, gx1, gy1, gx2, gy2),
                ) <= 14.0
                for gx1, gy1, gx2, gy2 in ground_lines
            ):
                continue
            # Drop lines that duplicate an arrow shaft
            if any(
                a["kind"] == "arrow"
                and _dist(item["center"], a["center"]) <= 18.0
                and _angle_deg_diff(
                    _line_angle_deg(x1, y1, x2, y2),
                    _line_angle_deg(a["points"][0][0], a["points"][0][1], a["points"][1][0], a["points"][1][1]),
                ) <= 12.0
                for a in results
            ):
                continue
        filtered.append(item)

    return filtered, line_mask


def _detect_curved_arcs(
    residual_binary: np.ndarray,
) -> list[dict[str, Any]]:
    """Detect smooth curved trajectory arcs (solid or dashed parabolic/orbital paths)."""
    h, w = residual_binary.shape[:2]
    min_dim = float(min(w, h))

    # Connect nearby dashed segments gently so dashed projectile arcs merge into one curve
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    bridged = cv2.morphologyEx(residual_binary, cv2.MORPH_CLOSE, k, iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)

    curves: list[dict[str, Any]] = []
    for i in range(1, num_labels):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if max(bw, bh) < max(70, int(0.14 * min_dim)) or area < 90:
            continue
        ys, xs = np.where((labels == i) & (residual_binary > 0))
        if len(xs) < 40:
            continue
        pts = np.column_stack((xs, ys)).astype(np.float64)
        mean = pts.mean(axis=0)
        centered = pts - mean
        _, svals, vt = np.linalg.svd(centered, full_matrices=False)
        # Curvature check: a straight line has tiny svals[1]/svals[0]; a smooth arc has moderate ratio
        ratio = float(svals[1] / max(svals[0], 1e-6))
        if ratio < 0.09 or ratio > 0.85:
            continue
        # Test quadratic fit along major axis (parabola / arc fits cleanly with low residual!)
        u = centered @ vt[0]
        v = centered @ vt[1]
        if float(u.max() - u.min()) < 1e-3:
            continue
        coeffs = np.polyfit(u, v, 2)
        v_pred = np.polyval(coeffs, u)
        rmse = float(np.sqrt(np.mean((v - v_pred) ** 2)))
        norm_rmse = rmse / max(float(v.max() - v.min()), 1.0)
        if norm_rmse <= 0.24 and abs(coeffs[0]) > 1e-4:
            # Sample curve points for display
            us = np.linspace(float(u.min()), float(u.max()), 12)
            vs = np.polyval(coeffs, us)
            curve_pts = [
                [round(float(mean[0] + ui * vt[0][0] + vi * vt[1][0]), 1), round(float(mean[1] + ui * vt[0][1] + vi * vt[1][1]), 1)]
                for ui, vi in zip(us, vs)
            ]
            x0, y0 = float(xs.min()), float(ys.min())
            curves.append({
                "kind": "curved_line",
                "bbox": [round(x0, 1), round(y0, 1), round(float(xs.max() - x0), 1), round(float(ys.max() - y0), 1)],
                "center": [round(float(mean[0]), 2), round(float(mean[1]), 2)],
                "points": curve_pts,
                "length_px": round(float(np.sum(np.hypot(np.diff(us), np.diff(vs)))), 2),
                "confidence": round(min(0.90, 0.55 + 0.35 * (1.0 - norm_rmse)), 3),
                "metadata": {"curvature": round(float(coeffs[0]), 6), "fit_rmse_norm": round(norm_rmse, 3)},
            })
    return curves


def _promote_wheels(primitives: list[dict[str, Any]]) -> None:
    """Promote circles that have two roughly vertical hanging strings on opposite sides to wheel."""
    strings = [p for p in primitives if p["kind"] in ("string", "line")]
    for p in primitives:
        if p["kind"] != "circle" or not p.get("radius"):
            continue
        cx, cy = p["center"]
        r = float(p["radius"])
        has_left = False
        has_right = False
        for s in strings:
            pts = s.get("points") or []
            if len(pts) < 2:
                continue
            p_top = pts[0] if pts[0][1] <= pts[1][1] else pts[1]
            p_bot = pts[1] if pts[0][1] <= pts[1][1] else pts[0]
            # Must descend downward significantly
            if p_bot[1] - p_top[1] < 0.8 * r:
                continue
            dx_s = abs(p_bot[0] - p_top[0])
            dy_s = max(1.0, p_bot[1] - p_top[1])
            if dx_s / dy_s > 0.35:
                continue
            # Top endpoint near left or right rim of circle
            if abs(p_top[1] - cy) <= 1.15 * r:
                if abs(p_top[0] - (cx - r)) <= 0.55 * r:
                    has_left = True
                elif abs(p_top[0] - (cx + r)) <= 0.55 * r:
                    has_right = True
        if has_left and has_right:
            p["kind"] = "wheel"
            p["metadata"]["promoted_by_strings"] = True


def _strip_internal_keys(items: list[dict[str, Any]]) -> list[DetectedPrimitive]:
    primitives: list[DetectedPrimitive] = []
    for idx, item in enumerate(items):
        pid = f"{item['kind']}_{idx + 1}"
        primitives.append(
            DetectedPrimitive(
                id=pid,
                kind=item["kind"],
                bbox=[round(float(v), 2) for v in item.get("bbox", [])],
                center=[round(float(v), 2) for v in item.get("center", [])],
                points=[[round(float(px), 2), round(float(py), 2)] for px, py in item.get("points", [])],
                radius=round(float(item["radius"]), 2) if item.get("radius") is not None else None,
                angle_rad=round(float(item["angle_rad"]), 4) if item.get("angle_rad") is not None else None,
                length_px=round(float(item["length_px"]), 2) if item.get("length_px") is not None else None,
                confidence=round(float(max(0.0, min(1.0, item.get("confidence", 0.5)))), 3),
                metadata=dict(item.get("metadata", {})),
            )
        )
    return primitives


def extract_primitives(binary: np.ndarray, is_blank: bool = False) -> list[DetectedPrimitive]:
    """Run the full multi-stage geometric primitive detector on a clean binary mask."""
    if is_blank or binary.size == 0 or int(np.count_nonzero(binary)) == 0:
        return []

    # Optionally compute skeleton thickness metric for diagnostics (cheap on clean images)
    ink_ratio = float(np.count_nonzero(binary)) / float(binary.size)
    if ink_ratio > 0.45:
        # Extremely dense image/texture — avoid runaway detection
        return []

    # 1. Detect closed shapes: circles, wheels, pivots, rectangles, right-triangle ramps
    shapes, claimed_shapes, _ = _detect_closed_shapes(binary)

    # 2. Residual ink mask with shapes removed
    ink_no_shapes = cv2.bitwise_and(binary, cv2.bitwise_not(claimed_shapes))
    # Tiny speckle removal on residual mask
    n_lbl, lbls, st, _ = cv2.connectedComponentsWithStats(ink_no_shapes, connectivity=8)
    cleaned_rem = np.zeros_like(ink_no_shapes)
    for i in range(1, n_lbl):
        if int(st[i, cv2.CC_STAT_AREA]) >= 18:
            cleaned_rem[lbls == i] = 255
    ink_no_shapes = cleaned_rem

    # 3. Detect oscillating zigzag springs before Hough lines
    springs, spring_mask = _detect_springs(ink_no_shapes, binary)
    ink_after_springs = cv2.bitwise_and(ink_no_shapes, cv2.bitwise_not(spring_mask))

    # 4. Detect ground lines, walls, inclined surfaces, arrows, strings, and lines
    line_prims, line_mask = _detect_lines_arrows_surfaces(ink_after_springs, binary, shapes)

    # 5. Detect smooth curved trajectories / orbital arcs in remaining ink
    residual_for_curves = cv2.bitwise_and(ink_after_springs, cv2.bitwise_not(line_mask))
    curves = _detect_curved_arcs(residual_for_curves)

    # 6. Combine, promote wheels, and clean up
    all_raw = shapes + springs + line_prims + curves
    _promote_wheels(all_raw)

    # Remove tiny leftover line fragments inside or redundant to springs
    final_raw: list[dict[str, Any]] = []
    for item in all_raw:
        if item["kind"] in ("line", "string") and any(
            _bbox_iou(item["bbox"], sp["bbox"]) > 0.30 for sp in springs
        ):
            continue
        final_raw.append(item)

    # Attach optional skeleton density info on springs if useful (quick check, no crash)
    if springs:
        try:
            _ = skeletonize(spring_mask > 0)
        except Exception:
            pass

    return _strip_internal_keys(final_raw)


def scan_image(image_bytes: bytes, options: dict[str, Any] | None = None) -> dict[str, Any]:
    """End-to-end scan pipeline returning a dict matching ``ScanResponse``."""
    t0 = time.perf_counter()
    prep = preprocess_image(image_bytes, options=options)

    primitives = extract_primitives(prep["binary"], is_blank=prep["is_blank"])
    prim_dicts = [p.model_dump() for p in primitives]
    counts = dict(Counter(p.kind for p in primitives))

    # Add helpful guidance if primitives look empty or overly noisy
    guidance = list(prep["guidance_messages"])
    if not prep["is_blank"] and len(primitives) == 0:
        guidance.append("No clear geometric primitives detected. Try thicker, darker strokes.")
    elif len(primitives) > 35:
        guidance.append("Many unrelated fragments detected. Remove clutter or crop to one diagram.")

    processed_b64 = encode_png_base64(prep["processed_preview"])
    annotated_bgr = draw_annotations(prep["bgr"], prim_dicts, paper_quad=prep["paper_quad"])
    annotated_b64 = encode_png_base64(annotated_bgr)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    resp = ScanResponse(
        scan_id=str(uuid.uuid4()),
        quality_metrics=prep["quality_metrics"],
        guidance_messages=guidance,
        paper_quad=prep["paper_quad"],
        processed_image_b64=processed_b64,
        annotated_image_b64=annotated_b64,
        original_size=prep["original_size"],
        corrected_size=prep["corrected_size"],
        primitives=primitives,
        primitive_counts=counts,
        is_blank=bool(prep["is_blank"]),
        processing_time_ms=elapsed_ms,
    )
    return resp.model_dump()
