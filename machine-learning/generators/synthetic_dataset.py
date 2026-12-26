"""Synthetic hand-drawn physics diagram dataset generator for PaperPhysics.

Generates labelled 160x160 grayscale PNG images (and JSON/CSV manifests) for 8
classes:
    simple_pendulum, double_pendulum, spring_mass, inclined_plane,
    projectile, pulley, collision, negative

Each base drawing receives a unique ``group_id`` and produces 1 clean canonical
image (``is_augmented=False``) plus ``variants_per_base - 1`` realistically
augmented copies (``is_augmented=True``). Downstream train/val/test splitting
MUST group by ``group_id`` so augmented copies never leak across splits.

Disclaimer:
    Synthetic drawings are intended only for pipeline prototyping and sanity
    checks. They do not substitute for real hand-drawn paper benchmarks.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CLASSES: list[str] = [
    "simple_pendulum",
    "double_pendulum",
    "spring_mass",
    "inclined_plane",
    "projectile",
    "pulley",
    "collision",
    "negative",
]

IMAGE_SIZE: int = 160


# ---------------------------------------------------------------------------
# Hand-drawn primitive helpers (white background=255, dark ink=15..65)
# ---------------------------------------------------------------------------

def _new_canvas(rng: np.random.Generator, size: int = IMAGE_SIZE) -> tuple[np.ndarray, int]:
    """Create a light paper-toned grayscale canvas and choose an ink shade."""
    bg = int(rng.integers(236, 255))
    canvas = np.full((size, size), bg, dtype=np.uint8)
    ink = int(rng.integers(15, 60))
    return canvas, ink


def _jitter_polyline(
    pts: np.ndarray,
    rng: np.random.Generator,
    jitter: float = 0.85,
) -> np.ndarray:
    """Subdivide segments and apply slight perpendicular wobble like a pen."""
    out: list[list[float]] = []
    for i in range(len(pts) - 1):
        p0 = pts[i]
        p1 = pts[i + 1]
        dist = float(np.linalg.norm(p1 - p0))
        steps = max(2, int(dist / 7.0))
        for s in range(steps):
            t = s / steps
            p = (1.0 - t) * p0 + t * p1
            if 0 < s < steps:
                p = p + rng.normal(0.0, jitter, size=2)
            out.append([float(p[0]), float(p[1])])
    out.append([float(pts[-1, 0]), float(pts[-1, 1])])
    return np.round(np.array(out, dtype=np.float32)).astype(np.int32)


def _draw_line(
    canvas: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: int,
    thickness: int,
    rng: np.random.Generator,
    jitter: float = 0.75,
) -> None:
    pts = _jitter_polyline(np.array([p0, p1], dtype=np.float32), rng, jitter=jitter)
    cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def _draw_dashed_line(
    canvas: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: int,
    thickness: int,
    rng: np.random.Generator,
    dash: float = 6.0,
    gap: float = 5.0,
) -> None:
    v = np.array(p1, dtype=np.float32) - np.array(p0, dtype=np.float32)
    length = float(np.linalg.norm(v))
    if length < 1.0:
        return
    u = v / length
    pos = 0.0
    while pos < length:
        end = min(pos + dash, length)
        a = tuple((np.array(p0) + u * pos).tolist())
        b = tuple((np.array(p0) + u * end).tolist())
        _draw_line(canvas, a, b, color, thickness, rng, jitter=0.4)
        pos += dash + gap


def _draw_arrow(
    canvas: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: int,
    thickness: int,
    rng: np.random.Generator,
    head_len: float = 9.0,
) -> None:
    _draw_line(canvas, p0, p1, color, thickness, rng, jitter=0.5)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    angle = math.atan2(dy, dx)
    spread = math.radians(float(rng.uniform(22.0, 32.0)))
    for sign in (-1.0, 1.0):
        hx = p1[0] - head_len * math.cos(angle + sign * spread)
        hy = p1[1] - head_len * math.sin(angle + sign * spread)
        _draw_line(canvas, p1, (hx, hy), color, thickness, rng, jitter=0.35)


def _draw_circle(
    canvas: np.ndarray,
    center: tuple[float, float],
    radius: float,
    color: int,
    thickness: int,
    rng: np.random.Generator,
    filled: bool = False,
) -> None:
    cx, cy = center
    rx = radius * float(rng.uniform(0.93, 1.07))
    ry = radius * float(rng.uniform(0.93, 1.07))
    n = max(18, int(radius * 2.2))
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    pts = []
    for a in angles:
        j = float(rng.normal(0.0, max(0.3, radius * 0.045)))
        pts.append([cx + (rx + j) * math.cos(a), cy + (ry + j) * math.sin(a)])
    arr = np.round(np.array(pts, dtype=np.float32)).astype(np.int32)
    if filled:
        fill_shade = int(rng.integers(min(color + 10, 140), min(color + 95, 210))) if rng.random() < 0.6 else color
        cv2.fillPoly(canvas, [arr], color=fill_shade, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [arr], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def _draw_rect_rotated(
    canvas: np.ndarray,
    center: tuple[float, float],
    w: float,
    h: float,
    angle_rad: float,
    color: int,
    thickness: int,
    rng: np.random.Generator,
    filled: bool = False,
) -> None:
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    corners = []
    for sx, sy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        rx = center[0] + sx * ca - sy * sa
        ry = center[1] + sx * sa + sy * ca
        corners.append([rx + float(rng.normal(0, 0.6)), ry + float(rng.normal(0, 0.6))])
    arr = np.array(corners, dtype=np.float32)
    if filled:
        fill_shade = int(rng.integers(150, 225))
        cv2.fillPoly(canvas, [np.round(arr).astype(np.int32)], color=fill_shade, lineType=cv2.LINE_AA)
    for i in range(4):
        _draw_line(
            canvas,
            (float(arr[i, 0]), float(arr[i, 1])),
            (float(arr[(i + 1) % 4, 0]), float(arr[(i + 1) % 4, 1])),
            color,
            thickness,
            rng,
            jitter=0.5,
        )


def _draw_hatched_support(
    canvas: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    normal_sign: float,
    color: int,
    thickness: int,
    rng: np.random.Generator,
    hatch_len: float = 9.0,
    spacing: float = 10.0,
) -> None:
    _draw_line(canvas, p0, p1, color, thickness, rng, jitter=0.5)
    v = np.array(p1, dtype=np.float32) - np.array(p0, dtype=np.float32)
    length = float(np.linalg.norm(v))
    if length < 2.0:
        return
    u = v / length
    n = np.array([-u[1] * normal_sign, u[0] * normal_sign], dtype=np.float32)
    d = 4.0
    t_hatch = max(1, thickness - 1)
    while d < length - 2.0:
        base = np.array(p0, dtype=np.float32) + u * d
        tip = base + n * hatch_len + u * (hatch_len * 0.45)
        _draw_line(canvas, tuple(base.tolist()), tuple(tip.tolist()), min(200, color + 30), t_hatch, rng, jitter=0.35)
        d += spacing


def _draw_spring(
    canvas: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: int,
    thickness: int,
    rng: np.random.Generator,
    coils: int = 7,
    amplitude: float = 9.0,
) -> None:
    a = np.array(p0, dtype=np.float32)
    b = np.array(p1, dtype=np.float32)
    v = b - a
    length = float(np.linalg.norm(v))
    if length < 10.0:
        _draw_line(canvas, p0, p1, color, thickness, rng)
        return
    u = v / length
    n = np.array([-u[1], u[0]], dtype=np.float32)
    lead = min(14.0, length * 0.14)
    start = a + u * lead
    end = b - u * lead
    usable = float(np.linalg.norm(end - start))
    pts = [a, start]
    for i in range(coils):
        frac = (i + 0.5) / coils
        side = 1.0 if i % 2 == 0 else -1.0
        pt = start + u * (frac * usable) + n * (side * amplitude * float(rng.uniform(0.88, 1.12)))
        pts.append(pt)
    pts.extend([end, b])
    poly = _jitter_polyline(np.array(pts, dtype=np.float32), rng, jitter=0.45)
    cv2.polylines(canvas, [poly], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Class-specific canonical generators
# ---------------------------------------------------------------------------

def _gen_simple_pendulum(rng: np.random.Generator) -> np.ndarray:
    canvas, ink = _new_canvas(rng)
    t = int(rng.integers(2, 4))
    px = float(rng.uniform(62, 98))
    py = float(rng.uniform(22, 36))
    half_sup = float(rng.uniform(26, 44))
    _draw_hatched_support(canvas, (px - half_sup, py), (px + half_sup, py), normal_sign=-1.0, color=ink, thickness=t, rng=rng)
    _draw_circle(canvas, (px, py), 3.0, ink, 1, rng, filled=True)

    length = float(rng.uniform(66, 98))
    theta = math.radians(float(rng.uniform(14, 58)) * float(rng.choice([-1.0, 1.0])))
    bx = px + length * math.sin(theta)
    by = py + length * math.cos(theta)
    bx = float(np.clip(bx, 22, IMAGE_SIZE - 22))
    by = float(np.clip(by, 55, IMAGE_SIZE - 22))

    if rng.random() < 0.7:
        _draw_dashed_line(canvas, (px, py), (px, min(IMAGE_SIZE - 16, by + 6)), min(180, ink + 45), 1, rng)
        arc_r = float(rng.uniform(18, 28))
        deg = math.degrees(theta)
        start_a = 90.0 if deg >= 0 else 90.0 + deg
        end_a = 90.0 + deg if deg >= 0 else 90.0
        cv2.ellipse(canvas, (int(px), int(py)), (int(arc_r), int(arc_r)), 0, start_a, end_a, min(170, ink + 35), 1, cv2.LINE_AA)

    _draw_line(canvas, (px, py), (bx, by), ink, t, rng, jitter=0.55)
    bob_r = float(rng.uniform(10, 16))
    _draw_circle(canvas, (bx, by), bob_r, ink, t, rng, filled=bool(rng.random() < 0.55))
    return canvas


def _gen_double_pendulum(rng: np.random.Generator) -> np.ndarray:
    canvas, ink = _new_canvas(rng)
    t = int(rng.integers(2, 4))
    px = float(rng.uniform(66, 94))
    py = float(rng.uniform(18, 30))
    half_sup = float(rng.uniform(24, 40))
    _draw_hatched_support(canvas, (px - half_sup, py), (px + half_sup, py), normal_sign=-1.0, color=ink, thickness=t, rng=rng)
    _draw_circle(canvas, (px, py), 3.0, ink, 1, rng, filled=True)

    l1 = float(rng.uniform(42, 58))
    l2 = float(rng.uniform(38, 56))
    theta1 = math.radians(float(rng.uniform(15, 62)) * float(rng.choice([-1.0, 1.0])))
    delta = math.radians(float(rng.uniform(28, 88)) * float(rng.choice([-1.0, 1.0])))
    theta2 = theta1 + delta

    x1 = float(np.clip(px + l1 * math.sin(theta1), 24, IMAGE_SIZE - 24))
    y1 = float(np.clip(py + l1 * math.cos(theta1), 46, IMAGE_SIZE - 54))
    x2 = float(np.clip(x1 + l2 * math.sin(theta2), 20, IMAGE_SIZE - 20))
    y2 = float(np.clip(y1 + l2 * math.cos(theta2), 54, IMAGE_SIZE - 20))

    if rng.random() < 0.4:
        _draw_dashed_line(canvas, (px, py), (px, min(IMAGE_SIZE - 20, py + l1 * 0.9)), min(185, ink + 55), 1, rng)

    _draw_line(canvas, (px, py), (x1, y1), ink, t, rng, jitter=0.5)
    _draw_line(canvas, (x1, y1), (x2, y2), ink, t, rng, jitter=0.5)

    r1 = float(rng.uniform(8, 12))
    r2 = float(rng.uniform(8, 13))
    filled = bool(rng.random() < 0.55)
    _draw_circle(canvas, (x1, y1), r1, ink, t, rng, filled=filled)
    _draw_circle(canvas, (x2, y2), r2, ink, t, rng, filled=filled)
    return canvas


def _gen_spring_mass(rng: np.random.Generator) -> np.ndarray:
    canvas, ink = _new_canvas(rng)
    t = int(rng.integers(2, 4))
    orientation = str(rng.choice(["vertical", "horizontal", "vertical", "horizontal"]))
    coils = int(rng.integers(6, 10))
    amp = float(rng.uniform(8, 12))

    if orientation == "vertical":
        cx = float(rng.uniform(62, 98))
        top_y = float(rng.uniform(18, 30))
        _draw_hatched_support(canvas, (cx - 32, top_y), (cx + 32, top_y), normal_sign=-1.0, color=ink, thickness=t, rng=rng)
        end_y = float(rng.uniform(96, 118))
        _draw_spring(canvas, (cx, top_y), (cx, end_y), ink, t, rng, coils=coils, amplitude=amp)
        bw = float(rng.uniform(26, 38))
        bh = float(rng.uniform(20, 30))
        if rng.random() < 0.8:
            _draw_rect_rotated(canvas, (cx, end_y + bh / 2), bw, bh, 0.0, ink, t, rng, filled=bool(rng.random() < 0.45))
        else:
            _draw_circle(canvas, (cx, end_y + bh / 2), bh * 0.55, ink, t, rng, filled=bool(rng.random() < 0.45))
    else:
        wall_x = float(rng.uniform(18, 30))
        cy = float(rng.uniform(68, 102))
        floor_y = cy + float(rng.uniform(14, 18))
        _draw_hatched_support(canvas, (wall_x, cy - 34), (wall_x, floor_y), normal_sign=1.0, color=ink, thickness=t, rng=rng)
        if rng.random() < 0.85:
            _draw_hatched_support(canvas, (wall_x, floor_y), (float(rng.uniform(132, 148)), floor_y), normal_sign=1.0, color=ink, thickness=max(1, t - 1), rng=rng)
        end_x = float(rng.uniform(90, 114))
        _draw_spring(canvas, (wall_x, cy), (end_x, cy), ink, t, rng, coils=coils, amplitude=amp)
        bw = float(rng.uniform(26, 36))
        bh = float(rng.uniform(24, 34))
        _draw_rect_rotated(canvas, (end_x + bw / 2, floor_y - bh / 2), bw, bh, 0.0, ink, t, rng, filled=bool(rng.random() < 0.45))
        if rng.random() < 0.4:
            _draw_arrow(canvas, (end_x + bw + 3, cy), (min(150, end_x + bw + 20), cy), ink, max(1, t - 1), rng, head_len=7.0)
    return canvas


def _gen_inclined_plane(rng: np.random.Generator) -> np.ndarray:
    canvas, ink = _new_canvas(rng)
    t = int(rng.integers(2, 4))
    facing_right = bool(rng.random() < 0.5)
    base_y = float(rng.uniform(118, 134))
    left_x = float(rng.uniform(20, 34))
    right_x = float(rng.uniform(126, 142))
    angle_deg = float(rng.uniform(20, 44))
    angle_rad = math.radians(angle_deg)
    height = min(84.0, (right_x - left_x) * math.tan(angle_rad))

    if facing_right:
        p_low = (left_x, base_y)
        p_corner = (right_x, base_y)
        p_high = (right_x, base_y - height)
    else:
        p_low = (right_x, base_y)
        p_corner = (left_x, base_y)
        p_high = (left_x, base_y - height)

    # Triangle ramp
    _draw_line(canvas, p_low, p_corner, ink, t, rng)
    _draw_line(canvas, p_corner, p_high, ink, t, rng)
    _draw_line(canvas, p_low, p_high, ink, t, rng)

    if rng.random() < 0.6:
        _draw_hatched_support(canvas, (left_x - 8, base_y), (right_x + 8, base_y), normal_sign=1.0, color=min(180, ink + 30), thickness=max(1, t - 1), rng=rng, hatch_len=6.0, spacing=12.0)

    # Block resting on slope
    frac = float(rng.uniform(0.32, 0.65))
    bx_s = p_low[0] + frac * (p_high[0] - p_low[0])
    by_s = p_low[1] + frac * (p_high[1] - p_low[1])

    slope_vec = np.array([p_high[0] - p_low[0], p_high[1] - p_low[1]], dtype=np.float32)
    slope_len = float(np.linalg.norm(slope_vec))
    u = slope_vec / slope_len
    n_up = np.array([u[1], -u[0]], dtype=np.float32)
    if n_up[1] > 0:
        n_up = -n_up

    bw = float(rng.uniform(22, 32))
    bh = float(rng.uniform(16, 22))
    block_center = (float(bx_s + n_up[0] * (bh / 2.0 + 0.5)), float(by_s + n_up[1] * (bh / 2.0 + 0.5)))
    slope_angle = math.atan2(p_high[1] - p_low[1], p_high[0] - p_low[0])
    _draw_rect_rotated(canvas, block_center, bw, bh, slope_angle, ink, t, rng, filled=bool(rng.random() < 0.4))

    # Optional arrow down the slope
    if rng.random() < 0.55:
        start = (block_center[0] - u[0] * (bw * 0.55), block_center[1] - u[1] * (bw * 0.55))
        end = (start[0] - u[0] * 18.0, start[1] - u[1] * 18.0)
        _draw_arrow(canvas, start, end, ink, max(1, t - 1), rng, head_len=7.0)

    # Angle arc near p_low
    arc_r = int(rng.uniform(18, 25))
    if facing_right:
        cv2.ellipse(canvas, (int(p_low[0]), int(p_low[1])), (arc_r, arc_r), 0, -math.degrees(math.atan2(height, right_x - left_x)), 0, min(170, ink + 30), 1, cv2.LINE_AA)
    else:
        cv2.ellipse(canvas, (int(p_low[0]), int(p_low[1])), (arc_r, arc_r), 0, 180, 180 + math.degrees(math.atan2(height, right_x - left_x)), min(170, ink + 30), 1, cv2.LINE_AA)
    return canvas


def _gen_projectile(rng: np.random.Generator) -> np.ndarray:
    canvas, ink = _new_canvas(rng)
    t = int(rng.integers(2, 4))
    ltr = bool(rng.random() < 0.7)
    ground_y = float(rng.uniform(118, 134))
    x0 = float(rng.uniform(18, 34))
    x1 = float(rng.uniform(124, 144))
    y0 = ground_y - float(rng.uniform(0, 26))
    y1 = ground_y
    peak_y = float(rng.uniform(24, 54))

    if not ltr:
        x0, x1 = x1, x0

    # Axes / ground
    _draw_line(canvas, (14, ground_y), (146, ground_y), ink, t, rng, jitter=0.45)
    if rng.random() < 0.65:
        ax_x = min(x0, x1) - 4 if ltr else x0 + 4
        ax_x = float(np.clip(ax_x, 16, 144))
        _draw_line(canvas, (ax_x, ground_y), (ax_x, float(rng.uniform(18, 34))), min(170, ink + 30), max(1, t - 1), rng, jitter=0.4)

    # Parabolic curve
    n_pts = 40
    ts = np.linspace(0.0, 1.0, n_pts)
    xs = x0 + ts * (x1 - x0)
    # Quadratic Bezier with control point high enough to reach peak_y
    cy = 2.0 * peak_y - 0.5 * (y0 + y1)
    ys = (1 - ts) ** 2 * y0 + 2 * (1 - ts) * ts * cy + ts ** 2 * y1

    dashed = bool(rng.random() < 0.75)
    if dashed:
        for i in range(0, n_pts - 2, 3):
            _draw_line(canvas, (float(xs[i]), float(ys[i])), (float(xs[i + 2]), float(ys[i + 2])), ink, max(1, t - 1), rng, jitter=0.35)
    else:
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        poly = _jitter_polyline(pts, rng, jitter=0.45)
        cv2.polylines(canvas, [poly], isClosed=False, color=ink, thickness=t, lineType=cv2.LINE_AA)

    # Projectile marker(s)
    if rng.random() < 0.5:
        for idx in (0, 14, 26):
            _draw_circle(canvas, (float(xs[idx]), float(ys[idx])), float(rng.uniform(4.5, 6.5)), ink, max(1, t - 1), rng, filled=True)
    else:
        _draw_circle(canvas, (float(x0), float(y0)), float(rng.uniform(5.5, 8.0)), ink, t, rng, filled=True)

    # Initial launch velocity vector
    dx = float(xs[4] - xs[0])
    dy = float(ys[4] - ys[0])
    vlen = max(1e-3, math.hypot(dx, dy))
    arrow_len = float(rng.uniform(22, 32))
    _draw_arrow(canvas, (float(x0), float(y0)), (float(x0 + dx / vlen * arrow_len), float(y0 + dy / vlen * arrow_len)), ink, max(1, t - 1), rng, head_len=7.5)
    return canvas


def _gen_pulley(rng: np.random.Generator) -> np.ndarray:
    canvas, ink = _new_canvas(rng)
    t = int(rng.integers(2, 4))
    cx = float(rng.uniform(68, 92))
    ceil_y = float(rng.uniform(16, 26))
    _draw_hatched_support(canvas, (cx - 38, ceil_y), (cx + 38, ceil_y), normal_sign=-1.0, color=ink, thickness=t, rng=rng)

    r = float(rng.uniform(15, 21))
    wy = ceil_y + r + float(rng.uniform(12, 22))
    # Bracket / mount from ceiling to wheel axle
    _draw_line(canvas, (cx, ceil_y), (cx, wy), ink, t, rng, jitter=0.4)
    _draw_circle(canvas, (cx, wy), r, ink, t, rng, filled=False)
    _draw_circle(canvas, (cx, wy), 3.0, ink, 1, rng, filled=True)

    # Left & right ropes tangent to wheel
    left_y = float(rng.uniform(wy + r + 18, 122))
    right_y = float(rng.uniform(wy + r + 18, 122))
    if abs(left_y - right_y) < 10:
        right_y = float(np.clip(right_y + 18, wy + r + 20, 126))

    _draw_line(canvas, (cx - r, wy), (cx - r, left_y), ink, t, rng, jitter=0.45)
    _draw_line(canvas, (cx + r, wy), (cx + r, right_y), ink, t, rng, jitter=0.45)

    bw1 = float(rng.uniform(18, 26))
    bh1 = float(rng.uniform(18, 26))
    bw2 = float(rng.uniform(18, 28))
    bh2 = float(rng.uniform(18, 28))
    filled = bool(rng.random() < 0.45)
    _draw_rect_rotated(canvas, (cx - r, left_y + bh1 / 2), bw1, bh1, 0.0, ink, t, rng, filled=filled)
    _draw_rect_rotated(canvas, (cx + r, right_y + bh2 / 2), bw2, bh2, 0.0, ink, t, rng, filled=filled)
    return canvas


def _gen_collision(rng: np.random.Generator) -> np.ndarray:
    canvas, ink = _new_canvas(rng)
    t = int(rng.integers(2, 4))
    track_y = float(rng.uniform(86, 112))
    if rng.random() < 0.85:
        _draw_line(canvas, (14, track_y), (146, track_y), ink, max(1, t - 1), rng, jitter=0.45)

    use_boxes = bool(rng.random() < 0.4)
    c1x = float(rng.uniform(38, 60))
    c2x = float(rng.uniform(100, 124))
    if use_boxes:
        w1, h1 = float(rng.uniform(22, 30)), float(rng.uniform(20, 28))
        w2, h2 = float(rng.uniform(22, 30)), float(rng.uniform(20, 28))
        cy1, cy2 = track_y - h1 / 2, track_y - h2 / 2
        _draw_rect_rotated(canvas, (c1x, cy1), w1, h1, 0.0, ink, t, rng, filled=bool(rng.random() < 0.45))
        _draw_rect_rotated(canvas, (c2x, cy2), w2, h2, 0.0, ink, t, rng, filled=bool(rng.random() < 0.45))
        v1_start = (c1x + w1 / 2 + 2, cy1)
        v2_start = (c2x - w2 / 2 - 2, cy2)
    else:
        r1 = float(rng.uniform(11, 16))
        r2 = float(rng.uniform(11, 16))
        cy1, cy2 = track_y - r1, track_y - r2
        _draw_circle(canvas, (c1x, cy1), r1, ink, t, rng, filled=bool(rng.random() < 0.55))
        _draw_circle(canvas, (c2x, cy2), r2, ink, t, rng, filled=bool(rng.random() < 0.55))
        v1_start = (c1x + r1 + 2, cy1)
        v2_start = (c2x - r2 - 2, cy2)

    # Opposing or same-direction velocity arrows
    arrow_len = float(rng.uniform(15, 24))
    _draw_arrow(canvas, v1_start, (v1_start[0] + arrow_len, v1_start[1]), ink, max(1, t - 1), rng, head_len=6.5)
    if rng.random() < 0.75:
        _draw_arrow(canvas, v2_start, (v2_start[0] - arrow_len, v2_start[1]), ink, max(1, t - 1), rng, head_len=6.5)
    else:
        # Target moving same direction or stationary
        if rng.random() < 0.5:
            _draw_arrow(canvas, (c2x + 16, cy2), (min(150, c2x + 34), cy2), ink, max(1, t - 1), rng, head_len=6.5)

    # Optional impact indicator near midpoint
    if rng.random() < 0.35:
        mx = (c1x + c2x) / 2.0
        my = min(cy1, cy2) - 10.0
        for a in (-0.8, 0.0, 0.8):
            _draw_line(canvas, (mx, my), (mx + 8 * math.sin(a), my - 8 * math.cos(a)), min(170, ink + 30), 1, rng, jitter=0.2)
    return canvas


def _gen_negative(rng: np.random.Generator) -> np.ndarray:
    canvas, ink = _new_canvas(rng)
    kind = str(rng.choice(["blank", "scribble", "grid", "shapes", "text_lines", "random_strokes"]))
    t = int(rng.integers(1, 3))

    if kind == "blank":
        # Light paper smudges or tiny specks only
        for _ in range(int(rng.integers(0, 4))):
            cx = int(rng.integers(10, IMAGE_SIZE - 10))
            cy = int(rng.integers(10, IMAGE_SIZE - 10))
            rad = int(rng.integers(4, 18))
            cv2.circle(canvas, (cx, cy), rad, int(rng.integers(210, 238)), -1, cv2.LINE_AA)
        canvas = cv2.GaussianBlur(canvas, (9, 9), 2.5)
    elif kind == "scribble":
        n_strokes = int(rng.integers(2, 5))
        for _ in range(n_strokes):
            n_pts = int(rng.integers(10, 26))
            x, y = float(rng.uniform(25, 135)), float(rng.uniform(25, 135))
            pts = [[x, y]]
            for _ in range(n_pts):
                x = float(np.clip(x + rng.normal(0, 18), 10, IMAGE_SIZE - 10))
                y = float(np.clip(y + rng.normal(0, 18), 10, IMAGE_SIZE - 10))
                pts.append([x, y])
            arr = np.round(np.array(pts, dtype=np.float32)).astype(np.int32)
            cv2.polylines(canvas, [arr], isClosed=False, color=ink, thickness=t, lineType=cv2.LINE_AA)
    elif kind == "grid":
        step = int(rng.integers(14, 28))
        grid_shade = int(rng.integers(150, 210))
        for x in range(step // 2, IMAGE_SIZE, step):
            cv2.line(canvas, (x, 0), (x, IMAGE_SIZE), grid_shade, 1)
        if rng.random() < 0.75:
            for y in range(step // 2, IMAGE_SIZE, step):
                cv2.line(canvas, (0, y), (IMAGE_SIZE, y), grid_shade, 1)
    elif kind == "shapes":
        # Random unrelated polygons / stars / crosses
        for _ in range(int(rng.integers(2, 5))):
            cx = float(rng.uniform(30, 130))
            cy = float(rng.uniform(30, 130))
            sides = int(rng.integers(3, 7))
            rad = float(rng.uniform(12, 32))
            offset = float(rng.uniform(0, math.pi))
            pts = [
                [cx + rad * math.cos(offset + 2 * math.pi * k / sides), cy + rad * math.sin(offset + 2 * math.pi * k / sides)]
                for k in range(sides)
            ]
            arr = np.round(np.array(pts, dtype=np.float32)).astype(np.int32)
            cv2.polylines(canvas, [arr], isClosed=True, color=ink, thickness=t, lineType=cv2.LINE_AA)
    elif kind == "text_lines":
        n_rows = int(rng.integers(3, 7))
        for row in range(n_rows):
            y = 24 + row * int(rng.uniform(16, 22))
            if y > IMAGE_SIZE - 16:
                break
            x = float(rng.uniform(16, 36))
            max_x = float(rng.uniform(100, 146))
            while x < max_x:
                w = float(rng.uniform(8, 22))
                pts = []
                for k in range(5):
                    px = x + w * (k / 4.0)
                    py = y + float(rng.uniform(-4.5, 4.5))
                    pts.append([px, py])
                arr = np.round(np.array(pts, dtype=np.float32)).astype(np.int32)
                cv2.polylines(canvas, [arr], isClosed=False, color=ink, thickness=t, lineType=cv2.LINE_AA)
                x += w + float(rng.uniform(6, 14))
    else:
        for _ in range(int(rng.integers(4, 10))):
            p0 = (float(rng.uniform(10, 150)), float(rng.uniform(10, 150)))
            p1 = (float(rng.uniform(10, 150)), float(rng.uniform(10, 150)))
            _draw_line(canvas, p0, p1, ink, t, rng, jitter=1.1)
    return canvas


GENERATORS = {
    "simple_pendulum": _gen_simple_pendulum,
    "double_pendulum": _gen_double_pendulum,
    "spring_mass": _gen_spring_mass,
    "inclined_plane": _gen_inclined_plane,
    "projectile": _gen_projectile,
    "pulley": _gen_pulley,
    "collision": _gen_collision,
    "negative": _gen_negative,
}


# ---------------------------------------------------------------------------
# Realistic camera/paper augmentation pipeline
# ---------------------------------------------------------------------------

def augment_diagram(canonical: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic paper, pen, perspective, lighting, blur, and occlusion."""
    h, w = canonical.shape[:2]
    img = canonical.copy()
    paper_val = int(np.percentile(img, 90))

    # 1. Variable stroke thickness (dilate dark ink = erode image, or thin = dilate image)
    morph_choice = int(rng.integers(0, 3))
    if morph_choice == 1:
        k = np.ones((2, 2), np.uint8)
        img = cv2.erode(img, k, iterations=1)  # thicker strokes
    elif morph_choice == 2:
        k = np.ones((2, 2), np.uint8)
        img = cv2.dilate(img, k, iterations=1)  # thinner strokes

    # 2. Slight smooth hand-drawn wobble via elastic displacement field
    if rng.random() < 0.85:
        sigma = float(rng.uniform(0.6, 1.8))
        dx = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (15, 15), 5.0) * sigma * 6.0
        dy = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (15, 15), 5.0) * sigma * 6.0
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        img = cv2.remap(img, grid_x + dx, grid_y + dy, cv2.INTER_LINEAR, borderValue=paper_val)

    # 3. Rotation, slight scale, translation
    angle = float(rng.uniform(-14.0, 14.0))
    scale = float(rng.uniform(0.88, 1.07))
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += float(rng.uniform(-7.0, 7.0))
    mat[1, 2] += float(rng.uniform(-7.0, 7.0))
    img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=paper_val)

    # 4. Slight perspective transform
    if rng.random() < 0.75:
        max_j = float(rng.uniform(3.0, 9.0))
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = src + rng.uniform(-max_j, max_j, size=src.shape).astype(np.float32)
        h_mat = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, h_mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=paper_val)

    # 5. Subtle faint notebook grid / ruled paper
    if rng.random() < 0.3:
        grid_val = int(rng.integers(208, 232))
        step = int(rng.integers(14, 24))
        overlay = img.copy()
        for y in range(step, h, step):
            cv2.line(overlay, (0, y), (w, y), grid_val, 1)
        if rng.random() < 0.5:
            for x in range(step, w, step):
                cv2.line(overlay, (x, 0), (x, h), grid_val, 1)
        img = cv2.addWeighted(img, 0.72, overlay, 0.28, 0.0)

    # 6. Paper background tone shift & uneven lighting gradient
    out = img.astype(np.float32)
    tone_shift = float(rng.uniform(-24.0, 8.0))
    out += tone_shift
    if rng.random() < 0.85:
        gx = np.linspace(0.0, 1.0, w, dtype=np.float32)
        gy = np.linspace(0.0, 1.0, h, dtype=np.float32)
        mx, my = np.meshgrid(gx, gy)
        a = float(rng.uniform(-0.22, 0.22))
        b = float(rng.uniform(-0.22, 0.22))
        grad = 1.0 + a * (mx - 0.5) + b * (my - 0.5)
        out *= grad

    # 7. Partial occlusion (small paper smudge / shadow strip)
    if rng.random() < 0.35:
        ox = int(rng.integers(18, w - 18))
        oy = int(rng.integers(18, h - 18))
        rx = int(rng.integers(7, 16))
        ry = int(rng.integers(6, 14))
        occ_val = float(np.clip(paper_val + tone_shift, 175, 250))
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (ox, oy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (7, 7), 2.0)
        out = out * (1.0 - 0.8 * mask) + occ_val * (0.8 * mask)

    # 8. Slight blur
    if rng.random() < 0.55:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.35, 0.95)))

    # 9. Gaussian sensor noise
    noise_std = float(rng.uniform(2.0, 9.5))
    out += rng.normal(0.0, noise_std, size=(h, w)).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Dataset generation entrypoint
# ---------------------------------------------------------------------------

def generate_dataset(
    output_dir: str | Path,
    base_per_class: int = 25,
    variants_per_base: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate synthetic dataset PNGs plus manifest.json and manifest.csv.

    Parameters
    ----------
    output_dir:
        Root directory where ``images/``, ``manifest.json``, and ``manifest.csv``
        are written.
    base_per_class:
        Number of distinct canonical drawing seeds (``group_id``) per class.
    variants_per_base:
        Total images per ``group_id`` (1 canonical + ``variants_per_base - 1``
        augmented variants).
    seed:
        Global random seed for reproducibility.
    """
    if base_per_class < 1:
        raise ValueError("base_per_class must be >= 1")
    if variants_per_base < 1:
        raise ValueError("variants_per_base must be >= 1")

    root = Path(output_dir).resolve()
    images_root = root / "images"
    images_root.mkdir(parents=True, exist_ok=True)

    master_rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []

    for label in CLASSES:
        class_dir = images_root / label
        class_dir.mkdir(parents=True, exist_ok=True)
        gen_fn = GENERATORS[label]

        for group_idx in range(base_per_class):
            group_seed = int(master_rng.integers(0, 2**31 - 1))
            group_id = f"{label}_g{group_idx:04d}"
            base_rng = np.random.default_rng(group_seed)
            canonical = gen_fn(base_rng)

            for variant_idx in range(variants_per_base):
                is_augmented = variant_idx > 0
                if not is_augmented:
                    img = canonical
                else:
                    aug_rng = np.random.default_rng(int(base_rng.integers(0, 2**31 - 1)))
                    img = augment_diagram(canonical, aug_rng)

                rel_path = Path("images") / label / f"{group_id}_v{variant_idx:02d}.png"
                abs_path = root / rel_path
                cv2.imwrite(str(abs_path), img)

                records.append(
                    {
                        "file_path": rel_path.as_posix(),
                        "label": label,
                        "group_id": group_id,
                        "is_augmented": is_augmented,
                        "variant_index": variant_idx,
                        "seed": group_seed,
                    }
                )

    manifest = {
        "schema_version": "1.0",
        "image_size": IMAGE_SIZE,
        "classes": CLASSES,
        "seed": seed,
        "base_per_class": base_per_class,
        "variants_per_base": variants_per_base,
        "total_images": len(records),
        "total_groups": len(CLASSES) * base_per_class,
        "disclaimer": (
            "Synthetic dataset only. Group splits by group_id prevent leakage "
            "between canonical and augmented copies, but metrics on this dataset "
            "do not establish real-world hand-drawn recognition accuracy."
        ),
        "records": records,
    }

    manifest_json = root / "manifest.json"
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    manifest_csv = root / "manifest.csv"
    fieldnames = ["file_path", "label", "group_id", "is_augmented", "variant_index", "seed"]
    with manifest_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    return {
        "output_dir": str(root),
        "manifest_json": str(manifest_json),
        "manifest_csv": str(manifest_csv),
        "total_images": len(records),
        "total_groups": len(CLASSES) * base_per_class,
    }


def _parse_args() -> argparse.Namespace:
    default_out = Path(__file__).resolve().parent.parent / "datasets" / "generated"
    parser = argparse.ArgumentParser(description="Generate synthetic PaperPhysics diagram dataset.")
    parser.add_argument("--output-dir", type=Path, default=default_out, help="Target dataset directory.")
    parser.add_argument("--base-per-class", type=int, default=25, help="Unique base drawing seeds per class.")
    parser.add_argument("--variants", type=int, default=4, help="Total images per base drawing (1 canonical + N-1 augmented).")
    parser.add_argument("--seed", type=int, default=42, help="Global RNG seed.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = generate_dataset(
        output_dir=args.output_dir,
        base_per_class=args.base_per_class,
        variants_per_base=args.variants,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
