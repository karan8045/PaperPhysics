"""Generate realistic hand-drawn-style physics diagram test PNGs for PaperPhysics.

Run with:
    /Users/karan/Github/PaperPhysics/backend/.venv/bin/python examples/drawings/generate_examples.py
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
W, H = 960, 720
INK = (32, 34, 42)  # Dark graphite / ink pen in BGR


def make_paper(seed: int = 42, warm: bool = True, uneven_lighting: bool = False, noise_std: float = 1.8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.array([239, 246, 250] if warm else [248, 248, 248], dtype=np.float32)  # Warm cream BGR
    img = np.broadcast_to(base, (H, W, 3)).copy()

    # Subtle paper fiber grain
    grain = rng.normal(0.0, noise_std, (H, W, 1)).astype(np.float32)
    img += grain

    # Gentle natural vignette / uneven lighting
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if uneven_lighting:
        # Strong diagonal shadow gradient (simulating desk lamp from upper-left)
        grad = 1.08 - 0.38 * (0.65 * (xx / W) + 0.45 * (yy / H))
        img *= grad[:, :, None]
        # Stronger Gaussian camera noise
        img += rng.normal(0.0, 11.5, (H, W, 3)).astype(np.float32)
    else:
        cx, cy = W / 2.0, H / 2.0
        dist = np.sqrt(((xx - cx) / W) ** 2 + ((yy - cy) / H) ** 2)
        vig = 1.0 - 0.08 * (dist ** 2)
        img *= vig[:, :, None]

    return np.clip(img, 0, 255).astype(np.uint8)


def jitter_line(
    img: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
    thickness: int = 4,
    jitter: float = 1.3,
    rng: np.random.Generator | None = None,
    color: tuple[int, int, int] = INK,
) -> None:
    rng = rng or np.random.default_rng(0)
    x1, y1 = p1
    x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    steps = max(2, int(length / 18.0))
    nx = -(y2 - y1) / max(length, 1e-6)
    ny = (x2 - x1) / max(length, 1e-6)

    pts = []
    for i in range(steps + 1):
        t = i / float(steps)
        px = x1 + t * (x2 - x1)
        py = y1 + t * (y2 - y1)
        if 0 < i < steps and jitter > 0:
            off = float(rng.normal(0.0, jitter))
            px += nx * off
            py += ny * off
        pts.append([int(round(px)), int(round(py))])
    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [arr], False, color, thickness, cv2.LINE_AA)


def jitter_circle(
    img: np.ndarray,
    center: tuple[float, float],
    radius: float,
    thickness: int = 4,
    filled: bool = False,
    jitter: float = 1.2,
    rng: np.random.Generator | None = None,
    color: tuple[int, int, int] = INK,
) -> None:
    rng = rng or np.random.default_rng(0)
    cx, cy = center
    n = max(24, int(radius * 1.4))
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    pts = []
    for a in angles:
        dr = float(rng.normal(0.0, jitter)) if jitter > 0 else 0.0
        px = cx + (radius + dr) * math.cos(a)
        py = cy + (radius + dr) * math.sin(a)
        pts.append([int(round(px)), int(round(py))])
    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    if filled:
        cv2.fillPoly(img, [arr], color, cv2.LINE_AA)
    else:
        cv2.polylines(img, [arr], True, color, thickness, cv2.LINE_AA)


def jitter_rect(
    img: np.ndarray,
    corners: list[tuple[float, float]],
    thickness: int = 4,
    filled: bool = False,
    jitter: float = 1.1,
    rng: np.random.Generator | None = None,
) -> None:
    rng = rng or np.random.default_rng(0)
    if filled:
        arr = np.array(corners, dtype=np.int32)
        cv2.fillConvexPoly(img, arr, INK, cv2.LINE_AA)
        return
    for i in range(4):
        jitter_line(img, corners[i], corners[(i + 1) % 4], thickness=thickness, jitter=jitter, rng=rng)


def draw_hatched_support(
    img: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
    side: str = "above",
    thickness: int = 4,
    rng: np.random.Generator | None = None,
) -> None:
    rng = rng or np.random.default_rng(0)
    jitter_line(img, p1, p2, thickness=thickness, jitter=1.0, rng=rng)
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    L = math.hypot(dx, dy)
    ux, uy = dx / max(L, 1e-6), dy / max(L, 1e-6)
    nx, ny = -uy, ux  # normal
    n_ticks = max(4, int(L / 30.0))
    for i in range(n_ticks + 1):
        t = (i + 0.3) / (n_ticks + 0.6)
        bx = p1[0] + t * dx
        by = p1[1] + t * dy
        if side == "above":
            ex, ey = bx + 16 * ux - 18 * nx, by + 16 * uy - 18 * ny
        elif side == "below":
            ex, ey = bx - 16 * ux + 18 * nx, by - 16 * uy + 18 * ny
        elif side == "left":
            ex, ey = bx - 18, by + 16
        else:
            ex, ey = bx + 18, by - 16
        jitter_line(img, (bx, by), (ex, ey), thickness=2, jitter=0.6, rng=rng)


def draw_arrow(
    img: np.ndarray,
    tail: tuple[float, float],
    head: tuple[float, float],
    thickness: int = 4,
    wing_len: float = 24.0,
    wing_deg: float = 28.0,
    rng: np.random.Generator | None = None,
) -> None:
    rng = rng or np.random.default_rng(0)
    jitter_line(img, tail, head, thickness=thickness, jitter=1.0, rng=rng)
    dx = tail[0] - head[0]
    dy = tail[1] - head[1]
    L = math.hypot(dx, dy)
    bx, by = dx / max(L, 1e-6), dy / max(L, 1e-6)
    rad = math.radians(wing_deg)
    for sgn in (-1.0, 1.0):
        c, s = math.cos(sgn * rad), math.sin(sgn * rad)
        wx = head[0] + wing_len * (c * bx - s * by)
        wy = head[1] + wing_len * (s * bx + c * by)
        jitter_line(img, head, (wx, wy), thickness=thickness, jitter=0.7, rng=rng)


def draw_spring_horizontal(
    img: np.ndarray,
    x_start: float,
    x_end: float,
    y_mid: float,
    coils: int = 6,
    amp: float = 34.0,
    thickness: int = 4,
    rng: np.random.Generator | None = None,
) -> None:
    rng = rng or np.random.default_rng(0)
    lead = 26.0
    xs0 = x_start + lead
    xe0 = x_end - lead
    jitter_line(img, (x_start, y_mid), (xs0, y_mid), thickness=thickness, jitter=0.7, rng=rng)

    n_pts = coils * 2
    step = (xe0 - xs0) / float(n_pts)
    prev = (xs0, y_mid)
    for i in range(1, n_pts):
        x = xs0 + i * step
        y = y_mid + (-amp if i % 2 == 1 else amp)
        jitter_line(img, prev, (x, y), thickness=thickness, jitter=0.8, rng=rng)
        prev = (x, y)
    jitter_line(img, prev, (xe0, y_mid), thickness=thickness, jitter=0.7, rng=rng)
    jitter_line(img, (xe0, y_mid), (x_end, y_mid), thickness=thickness, jitter=0.7, rng=rng)


def gen_simple_pendulum(seed: int = 1, uneven: bool = False, angle_deg: float = 28.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = make_paper(seed=seed, uneven_lighting=uneven)
    px, py = 460.0, 145.0
    # Ceiling support with hatch marks above
    draw_hatched_support(img, (250, py), (670, py), side="above", thickness=5, rng=rng)
    # Pivot dot
    jitter_circle(img, (px, py + 2), 9, filled=True, jitter=0.4, rng=rng)
    # String at angle_deg from vertical
    length = 340.0
    rad = math.radians(angle_deg)
    bob_r = 42.0
    bx = px + length * math.sin(rad)
    by = py + length * math.cos(rad)
    # String stops at rim of bob
    end_x = px + (length - bob_r) * math.sin(rad)
    end_y = py + (length - bob_r) * math.cos(rad)
    jitter_line(img, (px, py + 6), (end_x, end_y), thickness=4, jitter=1.1, rng=rng)
    # Hollow hand-drawn circular bob
    jitter_circle(img, (bx, by), bob_r, thickness=5, filled=False, jitter=1.4, rng=rng)
    return img


def gen_simple_pendulum_rotated() -> np.ndarray:
    img = gen_simple_pendulum(seed=2, uneven=False, angle_deg=24.0)
    center = (W / 2.0, H / 2.0)
    mat = cv2.getRotationMatrix2D(center, 18.0, 0.92)
    border_val = (int(img[10, 10, 0]), int(img[10, 10, 1]), int(img[10, 10, 2]))
    rotated = cv2.warpAffine(img, mat, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)
    return rotated


def gen_double_pendulum() -> np.ndarray:
    rng = np.random.default_rng(3)
    img = make_paper(seed=3)
    px, py = 460.0, 125.0
    draw_hatched_support(img, (260, py), (660, py), side="above", thickness=5, rng=rng)
    jitter_circle(img, (px, py + 2), 9, filled=True, jitter=0.4, rng=rng)

    L1, L2 = 220.0, 200.0
    t1, t2 = math.radians(28.0), math.radians(-22.0)
    r1, r2 = 34.0, 32.0

    b1x = px + L1 * math.sin(t1)
    b1y = py + L1 * math.cos(t1)
    b2x = b1x + L2 * math.sin(t2)
    b2y = b1y + L2 * math.cos(t2)

    jitter_line(img, (px, py + 6), (px + (L1 - r1) * math.sin(t1), py + (L1 - r1) * math.cos(t1)), thickness=4, jitter=1.0, rng=rng)
    jitter_circle(img, (b1x, b1y), r1, thickness=5, filled=False, jitter=1.3, rng=rng)
    jitter_line(
        img,
        (b1x + r1 * math.sin(t2), b1y + r1 * math.cos(t2)),
        (b2x - r2 * math.sin(t2), b2y - r2 * math.cos(t2)),
        thickness=4,
        jitter=1.0,
        rng=rng,
    )
    jitter_circle(img, (b2x, b2y), r2, thickness=5, filled=False, jitter=1.3, rng=rng)
    return img


def gen_spring_mass() -> np.ndarray:
    rng = np.random.default_rng(4)
    img = make_paper(seed=4)
    wall_x = 180.0
    floor_y = 430.0
    block_h = 110.0
    block_w = 125.0
    block_x = 560.0
    y_mid = floor_y - block_h / 2.0

    # Vertical hatched wall on left + horizontal floor beneath
    draw_hatched_support(img, (wall_x, 220), (wall_x, floor_y + 20), side="left", thickness=5, rng=rng)
    draw_hatched_support(img, (wall_x - 20, floor_y), (800, floor_y), side="below", thickness=4, rng=rng)
    # Crisp zigzag spring between wall and block
    draw_spring_horizontal(img, wall_x + 4, block_x - 4, y_mid, coils=6, amp=34.0, thickness=4, rng=rng)
    # Rectangular mass block resting on floor
    corners = [
        (block_x, floor_y - block_h - 4),
        (block_x + block_w, floor_y - block_h - 4),
        (block_x + block_w, floor_y - 4),
        (block_x, floor_y - 4),
    ]
    jitter_rect(img, corners, thickness=5, filled=False, jitter=1.2, rng=rng)
    return img


def gen_inclined_plane() -> np.ndarray:
    rng = np.random.default_rng(5)
    img = make_paper(seed=5)
    # Right-triangle ramp ~30 degrees
    p_left = (190.0, 560.0)
    p_right = (740.0, 560.0)
    slope_deg = 30.0
    ramp_h = (p_right[0] - p_left[0]) * math.tan(math.radians(slope_deg))
    p_top = (p_right[0], p_right[1] - ramp_h)

    # Triangle ramp
    jitter_line(img, p_left, p_right, thickness=5, jitter=1.1, rng=rng)
    jitter_line(img, p_right, p_top, thickness=5, jitter=1.1, rng=rng)
    jitter_line(img, p_left, p_top, thickness=5, jitter=1.1, rng=rng)

    # Rotated block resting cleanly on the sloped hypotenuse
    dx = p_top[0] - p_left[0]
    dy = p_top[1] - p_left[1]
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L  # along ramp upward
    nx, ny = uy, -ux  # outward normal (pointing up-left)
    t = 0.56
    bx = p_left[0] + t * dx
    by = p_left[1] + t * dy
    bw, bh = 104.0, 74.0
    gap = 6.0  # tiny gap so contour stays cleanly separable from ramp hypotenuse
    c0 = (bx - bw / 2 * ux + gap * nx, by - bw / 2 * uy + gap * ny)
    c1 = (bx + bw / 2 * ux + gap * nx, by + bw / 2 * uy + gap * ny)
    c2 = (bx + bw / 2 * ux + (bh + gap) * nx, by + bw / 2 * uy + (bh + gap) * ny)
    c3 = (bx - bw / 2 * ux + (bh + gap) * nx, by - bw / 2 * uy + (bh + gap) * ny)
    jitter_rect(img, [c0, c1, c2, c3], thickness=5, filled=False, jitter=1.0, rng=rng)
    return img


def gen_projectile() -> np.ndarray:
    rng = np.random.default_rng(6)
    img = make_paper(seed=6)
    ground_y = 565.0
    draw_hatched_support(img, (90, ground_y), (870, ground_y), side="below", thickness=4, rng=rng)

    bx, by, br = 185.0, ground_y - 42.0, 32.0
    jitter_circle(img, (bx, by), br, thickness=5, filled=False, jitter=1.2, rng=rng)

    # Launch velocity arrow at ~42 degrees upward-right
    ang = math.radians(42.0)
    tail = (bx + (br + 6) * math.cos(ang), by - (br + 6) * math.sin(ang))
    head = (bx + 175.0 * math.cos(ang), by - 175.0 * math.sin(ang))
    draw_arrow(img, tail, head, thickness=4, wing_len=24.0, wing_deg=28.0, rng=rng)

    # Dashed parabolic trajectory arc
    n_dashes = 18
    x0, y0 = bx + 190.0 * math.cos(ang), by - 190.0 * math.sin(ang)
    # Fit parabola peaking at (520, 195) landing near (800, ground_y - 10)
    ts = np.linspace(0.0, 1.0, n_dashes * 2)
    pts_x = (1 - ts) * x0 + ts * 810.0
    pts_y = (1 - ts) ** 2 * y0 + 2 * (1 - ts) * ts * 145.0 + ts ** 2 * (ground_y - 15)
    for i in range(0, len(ts) - 1, 2):
        jitter_line(img, (float(pts_x[i]), float(pts_y[i])), (float(pts_x[i + 1]), float(pts_y[i + 1])), thickness=3, jitter=0.6, rng=rng)
    return img


def gen_pulley() -> np.ndarray:
    rng = np.random.default_rng(7)
    img = make_paper(seed=7)
    ceil_y = 105.0
    cx, cy, r = 480.0, 205.0, 56.0
    draw_hatched_support(img, (290, ceil_y), (670, ceil_y), side="above", thickness=5, rng=rng)
    # Support rod from ceiling to pulley center
    jitter_line(img, (cx, ceil_y + 4), (cx, cy - r - 6), thickness=4, jitter=0.7, rng=rng)
    # Pulley wheel with center axle dot
    jitter_circle(img, (cx, cy), r, thickness=5, filled=False, jitter=1.2, rng=rng)
    jitter_circle(img, (cx, cy), 10, filled=True, jitter=0.4, rng=rng)

    # Left & right vertical strings dropping from rim
    lx, rx = cx - r, cx + r
    ly_bot, ry_bot = 435.0, 515.0
    jitter_line(img, (lx, cy + 4), (lx, ly_bot - 4), thickness=4, jitter=0.9, rng=rng)
    jitter_line(img, (rx, cy + 4), (rx, ry_bot - 4), thickness=4, jitter=0.9, rng=rng)

    # Two hanging rectangular masses
    mw, mh = 86.0, 92.0
    jitter_rect(img, [(lx - mw / 2, ly_bot), (lx + mw / 2, ly_bot), (lx + mw / 2, ly_bot + mh), (lx - mw / 2, ly_bot + mh)], thickness=5, rng=rng)
    mw2, mh2 = 72.0, 74.0
    jitter_rect(img, [(rx - mw2 / 2, ry_bot), (rx + mw2 / 2, ry_bot), (rx + mw2 / 2, ry_bot + mh2), (rx - mw2 / 2, ry_bot + mh2)], thickness=5, rng=rng)
    return img


def gen_collision() -> np.ndarray:
    rng = np.random.default_rng(8)
    img = make_paper(seed=8)
    ground_y = 465.0
    draw_hatched_support(img, (90, ground_y), (870, ground_y), side="below", thickness=4, rng=rng)

    r1, r2 = 46.0, 38.0
    b1 = (240.0, ground_y - r1 - 4)
    b2 = (710.0, ground_y - r2 - 4)
    jitter_circle(img, b1, r1, thickness=5, filled=False, jitter=1.3, rng=rng)
    jitter_circle(img, b2, r2, thickness=5, filled=False, jitter=1.3, rng=rng)

    # Two opposing horizontal velocity arrows pointing toward each other
    draw_arrow(img, (b1[0] + r1 + 10, b1[1]), (b1[0] + r1 + 145, b1[1]), thickness=4, wing_len=24.0, wing_deg=28.0, rng=rng)
    draw_arrow(img, (b2[0] - r2 - 10, b2[1]), (b2[0] - r2 - 135, b2[1]), thickness=4, wing_len=24.0, wing_deg=28.0, rng=rng)
    return img


def gen_blank_paper() -> np.ndarray:
    return make_paper(seed=9, warm=True, uneven_lighting=False, noise_std=2.0)


def gen_unrelated_random() -> np.ndarray:
    rng = np.random.default_rng(10)
    img = make_paper(seed=10)
    # Draw chaotic random scribbles, arbitrary overlapping segments, and scattered dots
    for _ in range(28):
        p1 = (float(rng.uniform(60, W - 60)), float(rng.uniform(60, H - 60)))
        p2 = (float(rng.uniform(60, W - 60)), float(rng.uniform(60, H - 60)))
        jitter_line(img, p1, p2, thickness=int(rng.integers(2, 5)), jitter=3.5, rng=rng)

    # Random wavy squiggle across the page
    pts = []
    for x in range(80, W - 80, 18):
        y = int(rng.uniform(90, H - 90))
        pts.append([x, y])
    cv2.polylines(img, [np.array(pts, dtype=np.int32).reshape(-1, 1, 2)], False, INK, 3, cv2.LINE_AA)

    # A couple small random blobs
    for _ in range(9):
        cx = float(rng.uniform(100, W - 100))
        cy = float(rng.uniform(100, H - 100))
        jitter_circle(img, (cx, cy), float(rng.uniform(6, 15)), thickness=3, filled=bool(rng.integers(0, 2)), jitter=2.0, rng=rng)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generators = {
        "simple_pendulum.png": lambda: gen_simple_pendulum(seed=1, uneven=False, angle_deg=28.0),
        "simple_pendulum_rotated.png": gen_simple_pendulum_rotated,
        "simple_pendulum_noisy.png": lambda: gen_simple_pendulum(seed=11, uneven=True, angle_deg=30.0),
        "double_pendulum.png": gen_double_pendulum,
        "spring_mass.png": gen_spring_mass,
        "inclined_plane.png": gen_inclined_plane,
        "projectile.png": gen_projectile,
        "pulley.png": gen_pulley,
        "collision.png": gen_collision,
        "blank_paper.png": gen_blank_paper,
        "unrelated_random.png": gen_unrelated_random,
    }
    for fname, fn in generators.items():
        img = fn()
        out_path = OUT_DIR / fname
        ok = cv2.imwrite(str(out_path), img)
        if not ok:
            raise RuntimeError(f"Failed to write {out_path}")
        print(f"Wrote {out_path} ({img.shape[1]}x{img.shape[0]})")


if __name__ == "__main__":
    main()
