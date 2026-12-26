"""Generate a crisp 1920x1080 LinkedIn hero graphic using REAL PaperPhysics RK4 trajectories."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.physics import run_simulation  # noqa: E402


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/Library/Fonts/JetBrainsMono-Regular.ttf",
            "/System/Library/Fonts/Courier.ttc",
        ]
        if mono
        else (
            [
                "/System/Library/Fonts/SFNS.ttf",
                "/System/Library/Fonts/HelveticaNeue.ttc",
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            ]
            if bold
            else [
                "/System/Library/Fonts/SFNS.ttf",
                "/System/Library/Fonts/HelveticaNeue.ttc",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
            ]
        )
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def main() -> None:
    W, H = 1920, 1080
    # Run REAL nonlinear double pendulum with Chaos Mode (RK4, dt=0.001)
    sim = run_simulation(
        system_type="double_pendulum",
        parameters={
            "mass1": 1.0,
            "mass2": 1.0,
            "length1": 1.0,
            "length2": 1.0,
            "gravity": 9.81,
            "initial_angle1_deg": 122.0,
            "initial_angle2_deg": 116.0,
            "damping1": 0.0,
            "damping2": 0.0,
        },
        solver_method="rk4",
        time_step=0.001,
        duration=12.0,
        sample_rate=60.0,
        chaos_mode=True,
        chaos_delta_rad=0.002,
    )
    samples = sim["samples"]
    sec = sim["secondary_samples"]
    drift = sim["diagnostics"]["max_relative_energy_drift"]
    lyap = sim["lyapunov_estimate"] or 0.0

    # Base obsidian canvas
    img = Image.new("RGBA", (W, H), (8, 11, 16, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    # Subtle radial glow behind right viewport & center bridge
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow, "RGBA")
    gd.ellipse([980, 120, 1860, 980], fill=(99, 230, 190, 22))
    gd.ellipse([700, 280, 1300, 860], fill=(96, 165, 250, 20))
    gd.ellipse([120, 220, 740, 880], fill=(251, 191, 36, 12))
    glow = glow.filter(ImageFilter.GaussianBlur(110))
    img = Image.alpha_composite(img, glow)
    draw = ImageDraw.Draw(img, "RGBA")

    # Precision subtle engineering grid (on overlay for true alpha blending)
    grid = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    grid_d = ImageDraw.Draw(grid, "RGBA")
    for x in range(0, W, 48):
        grid_d.line([(x, 0), (x, H)], fill=(148, 163, 184, 10), width=1)
    for y in range(0, H, 48):
        grid_d.line([(0, y), (W, y)], fill=(148, 163, 184, 10), width=1)
    for x in range(0, W, 240):
        grid_d.line([(x, 0), (x, H)], fill=(148, 163, 184, 20), width=1)
    for y in range(0, H, 240):
        grid_d.line([(0, y), (W, y)], fill=(148, 163, 184, 20), width=1)
    img = Image.alpha_composite(img, grid)
    draw = ImageDraw.Draw(img, "RGBA")

    # Top header brand lockup
    f_badge = load_font(17, bold=True, mono=True)
    f_title = load_font(62, bold=True)
    f_sub = load_font(26, bold=False)
    f_label = load_font(18, mono=True)
    f_small = load_font(17, mono=True)

    # Small eyebrow pill (drawn with true alpha compositing)
    pill = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    pd = ImageDraw.Draw(pill, "RGBA")
    pd.rounded_rectangle([88, 60, 466, 98], radius=19, fill=(99, 230, 190, 28), outline=(99, 230, 190, 140), width=1)
    img = Image.alpha_composite(img, pill)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse([106, 74, 116, 84], fill=(99, 230, 190, 255))
    draw.text((130, 69), "OPEN-SOURCE · LOCAL-FIRST LAB", font=f_badge, fill=(99, 230, 190, 255))

    draw.text((88, 116), "PaperPhysics", font=f_title, fill=(241, 245, 249, 255))
    draw.text((90, 190), "Draw it. Scan it. Simulate it.", font=f_sub, fill=(148, 163, 184, 245))

    # Right header metrics pills
    stats = [
        ("8", "SYSTEMS"),
        ("5", "SOLVERS"),
        ("48/48", "TESTS PASS"),
        ("0", "PAID APIS"),
    ]
    sx = 1230
    for val, lbl in stats:
        draw.rounded_rectangle([sx, 82, sx + 140, 162], radius=14, fill=(21, 27, 36, 220), outline=(255, 255, 255, 24), width=1)
        draw.text((sx + 18, 94), val, font=load_font(30, bold=True, mono=True), fill=(99, 230, 190, 255))
        draw.text((sx + 18, 132), lbl, font=load_font(14, mono=True), fill=(148, 163, 184, 220))
        sx += 156

    # ── LEFT PANEL: Tactile Sketchbook Paper (Hand-drawn Double Pendulum) ─────
    px, py, pw, ph = 90, 286, 560, 620
    # Soft drop shadow
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh, "RGBA")
    sd.rounded_rectangle([px + 10, py + 22, px + pw + 10, py + ph + 22], radius=20, fill=(0, 0, 0, 145))
    sh = sh.filter(ImageFilter.GaussianBlur(26))
    img = Image.alpha_composite(img, sh)
    draw = ImageDraw.Draw(img, "RGBA")

    # Warm paper sheet
    draw.rounded_rectangle([px, py, px + pw, py + ph], radius=18, fill=(247, 242, 230, 255), outline=(214, 206, 189, 255), width=2)
    # Notebook rules & red margin
    for ly in range(py + 70, py + ph - 30, 38):
        draw.line([(px + 18, ly), (px + pw - 18, ly)], fill=(120, 145, 175, 42), width=1)
    draw.line([(px + 58, py + 16), (px + 58, py + ph - 16)], fill=(195, 105, 105, 65), width=2)

    draw.text((px + 78, py + 24), "01 · PAPER SKETCH", font=f_label, fill=(71, 85, 105, 220))

    # Draw authentic hand-drawn graphite double pendulum
    spiv = (px + 280, py + 168)
    draw.line([(spiv[0] - 110, spiv[1]), (spiv[0] + 110, spiv[1])], fill=(41, 37, 36, 235), width=5)
    for hx in range(spiv[0] - 102, spiv[0] + 106, 20):
        draw.line([(hx, spiv[1]), (hx + 12, spiv[1] - 16)], fill=(68, 64, 60, 190), width=3)

    # Sketch angles
    st1, st2 = math.radians(32), math.radians(-24)
    sL1, sL2 = 165, 150
    sb1 = (spiv[0] + sL1 * math.sin(st1), spiv[1] + sL1 * math.cos(st1))
    sb2 = (sb1[0] + sL2 * math.sin(st2), sb1[1] + sL2 * math.cos(st2))

    # Dashed reference vertical
    for dy in range(0, 140, 16):
        draw.line([(spiv[0], spiv[1] + dy), (spiv[0], spiv[1] + dy + 8)], fill=(100, 116, 139, 130), width=2)
    draw.arc([spiv[0] - 58, spiv[1] - 58, spiv[0] + 58, spiv[1] + 58], start=58, end=90, fill=(100, 116, 139, 160), width=2)
    draw.text((spiv[0] + 12, spiv[1] + 66), "θ₁", font=load_font(22, mono=True), fill=(71, 85, 105, 220))

    # Graphite rods (double stroke for organic pencil feel)
    for ox, oy, a in [(0, 0, 235), (1.5, 1, 90)]:
        draw.line([(spiv[0] + ox, spiv[1] + oy), (sb1[0] + ox, sb1[1] + oy)], fill=(41, 37, 36, a), width=5)
        draw.line([(sb1[0] + ox, sb1[1] + oy), (sb2[0] + ox, sb2[1] + oy)], fill=(41, 37, 36, a), width=5)

    # Pivot & bobs
    draw.ellipse([spiv[0] - 9, spiv[1] - 9, spiv[0] + 9, spiv[1] + 9], fill=(28, 25, 23, 255))
    draw.ellipse([sb1[0] - 26, sb1[1] - 26, sb1[0] + 26, sb1[1] + 26], fill=(247, 242, 230, 255), outline=(41, 37, 36, 240), width=5)
    draw.ellipse([sb2[0] - 30, sb2[1] - 30, sb2[0] + 30, sb2[1] + 30], fill=(247, 242, 230, 255), outline=(41, 37, 36, 240), width=5)
    draw.text((sb1[0] + 36, sb1[1] - 12), "m₁, L₁", font=load_font(20, mono=True), fill=(51, 65, 85, 220))
    draw.text((sb2[0] + 40, sb2[1] - 12), "m₂, L₂", font=load_font(20, mono=True), fill=(51, 65, 85, 220))

    # OpenCV Detection Brackets + Mint Scan Line sweeping paper
    scan_y = py + 318
    scan_glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sgd = ImageDraw.Draw(scan_glow, "RGBA")
    sgd.rectangle([px + 14, scan_y - 38, px + pw - 14, scan_y], fill=(16, 185, 129, 42))
    sgd.line([(px + 12, scan_y), (px + pw - 12, scan_y)], fill=(13, 148, 136, 255), width=4)
    scan_glow = scan_glow.filter(ImageFilter.GaussianBlur(2))
    img = Image.alpha_composite(img, scan_glow)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.line([(px + 10, scan_y), (px + pw - 10, scan_y)], fill=(99, 230, 190, 255), width=3)

    # Corner CV bounding brackets around diagram
    bx1, by1, bx2, by2 = int(px + 145), int(py + 128), int(px + 455), int(py + 510)
    blen = 28
    bc = (13, 148, 136, 230)
    for (cx, cy, dx, dy) in [
        (bx1, by1, 1, 1),
        (bx2, by1, -1, 1),
        (bx1, by2, 1, -1),
        (bx2, by2, -1, -1),
    ]:
        draw.line([(cx, cy), (cx + dx * blen, cy)], fill=bc, width=4)
        draw.line([(cx, cy), (cx, cy + dy * blen)], fill=bc, width=4)

    # Bottom badge inside paper (clean translucent mint pill with crisp dark-teal text)
    bpill = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bpd = ImageDraw.Draw(bpill, "RGBA")
    bpd.rounded_rectangle([px + 76, py + ph - 66, px + pw - 34, py + ph - 26], radius=8, fill=(13, 148, 136, 30), outline=(13, 148, 136, 150), width=1)
    img = Image.alpha_composite(img, bpill)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.text((px + 94, py + ph - 55), "OpenCV + NetworkX  ·  double_pendulum  ·  94%", font=load_font(15, bold=True, mono=True), fill=(15, 118, 110, 255))

    # ── CENTER BRIDGE: Arrows + Symbolic Math ─────────────────────────────────
    cx1, cx2 = 668, 938
    mid_y = 580
    # Connecting left & right subtle arrows
    draw.line([(px + pw + 2, mid_y), (cx1 + 12, mid_y)], fill=(99, 230, 190, 180), width=2)
    draw.line([(cx2 - 12, mid_y), (952, mid_y)], fill=(99, 230, 190, 220), width=3)
    draw.polygon([(958, mid_y), (944, mid_y - 9), (944, mid_y + 9)], fill=(99, 230, 190, 255))

    eq_cards = [
        ("02 · RECOGNISE", "Graph G = (V, E)", (96, 165, 250)),
        ("03 · DERIVE", "L = T - V  (SymPy)", (99, 230, 190)),
        ("04 · INTEGRATE", "RK4 · dt = 0.001 s", (251, 191, 36)),
    ]
    ey = 416
    for tag, eq, col in eq_cards:
        draw.rounded_rectangle([cx1 + 12, ey, cx2 - 12, ey + 82], radius=12, fill=(16, 21, 29, 240), outline=(col[0], col[1], col[2], 95), width=1)
        draw.text((cx1 + 28, ey + 14), tag, font=load_font(13, mono=True), fill=(col[0], col[1], col[2], 235))
        draw.text((cx1 + 28, ey + 42), eq, font=load_font(20, bold=True, mono=True), fill=(241, 245, 249, 255))
        ey += 112

    # ── RIGHT PANEL: Dark-Glass Live Simulation Viewport ──────────────────────
    rx, ry, rw, rh = 960, 286, 870, 620
    draw.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=18, fill=(16, 21, 29, 245), outline=(255, 255, 255, 28), width=1)

    # Top bar inside viewport
    draw.line([(rx, ry + 54), (rx + rw, ry + 54)], fill=(255, 255, 255, 18), width=1)
    draw.ellipse([rx + 22, ry + 21, rx + 34, ry + 33], fill=(99, 230, 190, 255))
    draw.text((rx + 46, ry + 18), "05 · LABORATORY SIMULATION  ·  CHAOS MODE (REAL RK4 DATA)", font=f_small, fill=(203, 213, 225, 240))

    # Draw REAL double-pendulum chaotic trajectories from Python engine!
    piv_r = (rx + rw // 2, ry + 230)
    scale = 112.0

    trail_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td = ImageDraw.Draw(trail_layer, "RGBA")

    # Draw trailing window (last ~280 frames) for both twin pendulums
    start_i = max(0, len(samples) - 340)
    pts1 = [(piv_r[0] + s["x2"] * scale, piv_r[1] - s["y2"] * scale) for s in samples[start_i:]]
    pts2 = [(piv_r[0] + s["x2"] * scale, piv_r[1] - s["y2"] * scale) for s in sec[start_i:]]

    for i in range(1, len(pts2)):
        alpha = int(20 + 215 * (i / len(pts2)))
        td.line([pts2[i - 1], pts2[i]], fill=(251, 191, 36, alpha), width=3)
    for i in range(1, len(pts1)):
        alpha = int(25 + 230 * (i / len(pts1)))
        td.line([pts1[i - 1], pts1[i]], fill=(99, 230, 190, alpha), width=3)

    img = Image.alpha_composite(img, trail_layer)
    draw = ImageDraw.Draw(img, "RGBA")

    # Current pendulum rods & bobs at final frame
    last1 = samples[-1]
    last2 = sec[-1]
    for s, col_rod, col_bob in [
        (last2, (251, 191, 36, 150), (251, 191, 36, 225)),
        (last1, (226, 232, 240, 245), (99, 230, 190, 255)),
    ]:
        p1 = (piv_r[0] + s["x1"] * scale, piv_r[1] - s["y1"] * scale)
        p2 = (piv_r[0] + s["x2"] * scale, piv_r[1] - s["y2"] * scale)
        draw.line([piv_r, p1], fill=col_rod, width=4)
        draw.line([p1, p2], fill=col_rod, width=4)
        draw.ellipse([p1[0] - 11, p1[1] - 11, p1[0] + 11, p1[1] + 11], fill=col_bob, outline=(8, 11, 16, 255), width=2)
        draw.ellipse([p2[0] - 14, p2[1] - 14, p2[0] + 14, p2[1] + 14], fill=col_bob, outline=(8, 11, 16, 255), width=2)
    draw.ellipse([piv_r[0] - 7, piv_r[1] - 7, piv_r[0] + 7, piv_r[1] + 7], fill=(241, 245, 249, 255))

    # Mini real telemetry graph at bottom of viewport (KE vs PE vs Total E)
    gx1, gy1, gx2, gy2 = rx + 28, ry + 458, rx + rw - 28, ry + rh - 26
    draw.rounded_rectangle([gx1, gy1, gx2, gy2], radius=10, fill=(8, 11, 16, 225), outline=(255, 255, 255, 18), width=1)
    draw.text((gx1 + 16, gy1 + 10), f"ENERGY TELEMETRY (KE / PE / TOTAL)   ·   MAX DRIFT: {drift:.2e}   ·   λ ≈ {lyap:.2f} s⁻¹", font=load_font(14, mono=True), fill=(148, 163, 184, 235))

    ke_vals = [s["kinetic_energy"] for s in samples[::3]]
    pe_vals = [s["potential_energy"] for s in samples[::3]]
    et_vals = [s["total_energy"] for s in samples[::3]]
    e_min = min(min(ke_vals), min(pe_vals), min(et_vals)) - 1.0
    e_max = max(max(ke_vals), max(pe_vals), max(et_vals)) + 1.0
    px_l, px_r = gx1 + 16, gx2 - 16
    py_t, py_b = gy1 + 38, gy2 - 14

    def map_pts(vals: list[float]) -> list[tuple[float, float]]:
        n = len(vals)
        out = []
        for i, v in enumerate(vals):
            xx = px_l + (px_r - px_l) * (i / max(1, n - 1))
            yy = py_b - (py_b - py_t) * ((v - e_min) / max(1e-9, e_max - e_min))
            out.append((xx, yy))
        return out

    draw.line(map_pts(ke_vals), fill=(96, 165, 250, 235), width=2)
    draw.line(map_pts(pe_vals), fill=(251, 191, 36, 220), width=2)
    draw.line(map_pts(et_vals), fill=(99, 230, 190, 255), width=2)

    # Bottom caption strip
    draw.text(
        (90, 962),
        "github.com/karan8045/PaperPhysics   ·   FastAPI · SciPy · SymPy · OpenCV · NetworkX · Next.js 15 · KaTeX",
        font=load_font(20, mono=True),
        fill=(148, 163, 184, 215),
    )

    out_path = ROOT / "docs" / "paperphysics_linkedin.png"
    img.convert("RGB").save(out_path, "PNG", optimize=True)
    print(f"Saved {out_path} ({W}x{H}) — drift={drift:.2e}, lyapunov={lyap:.4f}")


if __name__ == "__main__":
    main()
