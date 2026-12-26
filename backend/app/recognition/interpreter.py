from __future__ import annotations

import math
from typing import Any

import networkx as nx

from app.schemas.models import (
    CanonicalDiagram,
    ConstraintSpec,
    DetectedPrimitive,
    DiagramGraph,
    GraphEdge,
    GraphNode,
    RecognitionCandidate,
    RecognizeResponse,
    SemanticObject,
    SolverConfig,
)


REJECTION_CONFIDENCE_THRESHOLD = 0.48
AMBIGUITY_MARGIN = 0.15


def _dist(p1: list[float] | tuple[float, float], p2: list[float] | tuple[float, float]) -> float:
    return math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1]))


def _point_to_segment_dist(px: float, py: float, p1: list[float], p2: list[float]) -> float:
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dx, dy = x2 - x1, y2 - y1
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-8:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / len_sq))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _dist_point_to_prim(pt: list[float], p: DetectedPrimitive) -> float:
    px, py = float(pt[0]), float(pt[1])
    if p.kind in ("circle", "wheel") and p.center and p.radius:
        return max(0.0, abs(_dist(pt, p.center) - float(p.radius)))
    if p.kind == "pivot" and p.center:
        return _dist(pt, p.center)
    if p.kind in ("line", "string", "ground", "support", "inclined_surface", "spring", "arrow") and len(p.points) >= 2:
        return _point_to_segment_dist(px, py, p.points[0], p.points[-1])
    if len(p.bbox) == 4:
        bx, by, bw, bh = [float(v) for v in p.bbox]
        cx = max(bx, min(px, bx + bw))
        cy = max(by, min(py, by + bh))
        return math.hypot(px - cx, py - cy)
    if p.center:
        return _dist(pt, p.center)
    return 1e9


def _dist_prim_to_prim(a: DetectedPrimitive, b: DetectedPrimitive) -> float:
    """Approximate minimum Euclidean distance between two primitives."""
    # Check endpoints against the other primitive
    dists: list[float] = []
    if a.center:
        dists.append(_dist_point_to_prim(a.center, b))
    if b.center:
        dists.append(_dist_point_to_prim(b.center, a))
    for pt in (a.points[:1] + a.points[-1:]) if a.points else []:
        dists.append(_dist_point_to_prim(pt, b))
    for pt in (b.points[:1] + b.points[-1:]) if b.points else []:
        dists.append(_dist_point_to_prim(pt, a))
    # Circle rim to circle rim
    if a.kind in ("circle", "wheel") and b.kind in ("circle", "wheel") and a.radius and b.radius and a.center and b.center:
        dists.append(max(0.0, _dist(a.center, b.center) - float(a.radius) - float(b.radius)))
    return min(dists) if dists else 1e9


def _get_endpoints(p: DetectedPrimitive) -> list[list[float]]:
    if len(p.points) >= 2:
        return [p.points[0], p.points[-1]]
    if p.center:
        return [p.center, p.center]
    return []


def _prim_to_center_or_rim_dist(pt: list[float], p: DetectedPrimitive) -> float:
    if p.kind in ("circle", "wheel") and p.center and p.radius:
        return min(_dist(pt, p.center), abs(_dist(pt, p.center) - float(p.radius)))
    return _dist_point_to_prim(pt, p)


def _normalize_primitives(primitives: list[DetectedPrimitive | dict[str, Any]]) -> list[DetectedPrimitive]:
    out: list[DetectedPrimitive] = []
    for i, item in enumerate(primitives):
        if isinstance(item, DetectedPrimitive):
            out.append(item)
        else:
            d = dict(item)
            if "id" not in d:
                d["id"] = f"{d.get('kind', 'line')}_{i + 1}"
            out.append(DetectedPrimitive(**d))
    return out


def _try_optional_ml_hint(primitives: list[DetectedPrimitive], image_size: list[int]) -> dict[str, Any] | None:
    """Optional hook to query local ML inference module if present. Zero hard dependency."""
    try:
        import importlib

        mod = importlib.import_module("machine_learning.inference")  # type: ignore[import-not-found]
        fn = getattr(mod, "predict_diagram", None)
        if callable(fn):
            return fn([p.model_dump() for p in primitives], image_size)
    except Exception:
        return None
    return None


def build_diagram_graph(
    primitives: list[DetectedPrimitive],
    image_size: list[int],
) -> tuple[nx.DiGraph, DiagramGraph]:
    """Build a NetworkX semantic diagram graph connecting detected primitives."""
    w, h = float(image_size[0]), float(image_size[1])
    min_dim = max(100.0, min(w, h))
    tol = max(24.0, 0.055 * min_dim)

    g = nx.DiGraph()
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []

    for p in primitives:
        pos = p.center if len(p.center) == 2 else [0.0, 0.0]
        props = dict(p.metadata or {})
        if p.radius is not None:
            props["radius_px"] = p.radius
        if p.length_px is not None:
            props["length_px"] = p.length_px
        if p.angle_rad is not None:
            props["angle_rad"] = p.angle_rad

        label = p.kind.replace("_", " ").title()
        g.add_node(p.id, type=p.kind, label=label, position=pos, confidence=p.confidence, prim=p, properties=props)
        nodes.append(
            GraphNode(
                id=p.id,
                type=p.kind,
                label=label,
                position=pos,
                confidence=p.confidence,
                properties=props,
            )
        )

    def _add_edge(src: str, dst: str, relation: str, conf: float = 0.8, props: dict[str, Any] | None = None) -> None:
        if src == dst or g.has_edge(src, dst):
            return
        ep = props or {}
        g.add_edge(src, dst, relation=relation, confidence=conf, properties=ep)
        edges.append(
            GraphEdge(
                source=src,
                target=dst,
                relation=relation,  # type: ignore[arg-type]
                confidence=round(max(0.0, min(1.0, conf)), 3),
                properties=ep,
            )
        )

    bodies = [p for p in primitives if p.kind in ("circle", "rectangle", "mass")]
    circles = [p for p in primitives if p.kind in ("circle", "wheel")]
    pivots = [p for p in primitives if p.kind == "pivot"]
    grounds = [p for p in primitives if p.kind in ("ground", "support")]
    strings = [p for p in primitives if p.kind in ("string", "line")]
    springs = [p for p in primitives if p.kind == "spring"]
    ramps = [p for p in primitives if p.kind == "inclined_surface"]
    arrows = [p for p in primitives if p.kind == "arrow"]
    wheels = [p for p in primitives if p.kind == "wheel"]

    # 1. Pivot <-> ground/ceiling
    for pv in pivots:
        for gr in grounds:
            d = _dist_prim_to_prim(pv, gr)
            if d <= tol * 1.1:
                _add_edge(pv.id, gr.id, "attached_to", 0.9, {"distance_px": round(d, 1)})

    # 2. Strings/lines <-> pivots, wheels, grounds, bodies
    for st in strings:
        eps = _get_endpoints(st)
        if not eps:
            continue
        for pv in pivots:
            d = min(_dist(ep, pv.center) for ep in eps if pv.center)
            if d <= tol * 1.15:
                _add_edge(st.id, pv.id, "rotates_around", 0.9, {"distance_px": round(d, 1)})
        for gr in grounds:
            d = min(_dist_point_to_prim(ep, gr) for ep in eps)
            if d <= tol * 0.95:
                _add_edge(st.id, gr.id, "attached_to", 0.82, {"distance_px": round(d, 1)})
        for wh in wheels:
            d = min(_prim_to_center_or_rim_dist(ep, wh) for ep in eps)
            if d <= tol * 1.2:
                _add_edge(st.id, wh.id, "rotates_around", 0.88, {"distance_px": round(d, 1)})
        for bd in bodies:
            d = min(_prim_to_center_or_rim_dist(ep, bd) for ep in eps)
            if d <= tol * 1.25:
                # If body is below midpoint of string, it's suspended_from
                if bd.center and st.center and bd.center[1] >= st.center[1] - 0.1 * (st.length_px or 40):
                    _add_edge(bd.id, st.id, "suspended_from", 0.86, {"distance_px": round(d, 1)})
                else:
                    _add_edge(bd.id, st.id, "connected_to", 0.78, {"distance_px": round(d, 1)})

    # 3. Springs <-> walls/grounds/pivots/masses
    for sp in springs:
        eps = _get_endpoints(sp)
        for bd in bodies:
            d = _dist_prim_to_prim(sp, bd)
            if d <= tol * 1.6:
                _add_edge(sp.id, bd.id, "attached_to", 0.92, {"distance_px": round(d, 1)})
        for gr in grounds + pivots:
            d = _dist_prim_to_prim(sp, gr)
            if d <= tol * 1.5:
                _add_edge(sp.id, gr.id, "attached_to", 0.88, {"distance_px": round(d, 1)})
        # If endpoints exist and body sits along spring axis near end
        if eps:
            for bd in bodies:
                if bd.center and any(_dist_point_to_prim(ep, bd) <= tol * 1.4 for ep in eps):
                    _add_edge(sp.id, bd.id, "attached_to", 0.92)

    # 4. Bodies <-> inclined_surface / ground (resting_on)
    for bd in bodies:
        for rm in ramps:
            d = _dist_prim_to_prim(bd, rm)
            if d <= tol * 1.35:
                _add_edge(bd.id, rm.id, "resting_on", 0.9, {"distance_px": round(d, 1)})
        for gr in grounds:
            if gr.metadata.get("role") == "floor" or (gr.center and bd.center and gr.center[1] > bd.center[1]):
                d = _dist_prim_to_prim(bd, gr)
                if d <= tol * 1.25:
                    _add_edge(bd.id, gr.id, "resting_on", 0.85, {"distance_px": round(d, 1)})

    # 5. Arrows -> bodies (acts_on)
    for arr in arrows:
        if len(arr.points) < 2:
            continue
        tail = arr.points[0]
        best_body = None
        best_d = 1e9
        for bd in circles + [b for b in bodies if b.kind != "circle"]:
            d = _prim_to_center_or_rim_dist(tail, bd)
            if d < best_d:
                best_d = d
                best_body = bd
        if best_body is not None and best_d <= tol * 2.2:
            _add_edge(arr.id, best_body.id, "acts_on", 0.88, {"distance_px": round(best_d, 1)})

    # 6. Horizontally aligned body pairs (collides_with candidate)
    for i in range(len(bodies)):
        for j in range(i + 1, len(bodies)):
            b1, b2 = bodies[i], bodies[j]
            if not (b1.center and b2.center):
                continue
            dy = abs(b1.center[1] - b2.center[1])
            dx = abs(b1.center[0] - b2.center[0])
            if dy <= max(32.0, 0.08 * h) and dx >= 25.0:
                _add_edge(b1.id, b2.id, "collides_with", 0.65, {"dy_px": round(dy, 1), "dx_px": round(dx, 1)})

    # 7. Wheel <-> ceiling/support
    for wh in wheels:
        for gr in grounds + pivots:
            if _dist_prim_to_prim(wh, gr) <= tol * 2.0:
                _add_edge(wh.id, gr.id, "attached_to", 0.85)

    return g, DiagramGraph(nodes=nodes, edges=edges)


def _clutter_penalty(total_count: int, matched_count: int, spare: int = 2) -> float:
    """Penalize excessive unmatched unrelated primitives so random drawings get rejected."""
    if total_count <= matched_count + spare:
        return 0.0
    excess = total_count - matched_count - spare
    return min(0.55, 0.065 * excess)


def _score_double_pendulum(
    prims: list[DetectedPrimitive],
    g: nx.DiGraph,
    image_size: list[int],
) -> tuple[float, str, list[str], dict[str, Any], dict[str, str], list[SemanticObject], list[ConstraintSpec], list[str]]:
    w, h = float(image_size[0]), float(image_size[1])
    tol = max(34.0, 0.085 * min(w, h))

    circles = [p for p in prims if p.kind == "circle"]
    strings = [p for p in prims if p.kind in ("string", "line")]
    pivots = [p for p in prims if p.kind == "pivot"]
    grounds = [p for p in prims if p.kind == "ground" and p.metadata.get("role") != "floor"]
    springs = [p for p in prims if p.kind == "spring"]

    if len(circles) < 2 or len(strings) < 2 or springs:
        return 0.0, "", [], {}, {}, [], [], []

    best: tuple[float, Any] | None = None

    # Candidate anchor points (explicit pivots or top-center of ceiling line)
    anchors: list[tuple[list[float], DetectedPrimitive | None]] = [(pv.center, pv) for pv in pivots if pv.center]
    for gr in grounds:
        if len(gr.points) >= 2:
            mid = [(gr.points[0][0] + gr.points[1][0]) / 2.0, (gr.points[0][1] + gr.points[1][1]) / 2.0]
            anchors.append((mid, gr))

    # Search for chain: top_end -> s1 -> b1 -> s2 -> b2
    for s1 in strings:
        if len(s1.points) < 2:
            continue
        p1_top, p1_bot = (s1.points[0], s1.points[1]) if s1.points[0][1] <= s1.points[1][1] else (s1.points[1], s1.points[0])
        if (s1.length_px or _dist(p1_top, p1_bot)) < 28.0:
            continue
        if p1_bot[1] - p1_top[1] < 12.0:
            continue

        # Check anchor near top of s1
        anchor_pt = p1_top
        anchor_prim: DetectedPrimitive | None = None
        has_anchor = False
        for ap, ap_prim in anchors:
            d = _dist_point_to_prim(p1_top, ap_prim) if ap_prim else _dist(p1_top, ap)
            if d <= tol:
                anchor_pt = ap_prim.center if (ap_prim and ap_prim.kind == "pivot" and ap_prim.center) else p1_top
                anchor_prim = ap_prim
                has_anchor = True
                break

        for b1 in circles:
            if not b1.center or _dist(p1_bot, b1.center) > tol + (b1.radius or 20.0):
                continue
            if b1.center[1] <= anchor_pt[1] + 15.0:
                continue

            for s2 in strings:
                if s2.id == s1.id or len(s2.points) < 2:
                    continue
                p2_top, p2_bot = (s2.points[0], s2.points[1]) if s2.points[0][1] <= s2.points[1][1] else (s2.points[1], s2.points[0])
                if (s2.length_px or _dist(p2_top, p2_bot)) < 28.0:
                    continue
                if _dist(p2_top, b1.center) > tol + (b1.radius or 20.0):
                    continue

                for b2 in circles:
                    if b2.id == b1.id or not b2.center:
                        continue
                    if _dist(p2_bot, b2.center) > tol + (b2.radius or 20.0):
                        continue
                    if b2.center[1] <= b1.center[1] + 12.0:
                        continue

                    score = 0.80
                    matched = [s1.id, b1.id, s2.id, b2.id]
                    if has_anchor and anchor_prim is not None:
                        score += 0.14
                        matched.append(anchor_prim.id)
                    # Bonus for explicit ceiling ground line attached to pivot
                    for gr in grounds:
                        if gr.id not in matched and _dist_point_to_prim(anchor_pt, gr) <= tol:
                            score += 0.04
                            matched.append(gr.id)
                            break

                    score -= _clutter_penalty(len(prims), len(matched), spare=2)
                    if best is None or score > best[0]:
                        best = (score, (anchor_pt, anchor_prim, s1, b1, s2, b2, matched))

    if best is None:
        return 0.0, "", [], {}, {}, [], [], []

    score, (anchor_pt, anchor_prim, s1, b1, s2, b2, matched) = best
    score = max(0.0, min(0.98, score))

    # Extract geometric initial angles (relative to straight downward (0, +1))
    theta1 = math.atan2(b1.center[0] - anchor_pt[0], b1.center[1] - anchor_pt[1])
    theta2 = math.atan2(b2.center[0] - b1.center[0], b2.center[1] - b1.center[1])
    L1_px = _dist(anchor_pt, b1.center)
    L2_px = _dist(b1.center, b2.center)

    params = {
        "length1": 1.0,
        "length2": round(max(0.3, min(3.0, L2_px / max(L1_px, 1.0))), 2),
        "mass1": 1.0,
        "mass2": 1.0,
        "gravity": 9.81,
        "theta1_rad": round(theta1, 4),
        "theta2_rad": round(theta2, 4),
        "theta1_deg": round(math.degrees(theta1), 2),
        "theta2_deg": round(math.degrees(theta2), 2),
        "omega1": 0.0,
        "omega2": 0.0,
    }
    sources = {
        "length1": "default",
        "length2": "estimated",
        "mass1": "default",
        "mass2": "default",
        "gravity": "default",
        "theta1_rad": "detected",
        "theta2_rad": "detected",
        "theta1_deg": "detected",
        "theta2_deg": "detected",
        "omega1": "default",
        "omega2": "default",
    }
    objects = [
        SemanticObject(id="pivot_anchor", type="pivot", label="Pivot", position=anchor_pt, source_primitive_id=anchor_prim.id if anchor_prim else None),
        SemanticObject(id="bob_1", type="bob", label="Bob 1", position=b1.center, mass=1.0, radius=b1.radius, source_primitive_id=b1.id),
        SemanticObject(id="bob_2", type="bob", label="Bob 2", position=b2.center, mass=1.0, radius=b2.radius, source_primitive_id=b2.id),
    ]
    constraints = [
        ConstraintSpec(type="rigid_rod", **{"from": "pivot_anchor", "to": "bob_1", "length": None}),
        ConstraintSpec(type="rigid_rod", **{"from": "bob_1", "to": "bob_2", "length": None}),
    ]
    warnings = [
        "Absolute rod lengths (m) cannot be inferred from pixel coordinates; length1 uses default 1.0 m and length2 preserves the detected pixel ratio.",
        "Masses and initial angular velocities use defaults until specified by the user.",
    ]
    rationale = f"Detected sequential pivot -> rod -> bob1 -> rod -> bob2 chain (theta1={math.degrees(theta1):.1f}°, theta2={math.degrees(theta2):.1f}°)."
    return round(score, 3), rationale, matched, params, sources, objects, constraints, warnings


def _score_simple_pendulum(
    prims: list[DetectedPrimitive],
    g: nx.DiGraph,
    image_size: list[int],
) -> tuple[float, str, list[str], dict[str, Any], dict[str, str], list[SemanticObject], list[ConstraintSpec], list[str]]:
    w, h = float(image_size[0]), float(image_size[1])
    tol = max(34.0, 0.085 * min(w, h))

    circles = [p for p in prims if p.kind == "circle"]
    wheels = [p for p in prims if p.kind == "wheel"]
    strings = [p for p in prims if p.kind in ("string", "line")]
    pivots = [p for p in prims if p.kind == "pivot"]
    grounds = [p for p in prims if p.kind == "ground" and p.metadata.get("role") != "floor"]
    springs = [p for p in prims if p.kind == "spring"]
    arrows = [p for p in prims if p.kind == "arrow"]

    if not circles or not strings or springs or wheels:
        return 0.0, "", [], {}, {}, [], [], []

    best: tuple[float, Any] | None = None
    for st in strings:
        if len(st.points) < 2:
            continue
        p_top, p_bot = (st.points[0], st.points[1]) if st.points[0][1] <= st.points[1][1] else (st.points[1], st.points[0])
        if (st.length_px or _dist(p_top, p_bot)) < 32.0:
            continue
        if p_bot[1] - p_top[1] < 16.0:
            continue

        # Must end near a circular bob below
        for bob in circles:
            if not bob.center or _dist(p_bot, bob.center) > tol + (bob.radius or 20.0):
                continue
            if bob.center[1] <= p_top[1] + 20.0:
                continue

            anchor_pt = p_top
            anchor_prim: DetectedPrimitive | None = None
            has_pivot = False
            has_ceiling = False
            matched = [st.id, bob.id]

            for pv in pivots:
                if pv.center and _dist(p_top, pv.center) <= tol:
                    anchor_pt = pv.center
                    anchor_prim = pv
                    has_pivot = True
                    matched.append(pv.id)
                    break

            for gr in grounds:
                if _dist_point_to_prim(anchor_pt, gr) <= tol * 1.1:
                    has_ceiling = True
                    if gr.id not in matched:
                        matched.append(gr.id)
                    if anchor_prim is None:
                        anchor_prim = gr
                    break

            # Score strongly if pivot and/or ceiling present
            score = 0.62
            if has_pivot:
                score += 0.20
            if has_ceiling:
                score += 0.12
            if arrows:
                score -= 0.10
            # Penalize if there is a 2nd bob hanging below (that's probably a double pendulum!)
            if len(circles) >= 2 and any(c.id != bob.id and c.center and c.center[1] > bob.center[1] + 15 for c in circles):
                score -= 0.25

            score -= _clutter_penalty(len(prims), len(matched), spare=2)
            if best is None or score > best[0]:
                best = (score, (anchor_pt, anchor_prim, st, bob, matched))

    if best is None:
        return 0.0, "", [], {}, {}, [], [], []

    score, (anchor_pt, anchor_prim, st, bob, matched) = best
    score = max(0.0, min(0.98, score))

    theta = math.atan2(bob.center[0] - anchor_pt[0], bob.center[1] - anchor_pt[1])
    params = {
        "length": 1.0,
        "mass": 1.0,
        "gravity": 9.81,
        "initial_angle_rad": round(theta, 4),
        "initial_angle_deg": round(math.degrees(theta), 2),
        "initial_angular_velocity": 0.0,
        "damping": 0.0,
    }
    sources = {
        "length": "default",
        "mass": "default",
        "gravity": "default",
        "initial_angle_rad": "detected",
        "initial_angle_deg": "detected",
        "initial_angular_velocity": "default",
        "damping": "default",
    }
    objects = [
        SemanticObject(id="pivot_anchor", type="pivot", label="Pivot", position=anchor_pt, source_primitive_id=anchor_prim.id if anchor_prim else None),
        SemanticObject(id="bob_1", type="bob", label="Pendulum Bob", position=bob.center, mass=1.0, radius=bob.radius, source_primitive_id=bob.id),
    ]
    constraints = [
        ConstraintSpec(type="rigid_rod", **{"from": "pivot_anchor", "to": "bob_1", "length": None}),
    ]
    warnings = [
        "Pendulum length in meters cannot be determined from uncalibrated pixels; using default length = 1.0 m.",
        "Mass, gravity (9.81 m/s²), and damping use defaults until calibrated or edited.",
    ]
    rationale = f"Detected top anchor/ceiling with connecting string/rod and single bob below (angle={math.degrees(theta):.1f}° from vertical)."
    return round(score, 3), rationale, matched, params, sources, objects, constraints, warnings


def _score_spring_mass(
    prims: list[DetectedPrimitive],
    g: nx.DiGraph,
    image_size: list[int],
) -> tuple[float, str, list[str], dict[str, Any], dict[str, str], list[SemanticObject], list[ConstraintSpec], list[str]]:
    w, h = float(image_size[0]), float(image_size[1])
    tol = max(40.0, 0.10 * min(w, h))

    springs = [p for p in prims if p.kind == "spring"]
    if not springs:
        return 0.0, "", [], {}, {}, [], [], []

    masses = [p for p in prims if p.kind in ("rectangle", "mass", "circle")]
    supports = [p for p in prims if p.kind in ("support", "ground", "pivot")]

    best: tuple[float, Any] | None = None
    for sp in springs:
        score = 0.56 + 0.16 * sp.confidence
        matched = [sp.id]
        chosen_mass: DetectedPrimitive | None = None
        chosen_wall: DetectedPrimitive | None = None

        # Find closest attached mass
        if masses:
            masses_sorted = sorted(masses, key=lambda m: _dist_prim_to_prim(sp, m))
            if _dist_prim_to_prim(sp, masses_sorted[0]) <= tol * 1.4:
                chosen_mass = masses_sorted[0]
                score += 0.18 if chosen_mass.kind == "rectangle" else 0.12
                matched.append(chosen_mass.id)

        # Find closest wall/ceiling/support
        for sup in supports:
            if _dist_prim_to_prim(sp, sup) <= tol * 1.4:
                if chosen_wall is None:
                    chosen_wall = sup
                    score += 0.08
                if sup.id not in matched:
                    matched.append(sup.id)
            elif chosen_mass is not None and _dist_prim_to_prim(chosen_mass, sup) <= tol:
                if sup.id not in matched:
                    matched.append(sup.id)

        score -= _clutter_penalty(len(prims), len(matched), spare=3)
        if best is None or score > best[0]:
            best = (score, (sp, chosen_mass, chosen_wall, matched))

    if best is None:
        return 0.0, "", [], {}, {}, [], [], []

    score, (sp, chosen_mass, chosen_wall, matched) = best
    score = max(0.0, min(0.98, score))
    orientation = str(sp.metadata.get("orientation", "horizontal"))
    if orientation not in ("horizontal", "vertical"):
        orientation = "horizontal"

    params = {
        "mass": 1.0,
        "spring_constant": 12.0,
        "damping": 0.1,
        "initial_displacement": 0.5,
        "initial_velocity": 0.0,
        "gravity": 9.81,
        "orientation": orientation,
    }
    sources = {
        "mass": "default",
        "spring_constant": "default",
        "damping": "default",
        "initial_displacement": "default",
        "initial_velocity": "default",
        "gravity": "default",
        "orientation": "detected",
    }
    objects = [
        SemanticObject(id="spring_1", type="spring", label="Spring", position=sp.center, source_primitive_id=sp.id),
    ]
    constraints: list[ConstraintSpec] = []
    if chosen_wall:
        objects.append(SemanticObject(id="wall_anchor", type="support", label="Anchor Wall", position=chosen_wall.center, source_primitive_id=chosen_wall.id))
        constraints.append(ConstraintSpec(type="spring_anchor", **{"from": "wall_anchor", "to": "spring_1"}))
    if chosen_mass:
        objects.append(SemanticObject(id="mass_1", type="block", label="Mass Block", position=chosen_mass.center, mass=1.0, source_primitive_id=chosen_mass.id))
        constraints.append(ConstraintSpec(type="spring_attachment", **{"from": "spring_1", "to": "mass_1"}))

    warnings = [
        "Spring constant k (N/m), mass (kg), and initial displacement (m) cannot be read from pixel geometry; defaults applied.",
    ]
    rationale = f"Detected {orientation} zigzag spring ({sp.metadata.get('peaks', '?')} extrema) connected to mass/support."
    return round(score, 3), rationale, matched, params, sources, objects, constraints, warnings


def _score_inclined_plane(
    prims: list[DetectedPrimitive],
    g: nx.DiGraph,
    image_size: list[int],
) -> tuple[float, str, list[str], dict[str, Any], dict[str, str], list[SemanticObject], list[ConstraintSpec], list[str]]:
    w, h = float(image_size[0]), float(image_size[1])
    tol = max(40.0, 0.095 * min(w, h))

    ramps = [p for p in prims if p.kind == "inclined_surface"]
    if not ramps:
        return 0.0, "", [], {}, {}, [], [], []

    blocks = [p for p in prims if p.kind in ("rectangle", "mass", "circle")]
    grounds = [p for p in prims if p.kind == "ground"]

    best: tuple[float, Any] | None = None
    for rm in ramps:
        slope_deg = float(rm.metadata.get("slope_deg") or math.degrees(abs(rm.angle_rad or 0.5)))
        if slope_deg < 8.0 or slope_deg > 76.0:
            continue
        score = 0.58 + 0.14 * rm.confidence
        matched = [rm.id]
        chosen_block: DetectedPrimitive | None = None

        for blk in blocks:
            d = _dist_prim_to_prim(blk, rm)
            if d <= tol * 1.4:
                chosen_block = blk
                score += 0.22 if blk.kind == "rectangle" else 0.16
                matched.append(blk.id)
                break

        for gr in grounds:
            if _dist_prim_to_prim(rm, gr) <= tol * 1.2:
                score += 0.05
                matched.append(gr.id)
                break

        score -= _clutter_penalty(len(prims), len(matched), spare=3)
        if best is None or score > best[0]:
            best = (score, (rm, chosen_block, slope_deg, matched))

    if best is None:
        return 0.0, "", [], {}, {}, [], [], []

    score, (rm, chosen_block, slope_deg, matched) = best
    score = max(0.0, min(0.98, score))

    slope_rad = math.radians(slope_deg)
    params = {
        "slope_angle_rad": round(slope_rad, 4),
        "slope_angle_deg": round(slope_deg, 2),
        "mass": 2.0,
        "friction_coeff": 0.15,
        "gravity": 9.81,
        "initial_position": 0.0,
        "initial_velocity": 0.0,
    }
    sources = {
        "slope_angle_rad": "detected",
        "slope_angle_deg": "detected",
        "mass": "default",
        "friction_coeff": "default",
        "gravity": "default",
        "initial_position": "default",
        "initial_velocity": "default",
    }
    objects = [
        SemanticObject(id="ramp_1", type="inclined_surface", label="Inclined Plane", position=rm.center, source_primitive_id=rm.id, properties={"slope_deg": round(slope_deg, 2)}),
    ]
    constraints: list[ConstraintSpec] = []
    if chosen_block:
        objects.append(SemanticObject(id="block_1", type="block", label="Sliding Block", position=chosen_block.center, mass=2.0, source_primitive_id=chosen_block.id))
        constraints.append(ConstraintSpec(type="sliding_contact", **{"from": "block_1", "to": "ramp_1"}))

    warnings = [
        f"Slope angle ({slope_deg:.1f}°) is estimated from detected ramp geometry. Mass, friction coefficient, and ramp length use defaults.",
    ]
    rationale = f"Detected sloped ramp ({slope_deg:.1f}°)" + (" with block resting on it." if chosen_block else ".")
    return round(score, 3), rationale, matched, params, sources, objects, constraints, warnings


def _score_pulley(
    prims: list[DetectedPrimitive],
    g: nx.DiGraph,
    image_size: list[int],
) -> tuple[float, str, list[str], dict[str, Any], dict[str, str], list[SemanticObject], list[ConstraintSpec], list[str]]:
    w, h = float(image_size[0]), float(image_size[1])
    tol = max(36.0, 0.085 * min(w, h))

    wheels = [p for p in prims if p.kind in ("wheel", "circle")]
    strings = [p for p in prims if p.kind in ("string", "line")]
    masses = [p for p in prims if p.kind in ("rectangle", "mass", "circle")]
    grounds = [p for p in prims if p.kind == "ground"]

    if not wheels or len(strings) < 2:
        return 0.0, "", [], {}, {}, [], [], []

    best: tuple[float, Any] | None = None
    for wh in wheels:
        if not wh.center or not wh.radius:
            continue
        cx, cy = wh.center
        r = float(wh.radius)
        # Find roughly vertical strings descending from left and right rims
        left_strings: list[DetectedPrimitive] = []
        right_strings: list[DetectedPrimitive] = []
        for st in strings:
            if len(st.points) < 2:
                continue
            p_top, p_bot = (st.points[0], st.points[1]) if st.points[0][1] <= st.points[1][1] else (st.points[1], st.points[0])
            dy = p_bot[1] - p_top[1]
            dx = abs(p_bot[0] - p_top[0])
            if dy < max(30.0, 0.7 * r) or dx / max(dy, 1.0) > 0.35:
                continue
            if abs(p_top[1] - cy) <= r + tol * 0.9:
                if abs(p_top[0] - (cx - r)) <= r * 0.8 + tol * 0.5:
                    left_strings.append(st)
                elif abs(p_top[0] - (cx + r)) <= r * 0.8 + tol * 0.5:
                    right_strings.append(st)

        if not (left_strings and right_strings):
            continue

        ls = max(left_strings, key=lambda s: s.length_px or 0.0)
        rs = max(right_strings, key=lambda s: s.length_px or 0.0)
        if ls.id == rs.id:
            continue

        l_bot = ls.points[1] if ls.points[0][1] <= ls.points[1][1] else ls.points[0]
        r_bot = rs.points[1] if rs.points[0][1] <= rs.points[1][1] else rs.points[0]

        m_left = next((m for m in masses if m.id != wh.id and m.center and _dist_point_to_prim(l_bot, m) <= tol * 1.25), None)
        m_right = next((m for m in masses if m.id not in (wh.id, m_left.id if m_left else "") and m.center and _dist_point_to_prim(r_bot, m) <= tol * 1.25), None)

        score = 0.68
        if wh.kind == "wheel":
            score += 0.12
        matched = [wh.id, ls.id, rs.id]
        if m_left:
            score += 0.08
            matched.append(m_left.id)
        if m_right:
            score += 0.08
            matched.append(m_right.id)
        # Ceiling support bonus
        for gr in grounds:
            if gr.center and gr.center[1] < cy and _dist_prim_to_prim(wh, gr) <= tol * 2.2:
                score += 0.04
                matched.append(gr.id)
                break
        # Add short hanger line between wheel & ceiling if present
        for st in strings:
            if st.id not in matched and len(st.points) >= 2:
                p_bot_s = st.points[1] if st.points[0][1] <= st.points[1][1] else st.points[0]
                if p_bot_s[1] <= cy + r * 0.3 and _dist(p_bot_s, wh.center) <= r + tol:
                    matched.append(st.id)

        score -= _clutter_penalty(len(prims), len(matched), spare=2)
        if best is None or score > best[0]:
            best = (score, (wh, ls, rs, m_left, m_right, matched))

    if best is None:
        return 0.0, "", [], {}, {}, [], [], []

    score, (wh, ls, rs, m_left, m_right, matched) = best
    score = max(0.0, min(0.98, score))

    params = {
        "mass1": 2.0,
        "mass2": 1.0,
        "pulley_radius": 0.1,
        "gravity": 9.81,
        "damping": 0.0,
    }
    sources = {k: "default" for k in params}
    objects = [
        SemanticObject(id="pulley_wheel", type="wheel", label="Pulley Wheel", position=wh.center, radius=wh.radius, source_primitive_id=wh.id),
    ]
    constraints: list[ConstraintSpec] = []
    if m_left:
        objects.append(SemanticObject(id="mass_1", type="block", label="Left Mass (m1)", position=m_left.center, mass=2.0, source_primitive_id=m_left.id))
        constraints.append(ConstraintSpec(type="pulley_rope", **{"from": "mass_1", "to": "pulley_wheel"}))
    if m_right:
        objects.append(SemanticObject(id="mass_2", type="block", label="Right Mass (m2)", position=m_right.center, mass=1.0, source_primitive_id=m_right.id))
        constraints.append(ConstraintSpec(type="pulley_rope", **{"from": "mass_2", "to": "pulley_wheel"}))

    warnings = [
        "Masses (m1, m2) and pulley radius in meters cannot be inferred from pixels; default values are used.",
    ]
    rationale = "Detected pulley wheel with left and right hanging vertical strings and suspended masses."
    return round(score, 3), rationale, matched, params, sources, objects, constraints, warnings


def _score_projectile(
    prims: list[DetectedPrimitive],
    g: nx.DiGraph,
    image_size: list[int],
) -> tuple[float, str, list[str], dict[str, Any], dict[str, str], list[SemanticObject], list[ConstraintSpec], list[str]]:
    w, h = float(image_size[0]), float(image_size[1])
    tol = max(40.0, 0.10 * min(w, h))

    circles = [p for p in prims if p.kind == "circle"]
    arrows = [p for p in prims if p.kind == "arrow"]
    curves = [p for p in prims if p.kind == "curved_line"]
    grounds = [p for p in prims if p.kind == "ground" and p.metadata.get("role") != "ceiling"]
    springs = [p for p in prims if p.kind == "spring"]

    if not circles or not arrows or springs:
        return 0.0, "", [], {}, {}, [], [], []

    best: tuple[float, Any] | None = None
    for ball in circles:
        if not ball.center:
            continue
        for arr in arrows:
            if len(arr.points) < 2:
                continue
            tail, head = arr.points[0], arr.points[1]
            d_tail = _prim_to_center_or_rim_dist(tail, ball)
            if d_tail > tol * 1.8:
                continue
            # World-frame launch angle (flip y because image y grows downward)
            dx = head[0] - tail[0]
            dy = -(head[1] - tail[1])
            launch_deg = math.degrees(math.atan2(dy, dx))
            # Projectiles launch at an angle (not strictly flat horizontal collision arrow!)
            is_angled = abs(launch_deg) > 12.0 and abs(launch_deg) < 168.0
            score = 0.62 if is_angled else 0.42
            matched = [ball.id, arr.id]

            # Trajectory arc bonus
            has_arc = False
            for cv_p in curves:
                if _dist_prim_to_prim(ball, cv_p) <= tol * 3.0 or _dist_prim_to_prim(arr, cv_p) <= tol * 2.5:
                    score += 0.22
                    matched.append(cv_p.id)
                    has_arc = True
                    break

            # Floor ground bonus
            for gr in grounds:
                if gr.center and gr.center[1] >= ball.center[1] - (ball.radius or 20.0):
                    score += 0.10
                    matched.append(gr.id)
                    break

            # If there are 2 horizontally aligned balls with arrows, favor collision instead
            if len(circles) >= 2 and not has_arc:
                if any(c.id != ball.id and c.center and abs(c.center[1] - ball.center[1]) <= 0.09 * h for c in circles):
                    score -= 0.28

            score -= _clutter_penalty(len(prims), len(matched), spare=2)
            if best is None or score > best[0]:
                best = (score, (ball, arr, launch_deg, matched))

    if best is None:
        return 0.0, "", [], {}, {}, [], [], []

    score, (ball, arr, launch_deg, matched) = best
    score = max(0.0, min(0.98, score))

    clamped_deg = max(1.0, min(89.0, abs(launch_deg) if abs(launch_deg) <= 90.0 else 180.0 - abs(launch_deg)))
    params = {
        "initial_speed": 15.0,
        "launch_angle_rad": round(math.radians(clamped_deg), 4),
        "launch_angle_deg": round(clamped_deg, 2),
        "initial_height": 0.0,
        "gravity": 9.81,
        "mass": 1.0,
        "drag_coeff": 0.0,
    }
    sources = {
        "initial_speed": "default",
        "launch_angle_rad": "detected",
        "launch_angle_deg": "detected",
        "initial_height": "default",
        "gravity": "default",
        "mass": "default",
        "drag_coeff": "default",
    }
    objects = [
        SemanticObject(id="projectile_1", type="ball", label="Projectile", position=ball.center, mass=1.0, radius=ball.radius, source_primitive_id=ball.id),
        SemanticObject(id="velocity_vec", type="arrow", label="Launch Velocity", position=arr.center, source_primitive_id=arr.id, properties={"launch_angle_deg": round(clamped_deg, 2)}),
    ]
    constraints: list[ConstraintSpec] = []
    warnings = [
        f"Launch angle ({clamped_deg:.1f}°) is estimated from the velocity arrow. Initial speed (15 m/s) and height use defaults.",
    ]
    rationale = f"Detected circular launch body with outward launch arrow ({clamped_deg:.1f}°)" + (" and trajectory arc." if any(m.startswith("curved") for m in matched) else ".")
    return round(score, 3), rationale, matched, params, sources, objects, constraints, warnings


def _score_collision(
    prims: list[DetectedPrimitive],
    g: nx.DiGraph,
    image_size: list[int],
) -> tuple[float, str, list[str], dict[str, Any], dict[str, str], list[SemanticObject], list[ConstraintSpec], list[str]]:
    w, h = float(image_size[0]), float(image_size[1])
    tol = max(40.0, 0.10 * min(w, h))

    bodies = [p for p in prims if p.kind in ("circle", "rectangle", "mass")]
    arrows = [p for p in prims if p.kind == "arrow"]
    grounds = [p for p in prims if p.kind == "ground"]
    springs = [p for p in prims if p.kind == "spring"]

    if len(bodies) < 2 or springs:
        return 0.0, "", [], {}, {}, [], [], []

    best: tuple[float, Any] | None = None
    for i in range(len(bodies)):
        for j in range(i + 1, len(bodies)):
            b1, b2 = bodies[i], bodies[j]
            if not (b1.center and b2.center):
                continue
            # Order left to right
            if b1.center[0] > b2.center[0]:
                b1, b2 = b2, b1
            dy = abs(b1.center[1] - b2.center[1])
            dx = abs(b2.center[0] - b1.center[0])
            if dy > max(38.0, 0.09 * h) or dx < 35.0:
                continue

            score = 0.50
            matched = [b1.id, b2.id]

            # Ground alignment bonus
            on_ground = False
            for gr in grounds:
                if gr.center and gr.center[1] >= max(b1.center[1], b2.center[1]) - 10.0:
                    d1 = _dist_prim_to_prim(b1, gr)
                    d2 = _dist_prim_to_prim(b2, gr)
                    if d1 <= tol * 1.4 and d2 <= tol * 1.4:
                        score += 0.18
                        matched.append(gr.id)
                        on_ground = True
                        break

            # Horizontal velocity arrows near b1 / b2
            n_horiz_arrows = 0
            toward_each_other = False
            for arr in arrows:
                if len(arr.points) < 2:
                    continue
                tail, head = arr.points[0], arr.points[1]
                adx = head[0] - tail[0]
                ady = head[1] - tail[1]
                if abs(ady) / max(abs(adx), 1e-6) > 0.35:
                    continue
                if _prim_to_center_or_rim_dist(tail, b1) <= tol * 2.2 or _dist_prim_to_prim(arr, b1) <= tol * 1.8:
                    n_horiz_arrows += 1
                    matched.append(arr.id)
                    if adx > 0:
                        toward_each_other = True
                elif _prim_to_center_or_rim_dist(tail, b2) <= tol * 2.2 or _dist_prim_to_prim(arr, b2) <= tol * 1.8:
                    n_horiz_arrows += 1
                    matched.append(arr.id)
                    if adx < 0:
                        toward_each_other = True

            if n_horiz_arrows >= 2:
                score += 0.24
            elif n_horiz_arrows == 1:
                score += 0.14
            if toward_each_other:
                score += 0.06
            # Penalize if no ground AND no horizontal arrows (could just be two random circles!)
            if not on_ground and n_horiz_arrows == 0:
                score -= 0.25

            score -= _clutter_penalty(len(prims), len(set(matched)), spare=2)
            if best is None or score > best[0]:
                best = (score, (b1, b2, list(dict.fromkeys(matched)), n_horiz_arrows))

    if best is None:
        return 0.0, "", [], {}, {}, [], [], []

    score, (b1, b2, matched, n_arrows) = best
    score = max(0.0, min(0.98, score))

    params = {
        "mass1": 1.5,
        "mass2": 1.0,
        "velocity1": 2.0,
        "velocity2": -1.5,
        "restitution": 0.9,
        "friction_coeff": 0.0,
    }
    sources = {k: "default" for k in params}
    objects = [
        SemanticObject(id="body_1", type="ball" if b1.kind == "circle" else "block", label="Body 1", position=b1.center, mass=1.5, radius=b1.radius, source_primitive_id=b1.id),
        SemanticObject(id="body_2", type="ball" if b2.kind == "circle" else "block", label="Body 2", position=b2.center, mass=1.0, radius=b2.radius, source_primitive_id=b2.id),
    ]
    constraints = [
        ConstraintSpec(type="collision_pair", **{"from": "body_1", "to": "body_2"}),
    ]
    warnings = [
        "Masses, velocities, and restitution coefficient cannot be read from static pixels; default values applied.",
    ]
    rationale = f"Detected two horizontally aligned bodies with {n_arrows} horizontal velocity arrow(s)."
    return round(score, 3), rationale, matched, params, sources, objects, constraints, warnings


def _score_orbital(
    prims: list[DetectedPrimitive],
    g: nx.DiGraph,
    image_size: list[int],
) -> tuple[float, str, list[str], dict[str, Any], dict[str, str], list[SemanticObject], list[ConstraintSpec], list[str]]:
    circles = [p for p in prims if p.kind == "circle"]
    curves = [p for p in prims if p.kind == "curved_line"]
    strings = [p for p in prims if p.kind == "string"]
    grounds = [p for p in prims if p.kind == "ground"]
    springs = [p for p in prims if p.kind == "spring"]
    ramps = [p for p in prims if p.kind == "inclined_surface"]

    if len(circles) < 2 or strings or grounds or springs or ramps:
        return 0.0, "", [], {}, {}, [], [], []

    sorted_c = sorted(circles, key=lambda c: float(c.radius or 0.0), reverse=True)
    big, small = sorted_c[0], sorted_c[1]
    if not (big.radius and small.radius and big.center and small.center):
        return 0.0, "", [], {}, {}, [], [], []

    ratio = float(big.radius) / max(float(small.radius), 1.0)
    if ratio < 1.35:
        return 0.0, "", [], {}, {}, [], [], []

    score = 0.45
    matched = [big.id, small.id]
    if curves:
        score += 0.30
        matched.append(curves[0].id)
    if ratio >= 1.8:
        score += 0.10

    score -= _clutter_penalty(len(prims), len(matched), spare=2)
    score = max(0.0, min(0.95, score))

    params = {
        "central_mass": 5.97e24,
        "satellite_mass": 1000.0,
        "initial_distance": 1.0e7,
        "initial_speed": 6300.0,
        "gravity_constant": 6.674e-11,
    }
    sources = {k: "default" for k in params}
    objects = [
        SemanticObject(id="central_body", type="planet", label="Central Body", position=big.center, radius=big.radius, source_primitive_id=big.id),
        SemanticObject(id="orbiter", type="satellite", label="Orbiting Body", position=small.center, radius=small.radius, source_primitive_id=small.id),
    ]
    constraints = [
        ConstraintSpec(type="gravitational_orbit", **{"from": "orbiter", "to": "central_body"}),
    ]
    warnings = [
        "Orbital masses, separation distance, and tangential speed use standard defaults; pixel scale is uncalibrated.",
    ]
    rationale = f"Detected large central circle (r={big.radius:.0f}px) and smaller satellite (r={small.radius:.0f}px) on curved path."
    return round(score, 3), rationale, matched, params, sources, objects, constraints, warnings


_CLASSIFIERS = [
    ("double_pendulum", _score_double_pendulum),
    ("simple_pendulum", _score_simple_pendulum),
    ("spring_mass", _score_spring_mass),
    ("inclined_plane", _score_inclined_plane),
    ("pulley", _score_pulley),
    ("projectile", _score_projectile),
    ("collision", _score_collision),
    ("orbital", _score_orbital),
]


def recognize_diagram(
    primitives: list[DetectedPrimitive | dict[str, Any]],
    image_size: list[int] | None = None,
    is_blank: bool = False,
    user_hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Recognize a physics diagram from detected primitives using NetworkX graph reasoning."""
    size = list(image_size) if (image_size and len(image_size) == 2) else [800, 600]
    norm_prims = _normalize_primitives(primitives)

    # Hard rejection for blank images or zero primitives
    if is_blank or len(norm_prims) == 0:
        resp = RecognizeResponse(
            system_type="unknown",
            confidence=0.0,
            is_rejected=True,
            rejection_reason="Blank page or no geometric primitives detected.",
            warnings=["No physics diagram could be found. Draw with darker ink on a plain background."],
            calibration_required=True,
            suggested_actions=["Draw a clearer physics diagram and rescan.", "Try adjusting lighting or contrast."],
        )
        return resp.model_dump(by_alias=True)

    # Build semantic graph
    nx_graph, diagram_graph = build_diagram_graph(norm_prims, size)

    # Score all 8 systems
    scored: list[tuple[str, float, str, list[str], dict[str, Any], dict[str, str], list[SemanticObject], list[ConstraintSpec], list[str]]] = []
    for sys_type, fn in _CLASSIFIERS:
        conf, rationale, matched, params, sources, objs, cons, warns = fn(norm_prims, nx_graph, size)
        if conf > 0.0:
            scored.append((sys_type, conf, rationale, matched, params, sources, objs, cons, warns))

    # Optional user hint boost (gentle, never overrides blank/random rejection)
    hint_type = (user_hints or {}).get("system_type")
    if hint_type:
        scored = [
            (st, min(0.99, c + 0.08) if st == hint_type else c, r, m, p, s, o, cs, w)
            for (st, c, r, m, p, s, o, cs, w) in scored
        ]

    # Optional ML model enrichment (no hard dependency)
    ml_hint = _try_optional_ml_hint(norm_prims, size)
    if ml_hint and ml_hint.get("system_type") and float(ml_hint.get("confidence", 0.0)) >= 0.7:
        ml_type = ml_hint["system_type"]
        scored = [
            (st, min(0.99, c + 0.05) if st == ml_type else c, r, m, p, s, o, cs, w)
            for (st, c, r, m, p, s, o, cs, w) in scored
        ]

    scored.sort(key=lambda t: t[1], reverse=True)

    candidates = [
        RecognitionCandidate(
            system_type=t[0],  # type: ignore[arg-type]
            confidence=round(t[1], 3),
            rationale=t[2],
            matched_primitives=t[3],
        )
        for t in scored[:5]
    ]

    # Check extreme clutter / unstructured noise rejection
    if not scored:
        resp = RecognizeResponse(
            system_type="unknown",
            confidence=0.0,
            is_rejected=True,
            rejection_reason="Detected shapes do not match any supported physics diagram.",
            candidates=[],
            graph=diagram_graph,
            warnings=["Unrecognized drawing or unrelated content."],
            calibration_required=True,
            suggested_actions=[
                "Supported diagrams: simple pendulum, double pendulum, spring-mass, inclined plane, projectile, pulley, collision, orbital.",
                "Use the manual editor or select a preset system.",
            ],
        )
        return resp.model_dump(by_alias=True)

    best = scored[0]
    best_type, best_conf, _, _, params, sources, objs, cons, warns = best

    if best_conf < REJECTION_CONFIDENCE_THRESHOLD:
        resp = RecognizeResponse(
            system_type="unknown",
            confidence=round(best_conf, 3),
            is_rejected=True,
            rejection_reason=(
                f"Low recognition confidence ({best_conf:.2f} < {REJECTION_CONFIDENCE_THRESHOLD:.2f}). "
                "The image may be noisy, incomplete, or unrelated to supported physics systems."
            ),
            candidates=candidates,
            graph=diagram_graph,
            warnings=[
                "Image rejected to avoid false detection.",
                *warns,
            ],
            calibration_required=True,
            suggested_actions=[
                "Ensure clean, distinct strokes on a plain background.",
                "Remove unrelated marks or select the system manually in the editor.",
            ],
        )
        return resp.model_dump(by_alias=True)

    # Ambiguity check: top 2 candidates within 0.15
    ambiguous = len(scored) >= 2 and (best_conf - scored[1][1]) <= AMBIGUITY_MARGIN and scored[1][1] >= 0.35

    all_warnings = list(warns)
    if ambiguous:
        all_warnings.append(
            f"Ambiguous diagram: '{best_type}' ({best_conf:.2f}) is close to '{scored[1][0]}' ({scored[1][1]:.2f}). Please verify."
        )
    all_warnings.append("Calibration required: pixel distances are never treated as meters.")

    resp = RecognizeResponse(
        system_type=best_type,  # type: ignore[arg-type]
        confidence=round(best_conf, 3),
        is_rejected=False,
        rejection_reason=None,
        ambiguous=ambiguous,
        candidates=candidates,
        graph=diagram_graph,
        objects=objs,
        constraints=cons,
        parameters=params,
        parameter_sources=sources,  # type: ignore[arg-type]
        warnings=all_warnings,
        calibration_required=True,
        suggested_actions=[
            "Verify detected angles and enter calibrated real-world lengths/masses before running quantitative experiments.",
            *(["Confirm the intended system type between top candidates."] if ambiguous else []),
        ],
    )
    return resp.model_dump(by_alias=True)


def validate_diagram(diagram_dict: dict[str, Any]) -> dict[str, Any]:
    """Validate a canonical diagram dict and report errors, warnings, and uncalibrated params."""
    errors: list[str] = []
    warnings: list[str] = []
    missing_calibration: list[str] = []

    try:
        diagram = CanonicalDiagram(**diagram_dict)
    except Exception as exc:
        return {
            "valid": False,
            "errors": [f"Schema validation error: {exc}"],
            "warnings": [],
            "missing_calibration": [],
        }

    if diagram.system_type == "unknown":
        errors.append("System type is 'unknown'. Please assign a supported physics system before simulating.")

    if not diagram.objects and diagram.system_type != "unknown":
        warnings.append("No semantic objects attached; simulation will use default geometry for the selected system.")

    for key, src in diagram.parameter_sources.items():
        if src in ("default", "estimated"):
            missing_calibration.append(key)

    if missing_calibration:
        warnings.append(
            f"Parameters using default/estimated values (uncalibrated): {', '.join(sorted(missing_calibration))}."
        )

    # Sanity-check numeric bounds
    for k, v in diagram.parameters.items():
        if isinstance(v, (int, float)) and not math.isfinite(float(v)):
            errors.append(f"Parameter '{k}' is not a finite number.")
        if k in ("mass", "mass1", "mass2", "length", "length1", "length2", "spring_constant", "pulley_radius") and isinstance(v, (int, float)):
            if float(v) <= 0.0:
                errors.append(f"Parameter '{k}' must be strictly positive (got {v}).")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "missing_calibration": sorted(missing_calibration),
    }


def convert_diagram_to_simulation(diagram_dict: dict[str, Any]) -> dict[str, Any]:
    """Convert a canonical diagram dict or RecognizeResponse dict into a SimulationConfig dict."""
    sys_type = str(diagram_dict.get("system_type", "unknown"))
    if sys_type == "unknown":
        raise ValueError("Cannot convert an 'unknown' diagram to a simulation configuration.")

    params = dict(diagram_dict.get("parameters") or {})
    solver_raw = diagram_dict.get("solver")
    if isinstance(solver_raw, dict):
        solver = SolverConfig(**solver_raw)
    else:
        default_method = "velocity_verlet" if sys_type in ("orbital", "spring_mass") else "rk4"
        default_dt = 0.001 if sys_type == "double_pendulum" else 0.002
        solver = SolverConfig(method=default_method, time_step=default_dt)

    name = diagram_dict.get("name") or f"Scanned {sys_type.replace('_', ' ').title()}"
    return {
        "system_type": sys_type,
        "parameters": params,
        "solver": solver.model_dump(),
        "name": name,
    }
