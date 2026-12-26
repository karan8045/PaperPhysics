"""Test 9 (Recognition) plus CV, Mathematics, Safe Parser, and Tutor tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.mathematics import ask_tutor, derive_system, generate_equations, safe_eval
from app.recognition import convert_diagram_to_simulation, recognize_diagram, validate_diagram
from app.vision import scan_image

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "drawings"


@pytest.mark.parametrize(
    "filename,expected_system",
    [
        ("simple_pendulum.png", "simple_pendulum"),
        ("simple_pendulum_rotated.png", "simple_pendulum"),
        ("simple_pendulum_noisy.png", "simple_pendulum"),
        ("double_pendulum.png", "double_pendulum"),
        ("spring_mass.png", "spring_mass"),
        ("inclined_plane.png", "inclined_plane"),
        ("projectile.png", "projectile"),
        ("pulley.png", "pulley"),
        ("collision.png", "collision"),
    ],
)
def test_9_recognition_examples(filename: str, expected_system: str):
    path = EXAMPLES_DIR / filename
    assert path.exists(), f"Missing example drawing: {path}"
    scan = scan_image(path.read_bytes())
    rec = recognize_diagram(scan["primitives"], scan["corrected_size"], is_blank=scan["is_blank"])
    assert rec["is_rejected"] is False
    assert rec["system_type"] == expected_system
    assert rec["confidence"] >= 0.5
    assert rec["calibration_required"] is True

    # Ensure conversion produces a valid simulation config
    val = validate_diagram(rec)
    assert val["valid"] is True
    conv = convert_diagram_to_simulation(rec)
    assert conv["system_type"] == expected_system


def test_9_blank_and_unrelated_rejected():
    blank_scan = scan_image((EXAMPLES_DIR / "blank_paper.png").read_bytes())
    blank_rec = recognize_diagram(blank_scan["primitives"], blank_scan["corrected_size"], is_blank=blank_scan["is_blank"])
    assert blank_rec["is_rejected"] is True
    assert blank_rec["confidence"] == 0.0

    rand_scan = scan_image((EXAMPLES_DIR / "unrelated_random.png").read_bytes())
    rand_rec = recognize_diagram(rand_scan["primitives"], rand_scan["corrected_size"], is_blank=rand_scan["is_blank"])
    assert rand_rec["is_rejected"] is True


@pytest.mark.parametrize(
    "sys_type",
    [
        "simple_pendulum",
        "double_pendulum",
        "spring_mass",
        "projectile",
        "inclined_plane",
        "pulley",
        "collision",
        "orbital",
    ],
)
@pytest.mark.parametrize("level", ["beginner", "undergraduate", "advanced"])
def test_derivations_all_systems_and_levels(sys_type: str, level: str):
    eqs = generate_equations(sys_type, {}, level=level)
    deriv = derive_system(sys_type, {}, level=level)
    assert len(eqs["equations"]) >= 2
    assert len(deriv["steps"]) >= 2
    assert "dimensional_check" in deriv
    assert deriv["dimensional_check"]["verified"] is True


def test_safe_parser_blocks_unsafe_input():
    assert abs(safe_eval("sin(pi/6) + sqrt(9)", {}) - 3.5) < 1e-9
    for payload in [
        "__import__('os').system('echo pwned')",
        "open('/etc/passwd').read()",
        "exec('x=1')",
        "(1).__class__.__mro__",
        "2**10000",
    ]:
        with pytest.raises(ValueError):
            safe_eval(payload, {})


def test_tutor_grounded_response():
    ans = ask_tutor(
        system_type="simple_pendulum",
        parameters={"mass": 2.0, "length": 1.0, "gravity": 9.81, "damping": 0.1},
        question="Why does mass not affect the ideal pendulum period?",
    )
    assert isinstance(ans["answer"], str) and len(ans["answer"]) > 30
    assert ans["source"] in ("deterministic", "ollama")
