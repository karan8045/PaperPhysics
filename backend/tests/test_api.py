"""FastAPI Integration Tests covering REST, WebSocket, SQLite CRUD, and Exports."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "drawings"


def test_health_and_systems():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert len(body["available_systems"]) == 8
        assert len(body["available_solvers"]) == 5

        s = client.get("/api/systems")
        assert s.status_code == 200
        assert len(s.json()["systems"]) == 8


def test_full_end_to_end_pendulum_workflow():
    with TestClient(app) as client:
        # 1. Upload & scan-and-recognize real pendulum drawing
        img = (EXAMPLES_DIR / "simple_pendulum.png").read_bytes()
        sr = client.post(
            "/api/scan-and-recognize",
            files={"file": ("simple_pendulum.png", img, "image/png")},
        )
        assert sr.status_code == 200
        data = sr.json()
        assert data["recognition"]["system_type"] == "simple_pendulum"
        assert data["recognition"]["is_rejected"] is False

        # 2. Generate equations & derivation
        eq = client.post(
            "/api/equations/derive",
            json={"system_type": "simple_pendulum", "parameters": {"length": 1.2, "mass": 1.5}, "level": "undergraduate"},
        )
        assert eq.status_code == 200
        assert len(eq.json()["steps"]) >= 4

        # 3. Create & run simulation
        sim = client.post(
            "/api/simulation/run",
            json={
                "system_type": "simple_pendulum",
                "parameters": {"mass": 1.5, "length": 1.2, "gravity": 9.81, "initial_angle_deg": 25.0},
                "solver": {"method": "rk4", "time_step": 0.002},
                "duration": 5.0,
                "sample_rate": 30.0,
            },
        )
        assert sim.status_code == 200
        sim_body = sim.json()
        assert len(sim_body["samples"]) > 100
        assert sim_body["diagnostics"]["max_relative_energy_drift"] < 1e-4

        # 4. Save, list, update, delete experiment in SQLite
        created = client.post(
            "/api/experiments",
            json={
                "title": "Integration Test Pendulum",
                "system_type": "simple_pendulum",
                "parameters": {"mass": 1.5, "length": 1.2},
                "tags": ["test"],
            },
        )
        assert created.status_code == 201
        exp_id = created.json()["id"]

        listed = client.get("/api/experiments")
        assert any(e["id"] == exp_id for e in listed.json()["experiments"])

        updated = client.put(f"/api/experiments/{exp_id}", json={"title": "Renamed Pendulum"})
        assert updated.status_code == 200
        assert updated.json()["title"] == "Renamed Pendulum"

        # 5. Export CSV, JSON, PDF
        exp_payload = {
            "title": "Integration Test Pendulum",
            "system_type": "simple_pendulum",
            "parameters": {"mass": 1.5, "length": 1.2},
            "samples": sim_body["samples"][:20],
            "summary": sim_body["summary"],
            "diagnostics": sim_body["diagnostics"],
            "equations": eq.json().get("equations", []),
        }
        csv_r = client.post("/api/export/csv", json=exp_payload)
        assert csv_r.status_code == 200 and b"total_energy" in csv_r.content

        json_r = client.post("/api/export/json", json=exp_payload)
        assert json_r.status_code == 200 and b"schema_version" in json_r.content

        pdf_r = client.post("/api/export/report", json=exp_payload)
        assert pdf_r.status_code == 200 and pdf_r.content.startswith(b"%PDF")

        deleted = client.delete(f"/api/experiments/{exp_id}")
        assert deleted.status_code == 200


def test_websocket_and_error_guards():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/simulation/ws-test-1") as ws:
            ws.send_json({"action": "create", "system_type": "spring_mass", "parameters": {"mass": 1.0, "spring_constant": 16.0}})
            msg = ws.receive_json()
            assert msg["type"] == "created"
            ws.send_json({"action": "step", "dt": 0.01})
            frame = ws.receive_json()
            assert frame["type"] == "frame"
            assert frame["t"] > 0.0
            ws.send_json({"action": "reset"})
            rst = ws.receive_json()
            assert rst["type"] == "reset" and rst["t"] == 0.0

        # Invalid simulation params return 400
        bad = client.post("/api/simulation/run", json={"system_type": "simple_pendulum", "parameters": {"mass": -1.0}})
        assert bad.status_code == 400

        # Oversized upload rejected with 413
        big = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (11 * 1024 * 1024))
        oversized = client.post("/api/scan", files={"file": ("big.png", big, "image/png")})
        assert oversized.status_code == 413

        # Malformed example path rejected
        trav = client.get("/api/examples/..secret.png")
        assert trav.status_code in (400, 404)
