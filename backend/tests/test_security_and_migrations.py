"""Tests for Security Hardening, Production Guard, Rate Limiting, Password Change, and Alembic Migrations."""
import os
import subprocess
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, validate_production_security
from app.seed_admin import validate_admin_credentials


def test_production_startup_refuses_weak_or_placeholder_secret():
    with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
        s = Settings(ENVIRONMENT="production", JWT_SECRET_KEY="short")
        validate_production_security(s)

    with pytest.raises(ValueError, match="forbidden placeholder"):
        s = Settings(
            ENVIRONMENT="production",
            JWT_SECRET_KEY="replace_with_a_secure_random_jwt_secret_in_production",
        )
        validate_production_security(s)

    # Strong production key passes
    s_ok = Settings(
        ENVIRONMENT="production",
        JWT_SECRET_KEY="9f8e7d6c5b4a39281716151413121110aabbccddeeff00112233445566778899",
    )
    validate_production_security(s_ok)


def test_admin_seed_rejects_weak_password():
    with pytest.raises(ValueError):
        validate_admin_credentials("admin@ecocycle.local", "weak")
    with pytest.raises(ValueError):
        validate_admin_credentials("not-an-email", "StrongPass123!")
    email, pw = validate_admin_credentials("Admin@EcoCycle.local", "StrongAdmin!2026")
    assert email == "admin@ecocycle.local"
    assert pw == "StrongAdmin!2026"


def test_login_rate_limiting_returns_429(client: TestClient, normal_user):
    for i in range(5):
        r = client.post(
            "/api/auth/login",
            json={"email": normal_user["user"].email, "password": "WrongPassword!"},
        )
        assert r.status_code == 401, f"Attempt {i+1} unexpectedly returned {r.status_code}"

    # 6th attempt within 1 minute triggers rate limit
    r_limited = client.post(
        "/api/auth/login",
        json={"email": normal_user["user"].email, "password": "WrongPassword!"},
    )
    assert r_limited.status_code == 429


def test_change_password_flow(client: TestClient, normal_user):
    r_bad = client.post(
        "/api/auth/change-password",
        json={"current_password": "WrongPassword!", "new_password": "NewStrongPassword!1"},
        headers=normal_user["headers"],
    )
    assert r_bad.status_code == 400

    r_ok = client.post(
        "/api/auth/change-password",
        json={"current_password": "Password123!", "new_password": "NewStrongPassword!1"},
        headers=normal_user["headers"],
    )
    assert r_ok.status_code == 200

    r_login = client.post(
        "/api/auth/login",
        json={"email": normal_user["user"].email, "password": "NewStrongPassword!1"},
    )
    assert r_login.status_code == 200


def test_security_headers_and_health_endpoint(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert "model_loaded" in body
    assert "model_version" in body
    assert "provider" in body
    assert "provider_available" in body
    assert "configured_model" in body
    assert "taxonomy_classes" in body
    assert body["kb_items"] >= 300
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("x-frame-options") == "DENY"


def test_alembic_upgrade_head_and_downgrade(tmp_path: Path):
    backend_dir = Path(__file__).resolve().parent.parent
    db_file = tmp_path / "alembic_test.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file}"
    env["ENVIRONMENT"] = "test"

    alembic_cmd = [sys.executable, "-m", "alembic"]
    up = subprocess.run([*alembic_cmd, "upgrade", "head"], cwd=backend_dir, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert up.returncode == 0, f"alembic upgrade failed: {up.stderr}\n{up.stdout}"

    down = subprocess.run([*alembic_cmd, "downgrade", "-1"], cwd=backend_dir, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert down.returncode == 0, f"alembic downgrade failed: {down.stderr}\n{down.stdout}"

    up2 = subprocess.run([*alembic_cmd, "upgrade", "head"], cwd=backend_dir, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert up2.returncode == 0, f"alembic re-upgrade failed: {up2.stderr}\n{up2.stdout}"
