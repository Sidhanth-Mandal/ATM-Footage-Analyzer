"""Password reset requests (investigator -> admin approve/reject) and user language preferences."""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from atmcctv.api.main import app
    with TestClient(app) as c:
        yield c


def _mkuser(name: str, role: str):
    from sqlmodel import select
    from atmcctv.api.auth import hash_password
    from atmcctv.db.models import User
    from atmcctv.db.session import init_db, write_session
    init_db()
    with write_session() as s:
        u = s.exec(select(User).where(User.username == name)).first()
        if not u:
            s.add(User(username=name, password_hash=hash_password("password-123456"), role=role))
        else:
            u.password_hash = hash_password("password-123456")
            u.failed_logins = 0
            u.locked_until = None


def _login(client: TestClient, name: str, password: str = "password-123456"):
    return client.post("/api/auth/login", json={"username": name, "password": password})


def test_language_preference_for_both_roles(client: TestClient):
    _mkuser("pref_inv", "investigator")
    _mkuser("pref_adm", "admin")

    for name, lang in (("pref_inv", "hi"), ("pref_adm", "raj")):
        tok = _login(client, name).json()["access_token"]
        h = {"Authorization": f"Bearer {tok}"}
        assert client.get("/api/auth/me", headers=h).json()["language"] == "en"
        r = client.patch("/api/auth/preferences", json={"language": lang}, headers=h)
        assert r.status_code == 200, r.text
        assert r.json()["language"] == lang
        assert client.get("/api/auth/me", headers=h).json()["language"] == lang


def test_password_reset_approve_and_reject_flow(client: TestClient):
    _mkuser("rst_inv1", "investigator")
    _mkuser("rst_inv2", "investigator")
    _mkuser("rst_adm", "admin")
    _mkuser("rst_view", "viewer")

    h_inv1 = {"Authorization": f"Bearer {_login(client, 'rst_inv1').json()['access_token']}"}
    h_inv2 = {"Authorization": f"Bearer {_login(client, 'rst_inv2').json()['access_token']}"}
    h_adm = {"Authorization": f"Bearer {_login(client, 'rst_adm').json()['access_token']}"}
    h_view = {"Authorization": f"Bearer {_login(client, 'rst_view').json()['access_token']}"}

    # Viewer cannot submit investigator write route
    r_v = client.post("/api/auth/password-reset-requests", json={"new_password": "new-password-123"}, headers=h_view)
    assert r_v.status_code == 403

    # Investigator cannot list all admin requests
    assert client.get("/api/admin/password-reset-requests", headers=h_inv1).status_code == 403

    # Investigator 1 submits a reset request
    r1 = client.post("/api/auth/password-reset-requests",
                     json={"new_password": "new-password-inv1", "reason": "Periodic rotation"},
                     headers=h_inv1)
    assert r1.status_code == 200, r1.text
    req1_id = r1.json()["id"]
    assert r1.json()["status"] == "pending"

    # Duplicate pending request blocked
    r_dup = client.post("/api/auth/password-reset-requests",
                        json={"new_password": "another-password-123"},
                        headers=h_inv1)
    assert r_dup.status_code == 409

    # Investigator 2 submits a reset request
    r2 = client.post("/api/auth/password-reset-requests",
                     json={"new_password": "new-password-inv2", "reason": "Forgot old password"},
                     headers=h_inv2)
    assert r2.status_code == 200, r2.text
    req2_id = r2.json()["id"]

    # Admin lists pending requests
    pending = client.get("/api/admin/password-reset-requests?status=pending", headers=h_adm).json()
    ids = {x["id"] for x in pending}
    assert req1_id in ids and req2_id in ids

    # Admin approves req1
    app_r = client.post(f"/api/admin/password-reset-requests/{req1_id}/approve",
                        json={"admin_note": "Verified with officer"},
                        headers=h_adm)
    assert app_r.status_code == 200, app_r.text
    assert app_r.json()["status"] == "approved"
    assert app_r.json()["admin_note"] == "Verified with officer"

    # Old password no longer works for inv1; new password works
    assert _login(client, "rst_inv1", "password-123456").status_code == 401
    assert _login(client, "rst_inv1", "new-password-inv1").status_code == 200

    # Admin rejects req2
    rej_r = client.post(f"/api/admin/password-reset-requests/{req2_id}/reject",
                        json={"admin_note": "Call control room first"},
                        headers=h_adm)
    assert rej_r.status_code == 200, rej_r.text
    assert rej_r.json()["status"] == "rejected"

    # Old password still works for inv2; new password does not
    assert _login(client, "rst_inv2", "new-password-inv2").status_code == 401
    assert _login(client, "rst_inv2", "password-123456").status_code == 200

    # Investigator can view their own request history
    mine = client.get("/api/auth/password-reset-requests/mine", headers=h_inv2).json()
    assert mine[0]["id"] == req2_id
    assert mine[0]["status"] == "rejected"
    assert mine[0]["admin_note"] == "Call control room first"
