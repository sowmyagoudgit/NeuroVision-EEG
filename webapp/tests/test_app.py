"""End-to-end tests: registration -> pending -> admin approval -> login -> dashboard -> prediction -> history,
plus authorization / validation checks. Run from webapp/:  python -m pytest -q tests"""
import io
import os
import re
import sqlite3
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app import create_app  # noqa: E402
from predictor import ROOT, EEGPredictor  # noqa: E402

PWD = "Strong@Pass1"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "test.db"
    return create_app({"DATABASE": str(db), "SECRET_KEY": "test-secret", "TESTING": True})


def token(client, path="/"):
    html = client.get(path).get_data(as_text=True)
    return re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)


def post(client, path, data=None, **kw):
    data = dict(data or {})
    data["csrf_token"] = token(client)
    return client.post(path, data=data, **kw)


def db_row(app, sql, args=()):
    con = sqlite3.connect(app.config["DATABASE"]); con.row_factory = sqlite3.Row
    r = con.execute(sql, args).fetchone(); con.close()
    return r


def register(client, name, email, pwd=PWD, extra=None):
    d = {"name": name, "email": email, "password": pwd, "confirm_password": pwd}
    d.update(extra or {})
    return post(client, "/register", d)


def login_user(client, email, pwd=PWD):
    return post(client, "/login", {"email": email, "password": pwd})


def login_admin(client, pwd="Admin@123"):
    return post(client, "/admin/login", {"username": "admin", "password": pwd})


def logout(client):
    return post(client, "/logout")


# ---------------------------------------------------------------------------------------------
def test_default_admin_seeded_with_hash(app):
    r = db_row(app, "SELECT * FROM users WHERE username='admin'")
    assert r["role"] == "admin" and r["status"] == "APPROVED"
    assert r["password_hash"] != "Admin@123" and r["password_hash"].startswith(("scrypt:", "pbkdf2:"))


def test_public_pages_and_navbar(app):
    c = app.test_client()
    for path in ("/", "/about", "/login", "/admin/login", "/register"):
        assert c.get(path).status_code == 200
    html = c.get("/").get_data(as_text=True)
    for link in ("Home", "About", "User Login", "Admin Login", "Register"):
        assert link in html


@pytest.mark.parametrize("path", ["/dashboard", "/predict", "/history", "/profile", "/result/1",
                                  "/download/example-trial.csv"])
def test_user_pages_require_login(app, path):
    r = app.test_client().get(path)
    assert r.status_code == 302 and "/login" in r.headers["Location"]


@pytest.mark.parametrize("path", ["/admin", "/admin/users", "/admin/records", "/admin/activity"])
def test_admin_pages_require_admin_login(app, path):
    r = app.test_client().get(path)
    assert r.status_code == 302 and "/admin/login" in r.headers["Location"]


def test_api_requires_auth(app):
    c = app.test_client()
    assert c.get("/api/history").status_code == 401
    assert c.post("/api/predict", json={"trial": [1]}).status_code == 400   # CSRF rejected before anything else


def test_post_without_csrf_rejected(app):
    r = app.test_client().post("/register", data={"name": "X Y", "email": "x@y.com", "password": PWD, "confirm_password": PWD})
    assert r.status_code == 400


def test_registration_validation(app):
    c = app.test_client()
    assert register(c, "A", "bad-email", "weak").status_code == 400
    assert register(c, "Valid Name", "v@example.com", "nouppercase1!").status_code == 400
    assert db_row(app, "SELECT COUNT(*) n FROM users WHERE email='v@example.com'")["n"] == 0


def test_full_workflow(app):
    alice, bob = app.test_client(), app.test_client()
    # 1. registration -> PENDING (role cannot be injected)
    r = register(alice, "Alice Smith", "alice@example.com", extra={"role": "admin", "status": "APPROVED"})
    assert r.status_code == 200 and "PENDING" in r.get_data(as_text=True)
    u = db_row(app, "SELECT * FROM users WHERE email='alice@example.com'")
    assert u["role"] == "user" and u["status"] == "PENDING"
    assert register(alice, "Alice Again", "alice@example.com").status_code == 400      # duplicate email

    # 2. pending user cannot log in or reach protected pages
    r = login_user(alice, "alice@example.com")
    assert r.status_code == 403 and "pending" in r.get_data(as_text=True).lower()
    assert alice.get("/dashboard").status_code == 302

    # 3. admin login (wrong then right) and approval
    admin = app.test_client()
    assert login_admin(admin, "wrong").status_code == 401
    r = login_admin(admin)
    assert r.status_code == 302 and r.headers["Location"].endswith("/admin")
    assert "alice@example.com" in admin.get("/admin").get_data(as_text=True)
    assert post(admin, f"/admin/users/{u['id']}/approve").status_code == 302
    assert db_row(app, "SELECT status FROM users WHERE id=?", (u["id"],))["status"] == "APPROVED"

    # 4. user login -> dashboard
    r = login_user(alice, "alice@example.com")
    assert r.status_code == 302 and r.headers["Location"].endswith("/dashboard")
    html = alice.get("/dashboard").get_data(as_text=True)
    assert "Welcome, Alice Smith" in html and "CNN-LSTM" in html

    # 5. user cannot access admin area or admin APIs
    assert alice.get("/admin").status_code == 403
    assert post(alice, f"/admin/users/{u['id']}/approve").status_code == 403

    # 6. core functionality: classify held-out sample trial; must equal direct model output
    r = post(alice, "/predict", {"mode": "sample", "sample_index": "3"})
    assert r.status_code == 302
    pred_id = int(r.headers["Location"].rstrip("/").split("/")[-1])
    rec = db_row(app, "SELECT * FROM predictions WHERE id=?", (pred_id,))
    pr = EEGPredictor(); samples, X = pr.samples()
    direct = pr.predict(X[3])
    assert rec["predicted"] == direct["category"] and abs(rec["confidence"] - direct["confidence"]) < 1e-6
    assert rec["true_label"] == samples[3]["true_label"]
    html = alice.get(f"/result/{pred_id}").get_data(as_text=True)
    assert direct["category"] in html and "probChart" in html

    # 7. upload CSV (the project's example trial) and NPY; invalid inputs rejected
    csv_bytes = open(os.path.join(ROOT, "data", "processed", "new_trial_example.csv"), "rb").read()
    r = post(alice, "/predict", {"mode": "upload", "eeg_file": (io.BytesIO(csv_bytes), "trial.csv")},
             content_type="multipart/form-data")
    assert r.status_code == 302
    buf = io.BytesIO(); np.save(buf, X[0]); buf.seek(0)
    assert post(alice, "/predict", {"mode": "upload", "eeg_file": (buf, "t.npy")},
                content_type="multipart/form-data").status_code == 302
    assert post(alice, "/predict", {"mode": "upload", "eeg_file": (io.BytesIO(b"1,2,3\n4,5,6"), "bad.csv")},
                content_type="multipart/form-data").status_code == 400
    assert post(alice, "/predict", {"mode": "upload", "eeg_file": (io.BytesIO(b"x"), "evil.exe")},
                content_type="multipart/form-data").status_code == 400
    assert post(alice, "/predict", {"mode": "sample", "sample_index": "999"}).status_code == 400

    # 8. history: own records only
    hist = alice.get("/api/history").get_json()
    assert len(hist) == 3 and all(h["user_id"] == u["id"] for h in hist)
    assert "Sample trial #3" in alice.get("/history").get_data(as_text=True)

    # 9. JSON API prediction (with CSRF header)
    r = alice.post("/api/predict", json={"trial": X[1].tolist()}, headers={"X-CSRFToken": token(alice)})
    assert r.status_code == 200 and r.get_json()["category"] == pr.predict(X[1])["category"]
    assert alice.post("/api/predict", json={"trial": [[1, 2]]}, headers={"X-CSRFToken": token(alice)}).status_code == 400

    # 10. a second user cannot see Alice's records
    register(bob, "Bob Jones", "bob@example.com")
    bob_id = db_row(app, "SELECT id FROM users WHERE email='bob@example.com'")["id"]
    post(admin, f"/admin/users/{bob_id}/approve")
    assert login_user(bob, "bob@example.com").status_code == 302
    assert bob.get(f"/result/{pred_id}").status_code == 404
    assert bob.get("/api/history").get_json() == []

    # 11. admin sees all records and activity
    rec_html = admin.get("/admin/records").get_data(as_text=True)
    assert "alice@example.com" in rec_html and admin.get(f"/result/{pred_id}").status_code == 200
    assert len(admin.get("/api/history").get_json()) == 4
    act = admin.get("/admin/activity").get_data(as_text=True)
    for a in ("REGISTER", "LOGIN_BLOCKED", "ADMIN_APPROVE", "LOGIN", "PREDICTION", "LOGIN_FAILED"):
        assert a in act

    # 12. profile update + password change
    assert post(alice, "/profile", {"action": "update_name", "name": "Alice B Smith"}).status_code == 302
    assert db_row(app, "SELECT name FROM users WHERE id=?", (u["id"],))["name"] == "Alice B Smith"
    post(alice, "/profile", {"action": "change_password", "current_password": PWD,
                             "new_password": "Newer@Pass2", "confirm_password": "Newer@Pass2"})
    logout(alice)
    assert alice.get("/dashboard").status_code == 302
    assert login_user(alice, "alice@example.com").status_code == 401
    assert login_user(alice, "alice@example.com", "Newer@Pass2").status_code == 302

    # 13. rejecting a logged-in user ends their session and blocks login
    post(admin, f"/admin/users/{u['id']}/reject")
    assert alice.get("/dashboard").status_code == 302
    r = login_user(alice, "alice@example.com", "Newer@Pass2")
    assert r.status_code == 403 and "rejected" in r.get_data(as_text=True).lower()

    # 14. admin deletes Bob -> his records go too
    post(admin, f"/admin/users/{bob_id}/delete")
    assert db_row(app, "SELECT COUNT(*) n FROM users WHERE id=?", (bob_id,))["n"] == 0


def test_roles_are_separated(app):
    c = app.test_client()
    # admin account cannot use the user login form; users cannot use admin login
    assert login_user(c, "admin", "Admin@123").status_code == 401
    register(c, "Carol White", "carol@example.com")
    assert post(c, "/admin/login", {"username": "carol@example.com", "password": PWD}).status_code == 401
    # admin is redirected away from user-only pages
    login_admin(c)
    assert c.get("/dashboard").headers["Location"].endswith("/admin")
    assert c.get("/predict").status_code == 302


def test_logout_requires_post(app):
    assert app.test_client().get("/logout").status_code == 405


def test_bruteforce_lockout(app):
    c = app.test_client()
    register(c, "Dan Brown", "dan@example.com")
    for _ in range(5):
        login_user(c, "dan@example.com", "Wrong@Pass9")
    assert login_user(c, "dan@example.com", PWD).status_code == 429


def test_security_headers(app):
    r = app.test_client().get("/")
    assert r.headers["X-Frame-Options"] == "DENY" and "Content-Security-Policy" in r.headers
    assert app.config["SESSION_COOKIE_HTTPONLY"] and app.config["SESSION_COOKIE_SAMESITE"] == "Lax"
