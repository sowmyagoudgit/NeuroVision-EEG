"""NeuroVision EEG — Flask web app serving the project's best saved EEG classifier (CNN-LSTM)."""
import json
import os
import re
import secrets
from collections import Counter
from datetime import timedelta
from functools import wraps

from flask import (Flask, abort, flash, g, jsonify, redirect, render_template, request,
                   send_file, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from db import close_db, get_db, init_db, log_activity, now
from predictor import ROOT, EEGPredictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_CSV = os.path.join(ROOT, "data", "processed", "new_trial_example.csv")
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z .'-]{1,79}$")
MAX_FAILED, LOCK_MINUTES = 5, 15


def _secret_key(instance_dir):
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = os.path.join(instance_dir, "secret_key")
    if not os.path.exists(path):
        os.makedirs(instance_dir, exist_ok=True)
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
        os.chmod(path, 0o600)
    return open(path).read().strip()


def password_problems(pwd):
    rules = [(len(pwd) >= 8, "at least 8 characters"), (re.search(r"[A-Z]", pwd), "an uppercase letter"),
             (re.search(r"[a-z]", pwd), "a lowercase letter"), (re.search(r"\d", pwd), "a digit"),
             (re.search(r"[^A-Za-z0-9]", pwd), "a special character"), (len(pwd) <= 128, "at most 128 characters")]
    return [msg for ok, msg in rules if not ok]


def create_app(test_config=None):
    app = Flask(__name__, instance_path=os.path.join(BASE_DIR, "instance"))
    app.config.update(
        DATABASE=os.path.join(app.instance_path, "neurovision.db"),
        MAX_CONTENT_LENGTH=2 * 1024 * 1024,                 # 2 MB upload limit
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "0") == "1",
        PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
    )
    if test_config:
        app.config.update(test_config)
    app.secret_key = app.config.get("SECRET_KEY") or _secret_key(app.instance_path)
    init_db(app.config["DATABASE"])
    app.teardown_appcontext(close_db)
    predictor = EEGPredictor()

    # ------------------------------------------------------------------ helpers
    def client_ip():
        return request.headers.get("X-Forwarded-For", request.remote_addr or "")[:64]

    def wants_json():
        return request.path.startswith("/api/")

    def csrf_token():
        if "_csrf" not in session:
            session["_csrf"] = secrets.token_urlsafe(32)
        return session["_csrf"]

    def start_session(user):
        session.clear()                                      # prevents session fixation
        session.permanent = True
        session["uid"] = user["id"]
        session["role"] = user["role"]
        csrf_token()
        db = get_db()
        db.execute("UPDATE users SET last_login=? WHERE id=?", (now(), user["id"]))
        db.commit()

    def too_many_failures(identifier):
        row = get_db().execute(
            "SELECT COUNT(*) c FROM activity_logs WHERE action='LOGIN_FAILED' AND details=? "
            "AND created_at >= datetime('now', ?)", (identifier, f"-{LOCK_MINUTES} minutes")).fetchone()
        return row["c"] >= MAX_FAILED

    @app.context_processor
    def inject():
        return {"csrf_token": csrf_token, "current_user": g.get("user")}

    # ------------------------------------------------------------------ request hooks
    @app.before_request
    def load_user_and_check_csrf():
        g.user = None
        uid = session.get("uid")
        if uid:
            user = get_db().execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
            # user deleted, rejected or set back to pending after login -> drop the session
            if user is None or user["status"] != "APPROVED":
                session.clear()
            else:
                g.user = user
        if request.method == "POST":
            sent = request.form.get("csrf_token") or request.headers.get("X-CSRFToken")
            if not sent or not secrets.compare_digest(sent, session.get("_csrf", "")):
                abort(400, description="Invalid or missing CSRF token. Reload the page and try again.")

    @app.after_request
    def security_headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; "
            "img-src 'self' data:; form-action 'self'; frame-ancestors 'none'; base-uri 'self'")
        if g.get("user"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    # ------------------------------------------------------------------ access control
    def user_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if g.user is None:
                if wants_json():
                    return jsonify(error="authentication required"), 401
                flash("Please log in to continue.", "warning")
                return redirect(url_for("login", next=request.path))
            if g.user["role"] != "user":
                if wants_json():
                    return jsonify(error="forbidden"), 403
                return redirect(url_for("admin_dashboard"))
            return view(*a, **kw)
        return wrapped

    def admin_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if g.user is None:
                if wants_json():
                    return jsonify(error="authentication required"), 401
                flash("Administrator login required.", "warning")
                return redirect(url_for("admin_login"))
            if g.user["role"] != "admin":
                if wants_json():
                    return jsonify(error="forbidden"), 403
                abort(403)
            return view(*a, **kw)
        return wrapped

    # ------------------------------------------------------------------ public pages
    @app.route("/")
    def home():
        ev = predictor.evaluation()
        return render_template("home.html", best=ev["best_model"], metrics=ev["classifiers"][ev["best_model"]],
                               classes=predictor.class_names)

    @app.route("/about")
    def about():
        ev = predictor.evaluation()
        return render_template("about.html", ev=ev, meta=predictor.meta)

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if g.user:
            return redirect(url_for("dashboard"))
        form = {"name": "", "email": ""}
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            pwd, pwd2 = request.form.get("password", ""), request.form.get("confirm_password", "")
            form = {"name": name, "email": email}
            errors = []
            if not NAME_RE.match(name):
                errors.append("Name must be 2–80 characters (letters, spaces, . ' -).")
            if len(email) > 120 or not EMAIL_RE.match(email):
                errors.append("Enter a valid email address.")
            probs = password_problems(pwd)
            if probs:
                errors.append("Password needs " + ", ".join(probs) + ".")
            if pwd != pwd2:
                errors.append("Passwords do not match.")
            db = get_db()
            if not errors and db.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
                errors.append("An account with this email already exists.")
            if errors:
                for e in errors:
                    flash(e, "danger")
                return render_template("register.html", form=form), 400
            # role and status are fixed server-side: public registration can never create an admin
            cur = db.execute("INSERT INTO users (name, email, password_hash, role, status, created_at) "
                             "VALUES (?, ?, ?, 'user', 'PENDING', ?)", (name, email, generate_password_hash(pwd), now()))
            db.commit()
            log_activity(cur.lastrowid, email, "REGISTER", "status=PENDING", client_ip())
            return render_template("pending.html", name=name, just_registered=True)
        return render_template("register.html", form=form)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if g.user:
            return redirect(url_for("dashboard"))
        email = ""
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            pwd = request.form.get("password", "")
            if too_many_failures(email):
                flash(f"Too many failed attempts. Try again in {LOCK_MINUTES} minutes.", "danger")
                return render_template("login.html", email=email), 429
            user = get_db().execute("SELECT * FROM users WHERE email=? AND role='user'", (email,)).fetchone()
            if user is None or not check_password_hash(user["password_hash"], pwd):
                log_activity(user["id"] if user else None, email or "-", "LOGIN_FAILED", email, client_ip())
                flash("Invalid email or password.", "danger")
                return render_template("login.html", email=email), 401
            if user["status"] == "PENDING":
                log_activity(user["id"], email, "LOGIN_BLOCKED", "pending approval", client_ip())
                return render_template("pending.html", name=user["name"], just_registered=False), 403
            if user["status"] == "REJECTED":
                log_activity(user["id"], email, "LOGIN_BLOCKED", "rejected account", client_ip())
                flash("Your registration was rejected by the administrator. You cannot log in.", "danger")
                return render_template("login.html", email=email), 403
            start_session(user)
            log_activity(user["id"], email, "LOGIN", None, client_ip())
            nxt = request.args.get("next", "")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("dashboard"))
        return render_template("login.html", email=email)

    @app.route("/admin/login", methods=["GET", "POST"])
    def admin_login():
        if g.user and g.user["role"] == "admin":
            return redirect(url_for("admin_dashboard"))
        username = ""
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            pwd = request.form.get("password", "")
            ident = f"admin:{username}"
            if too_many_failures(ident):
                flash(f"Too many failed attempts. Try again in {LOCK_MINUTES} minutes.", "danger")
                return render_template("admin_login.html", username=username), 429
            user = get_db().execute("SELECT * FROM users WHERE username=? AND role='admin'", (username,)).fetchone()
            if user is None or not check_password_hash(user["password_hash"], pwd):
                log_activity(None, username or "-", "LOGIN_FAILED", ident, client_ip())
                flash("Invalid administrator credentials.", "danger")
                return render_template("admin_login.html", username=username), 401
            start_session(user)
            log_activity(user["id"], username, "ADMIN_LOGIN", None, client_ip())
            return redirect(url_for("admin_dashboard"))
        return render_template("admin_login.html", username=username)

    @app.route("/logout", methods=["POST"])
    def logout():
        if g.user:
            log_activity(g.user["id"], g.user["email"] or g.user["username"], "LOGOUT", None, client_ip())
        session.clear()
        flash("You have been logged out.", "info")
        return redirect(url_for("home"))

    # ------------------------------------------------------------------ user pages
    def user_predictions(uid):
        return get_db().execute("SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC", (uid,)).fetchall()

    @app.route("/dashboard")
    @user_required
    def dashboard():
        preds = user_predictions(g.user["id"])
        labelled = [p for p in preds if p["true_label"]]
        stats = {
            "total": len(preds),
            "avg_conf": sum(p["confidence"] for p in preds) / len(preds) if preds else None,
            "labelled": len(labelled),
            "correct": sum(p["true_label"] == p["predicted"] for p in labelled),
            "top": Counter(p["predicted"] for p in preds).most_common(1)[0][0] if preds else None,
        }
        dist = Counter(p["predicted"] for p in preds)
        per_day = Counter(p["created_at"][:10] for p in preds)
        ev = predictor.evaluation()
        charts = {
            "classes": predictor.class_names,
            "dist": [dist.get(c, 0) for c in predictor.class_names],
            "days": sorted(per_day), "day_counts": [per_day[d] for d in sorted(per_day)],
            "models": list(ev["classifiers"]),
            "model_acc": [round(m["test_accuracy"] * 100, 2) for m in ev["classifiers"].values()],
            "model_f1": [round(m["test_f1_macro"] * 100, 2) for m in ev["classifiers"].values()],
        }
        return render_template("dashboard.html", stats=stats, recent=preds[:5], charts=charts,
                               best=ev["best_model"], best_metrics=ev["classifiers"][ev["best_model"]])

    @app.route("/predict", methods=["GET", "POST"])
    @user_required
    def predict():
        samples, X = predictor.samples()
        if request.method == "POST":
            mode = request.form.get("mode")
            true_label = None
            try:
                if mode == "sample":
                    idx = request.form.get("sample_index", "")
                    if not idx.isdigit() or int(idx) >= len(samples):
                        raise ValueError("Select one of the listed sample trials.")
                    s = samples[int(idx)]
                    trial, true_label = X[int(idx)], s["true_label"]
                    source = f"Sample trial #{s['index']} (subject {s['subject']}, image {s['image']})"
                elif mode == "upload":
                    f = request.files.get("eeg_file")
                    if not f or not f.filename:
                        raise ValueError("Choose a .csv or .npy file to upload.")
                    fname = os.path.basename(f.filename)[:100]
                    trial = predictor.parse_file(fname, f.read())
                    source = f"Upload: {fname}"
                else:
                    raise ValueError("Unknown input mode.")
                res = predictor.predict(trial)
            except ValueError as e:
                flash(str(e), "danger")
                return render_template("predict.html", samples=samples), 400
            db = get_db()
            cur = db.execute(
                "INSERT INTO predictions (user_id, source, true_label, predicted, confidence, probabilities, erp, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (g.user["id"], source, true_label, res["category"], res["confidence"],
                 json.dumps(res["probabilities"]), json.dumps(res["erp"]), now()))
            db.commit()
            log_activity(g.user["id"], g.user["email"], "PREDICTION",
                         f"#{cur.lastrowid}: {res['category']} ({res['confidence']:.1%}) from {source}", client_ip())
            return redirect(url_for("result", pred_id=cur.lastrowid))
        return render_template("predict.html", samples=samples)

    def load_prediction(pred_id):
        p = get_db().execute("SELECT p.*, u.name AS user_name, u.email AS user_email FROM predictions p "
                             "JOIN users u ON u.id = p.user_id WHERE p.id=?", (pred_id,)).fetchone()
        if p is None:
            abort(404)
        if g.user["role"] != "admin" and p["user_id"] != g.user["id"]:
            abort(404)                                       # users cannot see others' records
        return p

    @app.route("/result/<int:pred_id>")
    def result(pred_id):
        if g.user is None:
            return redirect(url_for("login", next=request.path))
        p = load_prediction(pred_id)
        return render_template("result.html", p=p, probs=json.loads(p["probabilities"]),
                               erp=json.loads(p["erp"]) if p["erp"] else None)

    @app.route("/history")
    @user_required
    def history():
        return render_template("history.html", preds=user_predictions(g.user["id"]))

    @app.route("/profile", methods=["GET", "POST"])
    @user_required
    def profile():
        db = get_db()
        if request.method == "POST":
            action = request.form.get("action")
            if action == "update_name":
                name = request.form.get("name", "").strip()
                if not NAME_RE.match(name):
                    flash("Name must be 2–80 characters (letters, spaces, . ' -).", "danger")
                else:
                    db.execute("UPDATE users SET name=? WHERE id=?", (name, g.user["id"])); db.commit()
                    log_activity(g.user["id"], g.user["email"], "PROFILE_UPDATE", "name changed", client_ip())
                    flash("Profile updated.", "success")
            elif action == "change_password":
                cur, new, new2 = (request.form.get(k, "") for k in ("current_password", "new_password", "confirm_password"))
                probs = password_problems(new)
                if not check_password_hash(g.user["password_hash"], cur):
                    flash("Current password is incorrect.", "danger")
                elif probs:
                    flash("New password needs " + ", ".join(probs) + ".", "danger")
                elif new != new2:
                    flash("New passwords do not match.", "danger")
                else:
                    db.execute("UPDATE users SET password_hash=? WHERE id=?", (generate_password_hash(new), g.user["id"]))
                    db.commit()
                    log_activity(g.user["id"], g.user["email"], "PASSWORD_CHANGE", None, client_ip())
                    flash("Password changed.", "success")
            return redirect(url_for("profile"))
        n = db.execute("SELECT COUNT(*) c FROM predictions WHERE user_id=?", (g.user["id"],)).fetchone()["c"]
        acts = db.execute("SELECT * FROM activity_logs WHERE user_id=? ORDER BY id DESC LIMIT 10", (g.user["id"],)).fetchall()
        return render_template("profile.html", n_preds=n, activities=acts)

    @app.route("/download/example-trial.csv")
    @user_required
    def download_example():
        return send_file(EXAMPLE_CSV, as_attachment=True, download_name="example_eeg_trial.csv")

    # ------------------------------------------------------------------ JSON APIs
    @app.route("/api/history")
    def api_history():
        if g.user is None:
            return jsonify(error="authentication required"), 401
        db = get_db()
        if g.user["role"] == "admin":
            rows = db.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
        else:
            rows = db.execute("SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC", (g.user["id"],)).fetchall()
        keys = ("id", "user_id", "source", "true_label", "predicted", "confidence", "created_at")
        return jsonify([{k: r[k] for k in keys} for r in rows])

    @app.route("/api/predict", methods=["POST"])
    @user_required
    def api_predict():
        payload = request.get_json(silent=True) or {}
        try:
            res = predictor.predict(payload.get("trial"))
        except (ValueError, TypeError) as e:
            return jsonify(error=str(e)), 400
        db = get_db()
        cur = db.execute(
            "INSERT INTO predictions (user_id, source, true_label, predicted, confidence, probabilities, erp, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)", (g.user["id"], "API request", None, res["category"], res["confidence"],
                                          json.dumps(res["probabilities"]), json.dumps(res["erp"]), now()))
        db.commit()
        log_activity(g.user["id"], g.user["email"], "PREDICTION", f"#{cur.lastrowid}: {res['category']} via API", client_ip())
        return jsonify(id=cur.lastrowid, category=res["category"], confidence=res["confidence"],
                       probabilities=res["probabilities"])

    # ------------------------------------------------------------------ admin pages
    @app.route("/admin")
    @admin_required
    def admin_dashboard():
        db = get_db()
        status = {r["status"]: r["c"] for r in db.execute(
            "SELECT status, COUNT(*) c FROM users WHERE role='user' GROUP BY status")}
        preds = db.execute("SELECT predicted, true_label, created_at FROM predictions").fetchall()
        dist = Counter(p["predicted"] for p in preds)
        per_day = Counter(p["created_at"][:10] for p in preds)
        labelled = [p for p in preds if p["true_label"]]
        stats = {"users": sum(status.values()), "pending": status.get("PENDING", 0),
                 "approved": status.get("APPROVED", 0), "rejected": status.get("REJECTED", 0),
                 "predictions": len(preds), "labelled": len(labelled),
                 "correct": sum(p["true_label"] == p["predicted"] for p in labelled)}
        charts = {"status": [stats["pending"], stats["approved"], stats["rejected"]],
                  "classes": predictor.class_names, "dist": [dist.get(c, 0) for c in predictor.class_names],
                  "days": sorted(per_day), "day_counts": [per_day[d] for d in sorted(per_day)]}
        pending = db.execute("SELECT * FROM users WHERE role='user' AND status='PENDING' ORDER BY id").fetchall()
        acts = db.execute("SELECT * FROM activity_logs ORDER BY id DESC LIMIT 8").fetchall()
        return render_template("admin_dashboard.html", stats=stats, charts=charts, pending=pending, activities=acts)

    @app.route("/admin/users")
    @admin_required
    def admin_users():
        status = request.args.get("status", "ALL").upper()
        q = ("SELECT u.*, (SELECT COUNT(*) FROM predictions p WHERE p.user_id=u.id) n_preds "
             "FROM users u WHERE role='user'")
        args = ()
        if status in ("PENDING", "APPROVED", "REJECTED"):
            q += " AND status=?"; args = (status,)
        users = get_db().execute(q + " ORDER BY id DESC", args).fetchall()
        return render_template("admin_users.html", users=users, status=status)

    @app.route("/admin/users/<int:uid>/<action>", methods=["POST"])
    @admin_required
    def admin_user_action(uid, action):
        db = get_db()
        user = db.execute("SELECT * FROM users WHERE id=? AND role='user'", (uid,)).fetchone()
        if user is None:
            abort(404)
        new_status = {"approve": "APPROVED", "reject": "REJECTED", "pending": "PENDING"}.get(action)
        if new_status:
            db.execute("UPDATE users SET status=?, reviewed_at=? WHERE id=?", (new_status, now(), uid))
            flash(f"{user['name']} is now {new_status}.", "success")
        elif action == "delete":
            db.execute("DELETE FROM users WHERE id=?", (uid,))
            flash(f"{user['name']} and their records were deleted.", "success")
        else:
            abort(400)
        db.commit()
        log_activity(g.user["id"], g.user["username"], f"ADMIN_{action.upper()}", f"user #{uid} {user['email']}", client_ip())
        return redirect(request.referrer if request.referrer and request.referrer.startswith(request.host_url)
                        else url_for("admin_users"))

    @app.route("/admin/records")
    @admin_required
    def admin_records():
        rows = get_db().execute("SELECT p.*, u.name AS user_name, u.email AS user_email FROM predictions p "
                                "JOIN users u ON u.id=p.user_id ORDER BY p.id DESC").fetchall()
        return render_template("admin_records.html", preds=rows)

    @app.route("/admin/activity")
    @admin_required
    def admin_activity():
        action = request.args.get("action", "")
        q, args = "SELECT * FROM activity_logs", ()
        if action and re.fullmatch(r"[A-Z_]{2,30}", action):
            q += " WHERE action=?"; args = (action,)
        rows = get_db().execute(q + " ORDER BY id DESC LIMIT 500", args).fetchall()
        actions = [r["action"] for r in get_db().execute("SELECT DISTINCT action FROM activity_logs ORDER BY action")]
        return render_template("admin_activity.html", rows=rows, actions=actions, current=action)

    # ------------------------------------------------------------------ errors
    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(413)
    def http_error(e):
        if wants_json():
            return jsonify(error=e.description), e.code
        msg = "File too large (max 2 MB)." if e.code == 413 else e.description
        return render_template("error.html", code=e.code, message=msg), e.code

    return app


if __name__ == "__main__":
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False)
