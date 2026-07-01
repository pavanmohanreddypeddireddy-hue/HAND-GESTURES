import csv
import io
from datetime import datetime
from functools import wraps

from flask import (
    Flask, render_template, redirect, url_for, flash, request,
    jsonify, Response, session
)
from flask_login import (
    LoginManager, login_user, logout_user, login_required, current_user
)

from config import Config
from models import db, User, RecognitionHistory
import morse as morse_engine
from utils import classifier

app = Flask(__name__)
app.config.from_object(Config)

db.init_app(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def admin_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not current_user.is_authenticated or not current_user.is_admin:
            flash("Admin access required.", "danger")
            return redirect(url_for("dashboard"))
        return f(*args, **kwargs)
    return wrapper


# --------------------------------------------------------------------------
# Public pages
# --------------------------------------------------------------------------

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


# --------------------------------------------------------------------------
# Auth
# --------------------------------------------------------------------------

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")
        security_answer = request.form.get("security_answer", "").strip()

        if not username or not email or not password:
            flash("All fields are required.", "danger")
        elif password != confirm:
            flash("Passwords do not match.", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
        elif User.query.filter((User.username == username) | (User.email == email)).first():
            flash("Username or email already registered.", "danger")
        else:
            user = User(username=username, email=email)
            user.set_password(password)
            if security_answer:
                user.set_security_answer(security_answer)
            db.session.add(user)
            db.session.commit()
            flash("Registration successful. Please log in.", "success")
            return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        identifier = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = User.query.filter(
            (User.username == identifier) | (User.email == identifier.lower())
        ).first()
        if user and user.check_password(password):
            login_user(user)
            flash(f"Welcome back, {user.username}!", "success")
            return redirect(url_for("admin_dashboard") if user.is_admin else url_for("dashboard"))
        flash("Invalid username or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("home"))


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    stage = request.form.get("stage", "find")

    if request.method == "POST":
        if stage == "find":
            identifier = request.form.get("username", "").strip()
            user = User.query.filter(
                (User.username == identifier) | (User.email == identifier.lower())
            ).first()
            if user and user.security_answer_hash:
                session["reset_user_id"] = user.id
                return render_template("forgot_password.html", stage="answer",
                                        question=user.security_question)
            flash("No matching account with a security question set.", "danger")
        elif stage == "answer":
            user = db.session.get(User, session.get("reset_user_id", -1))
            answer = request.form.get("security_answer", "")
            if user and user.check_security_answer(answer):
                return render_template("forgot_password.html", stage="reset")
            flash("Incorrect answer. Try again.", "danger")
            return render_template("forgot_password.html", stage="find")
        elif stage == "reset":
            user = db.session.get(User, session.get("reset_user_id", -1))
            new_password = request.form.get("password", "")
            confirm = request.form.get("confirm_password", "")
            if not user:
                flash("Session expired. Start again.", "danger")
                return render_template("forgot_password.html", stage="find")
            if len(new_password) < 6 or new_password != confirm:
                flash("Passwords must match and be at least 6 characters.", "danger")
                return render_template("forgot_password.html", stage="reset")
            user.set_password(new_password)
            db.session.commit()
            session.pop("reset_user_id", None)
            flash("Password reset successful. Please log in.", "success")
            return redirect(url_for("login"))

    return render_template("forgot_password.html", stage="find")


# --------------------------------------------------------------------------
# Dashboard & profile
# --------------------------------------------------------------------------

@app.route("/dashboard")
@login_required
def dashboard():
    entries = RecognitionHistory.query.filter_by(user_id=current_user.id).all()
    total = len(entries)
    gesture_entries = [e for e in entries if e.mode == "gesture"]
    avg_conf = (sum(e.confidence for e in gesture_entries) / len(gesture_entries)) \
        if gesture_entries else 0.0
    recent = RecognitionHistory.query.filter_by(user_id=current_user.id) \
        .order_by(RecognitionHistory.timestamp.desc()).limit(8).all()

    stats = {
        "total_predictions": total,
        "total_gestures": len(gesture_entries),
        "avg_confidence": round(avg_conf * 100, 1),
        "recognition_accuracy": round(avg_conf * 100, 1),  # proxy metric until validated on test set
    }
    return render_template("dashboard.html", stats=stats, recent=recent)


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    if request.method == "POST":
        current_user.username = request.form.get("username", current_user.username).strip()
        new_password = request.form.get("password", "")
        if new_password:
            if len(new_password) < 6:
                flash("Password must be at least 6 characters.", "danger")
                return render_template("settings.html")
            current_user.set_password(new_password)
        db.session.commit()
        flash("Profile updated.", "success")
    return render_template("settings.html")


# --------------------------------------------------------------------------
# Live gesture recognition
# --------------------------------------------------------------------------

@app.route("/recognition")
@login_required
def recognition():
    return render_template("recognition.html")


@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    """Receives 21 hand landmarks (from MediaPipe Hands running in-browser)
    and returns the predicted letter/digit with confidence."""
    data = request.get_json(silent=True) or {}
    landmarks = data.get("landmarks")
    if not landmarks or len(landmarks) != 21:
        return jsonify({"error": "Expected 21 landmarks"}), 400

    label, confidence = classifier.predict(landmarks)
    return jsonify({"label": label, "confidence": round(confidence, 3)})


@app.route("/api/save-gesture", methods=["POST"])
@login_required
def api_save_gesture():
    data = request.get_json(silent=True) or {}
    entry = RecognitionHistory(
        user_id=current_user.id,
        mode="gesture",
        input_text=data.get("sentence", "")[:500],
        output_text=data.get("morse", "")[:500],
        confidence=float(data.get("confidence", 0.0)),
    )
    db.session.add(entry)
    db.session.commit()
    return jsonify({"status": "saved", "id": entry.id})


# --------------------------------------------------------------------------
# Morse encoder / decoder
# --------------------------------------------------------------------------

@app.route("/morse/encoder", methods=["GET", "POST"])
@login_required
def morse_encoder():
    result = None
    if request.method == "POST":
        text = request.form.get("text", "")
        result = morse_engine.encode(text)
        db.session.add(RecognitionHistory(
            user_id=current_user.id, mode="morse_encode",
            input_text=text[:500], output_text=result[:500], confidence=1.0,
        ))
        db.session.commit()
    return render_template("morse_encoder.html", result=result)


@app.route("/morse/decoder", methods=["GET", "POST"])
@login_required
def morse_decoder():
    result, error = None, None
    if request.method == "POST":
        code = request.form.get("code", "")
        try:
            result = morse_engine.decode(code)
        except morse_engine.MorseError as exc:
            error = str(exc)
        db.session.add(RecognitionHistory(
            user_id=current_user.id, mode="morse_decode",
            input_text=code[:500], output_text=(result or error or "")[:500],
            confidence=1.0 if not error else 0.0,
        ))
        db.session.commit()
    return render_template("morse_decoder.html", result=result, error=error)


@app.route("/api/morse/encode", methods=["POST"])
@login_required
def api_morse_encode():
    text = (request.get_json(silent=True) or {}).get("text", "")
    return jsonify({"morse": morse_engine.encode(text)})


@app.route("/api/morse/decode", methods=["POST"])
@login_required
def api_morse_decode():
    code = (request.get_json(silent=True) or {}).get("code", "")
    try:
        return jsonify({"text": morse_engine.decode(code)})
    except morse_engine.MorseError as exc:
        return jsonify({"error": str(exc)}), 400


# --------------------------------------------------------------------------
# History
# --------------------------------------------------------------------------

@app.route("/history")
@login_required
def history():
    entries = RecognitionHistory.query.filter_by(user_id=current_user.id) \
        .order_by(RecognitionHistory.timestamp.desc()).all()
    return render_template("history.html", entries=entries)


@app.route("/history/export.csv")
@login_required
def export_history_csv():
    entries = RecognitionHistory.query.filter_by(user_id=current_user.id) \
        .order_by(RecognitionHistory.timestamp.desc()).all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Date/Time", "Mode", "Input", "Output", "Confidence"])
    for e in entries:
        writer.writerow([e.timestamp, e.mode, e.input_text, e.output_text, e.confidence])

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=history_export.csv"},
    )


# --------------------------------------------------------------------------
# Admin
# --------------------------------------------------------------------------

@app.route("/admin")
@admin_required
def admin_dashboard():
    users = User.query.order_by(User.created_at.desc()).all()
    total_predictions = RecognitionHistory.query.count()
    return render_template("admin_dashboard.html", users=users,
                            total_predictions=total_predictions)


@app.route("/admin/user/<int:user_id>/delete", methods=["POST"])
@admin_required
def admin_delete_user(user_id):
    user = db.session.get(User, user_id)
    if user and not user.is_admin:
        db.session.delete(user)
        db.session.commit()
        flash(f"User '{user.username}' deleted.", "success")
    else:
        flash("Cannot delete this user.", "danger")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/logs")
@admin_required
def admin_logs():
    entries = RecognitionHistory.query.order_by(RecognitionHistory.timestamp.desc()).limit(500).all()
    return render_template("admin_logs.html", entries=entries)


@app.route("/admin/logs/export.csv")
@admin_required
def admin_export_logs():
    entries = RecognitionHistory.query.order_by(RecognitionHistory.timestamp.desc()).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["User", "Date/Time", "Mode", "Input", "Output", "Confidence"])
    for e in entries:
        writer.writerow([e.user.username, e.timestamp, e.mode, e.input_text, e.output_text, e.confidence])
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=all_logs_export.csv"},
    )


# --------------------------------------------------------------------------
# CLI: bootstrap DB + default admin
# --------------------------------------------------------------------------

@app.cli.command("init-db")
def init_db():
    """Create tables and a default admin account (admin / admin123)."""
    db.create_all()
    if not User.query.filter_by(username="admin").first():
        admin = User(username="admin", email="admin@example.com", is_admin=True)
        admin.set_password("admin123")
        db.session.add(admin)
        db.session.commit()
        print("Created default admin -> username: admin | password: admin123")
    else:
        print("Database already initialized.")


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        if not User.query.filter_by(username="admin").first():
            admin = User(username="admin", email="admin@example.com", is_admin=True)
            admin.set_password("admin123")
            db.session.add(admin)
            db.session.commit()
            print("Default admin created -> username: admin | password: admin123")
    app.run(debug=True, host="0.0.0.0", port=5000)
