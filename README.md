# Signal — Hand Gesture Recognition & Morse Code Decoder Platform

A Flask web app that recognizes hand gestures via webcam (MediaPipe Hands),
builds sentences from them, converts to/from Morse code, and logs everything
to a per-user, exportable history — with an admin panel.

## What's fully working out of the box
- User auth: register, login, logout, forgot-password (security question flow), profile settings
- Live webcam hand-landmark detection (MediaPipe Hands, runs client-side in the browser)
- Gesture → letter prediction via `/api/predict` (rule-based fallback classifier included)
- Sentence building, Delete/Space/Enter, text-to-speech, live Morse mirroring
- Morse **encoder** and **decoder** (full A–Z, 0–9, punctuation) — both a web UI and JSON API
- History logging (gesture + morse encode/decode) with CSV export
- Dashboard with stats (total predictions, avg confidence, etc.)
- Admin panel: view/delete users, view all logs, export all logs to CSV
- Dark "signal/telegraph" themed responsive UI (Bootstrap 5 + custom CSS)

## What needs your dataset to reach full accuracy
The spec calls for 95%+ accuracy across A–Z/0–9. That requires a trained
model on real labeled gesture data, which isn't included. The app ships with
a small **rule-based geometric classifier** (`utils.py`) covering a demo
subset of shapes (A, B, D, I, L, V, Y) so everything is runnable and testable
immediately. To train a real model:

```bash
# 1. Capture labeled landmark samples from your webcam
python scripts/capture_landmarks.py
#   - type a letter key to set the label, SPACE to save a sample, ESC to quit
#   - repeat for every class you want (A-Z, 0-9, ...)

# 2. Train the classifier
python train.py --data dataset/landmarks.csv --epochs 50
#   - saves model/model.h5 and model/labels.json
#   - the Flask app auto-loads the trained model on next restart

# 3. Restart the app — GestureClassifier will now use your trained model
```

`train.py` also writes accuracy/loss curves to `dataset/reports/training_curves.png`
for your project report.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Initialize the database + default admin account
flask --app app init-db
# (or just run app.py directly — it auto-initializes on first run)

python app.py
# App runs at http://localhost:5000
```

Default admin login: **admin / admin123** (change this immediately in production).

## Project structure

```
HandGestureRecognition/
├── app.py                  # Flask routes (auth, dashboard, recognition, morse, admin)
├── config.py                # App configuration
├── models.py                 # SQLAlchemy models: User, RecognitionHistory
├── morse.py                  # Morse encode/decode engine
├── utils.py                  # Landmark normalization + gesture classifier
├── train.py                  # Trains a Keras model from dataset/landmarks.csv
├── requirements.txt
├── model/                    # model.h5 + labels.json land here after training
├── static/
│   ├── css/style.css
│   └── js/recognition.js     # MediaPipe Hands + webcam + prediction loop
├── templates/                # Jinja2 templates (Bootstrap 5)
├── dataset/                  # Your captured/training data goes here
├── scripts/
│   └── capture_landmarks.py  # Webcam tool to build a labeled dataset
└── database.db                # SQLite (created on first run)
```

## Security notes included
- Passwords hashed with Werkzeug's `generate_password_hash` (never stored in plaintext)
- Flask-Login session management
- Flask-WTF CSRF protection enabled
- SQLAlchemy ORM (parameterized queries — no raw SQL injection surface)
- Server-side input validation on all forms

## Extending toward the full spec
This app deliberately ships a clean, correct, and demoable core rather than
stubbing every item in a large wishlist. Straightforward next additions,
using the same patterns already in `app.py`/`models.py`:
- PDF export of history (reuse the CSV export route, swap in a PDF writer)
- Gesture-to-Morse-to-gesture round trip (Morse decode → map letters to
  reference gesture images in `static/images/`)
- Multi-language UI (Flask-Babel + `.po` translation files)
- Confusion matrix / precision / recall reporting (add to `train.py` using
  `sklearn.metrics` on the held-out test split)
"# HAND-GESTURES" 
