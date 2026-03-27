import time
import urllib.request
import sys
import os
# Ensure project root is on sys.path so `import app` works
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import app

# Initialize app state and expose to Flask handlers
state = app._AppState()
app._APP_STATE_GLOBAL = state

if not getattr(app, "_HAS_FLASK", False):
    print("FLASK_NOT_INSTALLED")
    raise SystemExit(0)

import threading

def _run():
    try:
        app.flask_app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
    except Exception as exc:
        print("FLASK_RUN_ERROR:", exc)

t = threading.Thread(target=_run, daemon=True)
t.start()

# Give server a moment to start
time.sleep(1)

try:
    with urllib.request.urlopen("http://127.0.0.1:5000/models", timeout=5) as r:
        print(r.read().decode())
except Exception as e:
    print("REQUEST_ERROR:", e)
