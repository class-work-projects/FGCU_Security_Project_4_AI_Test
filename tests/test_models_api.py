import os
import pickle

import pytest

import app


def test_get_models_empty(tmp_path, monkeypatch):
    # Avoid network remote peer connect attempts during state init.
    monkeypatch.setattr(app._AppState, "_load_startup_remote_peers", lambda self: None)
    state = app._AppState()
    state.models_dir = str(tmp_path)
    os.makedirs(state.models_dir, exist_ok=True)

    app._APP_STATE_GLOBAL = state

    client = app.flask_app.test_client()
    resp = client.get("/models")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["models"] == []
    assert body["active"] is None


def test_switch_model_success(tmp_path, monkeypatch):
    monkeypatch.setattr(app._AppState, "_load_startup_remote_peers", lambda self: None)
    state = app._AppState()
    state.models_dir = str(tmp_path)
    os.makedirs(state.models_dir, exist_ok=True)

    # create a dummy BankModel file
    model_file = os.path.join(state.models_dir, "testmodel.pkl")
    m = app.BankModel("Dummy")
    with open(model_file, "wb") as fh:
        pickle.dump(m, fh)

    app._APP_STATE_GLOBAL = state

    client = app.flask_app.test_client()
    resp = client.post("/models/switch", json={"model": "testmodel.pkl"})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["ok"] is True
    assert body["active"] == "testmodel.pkl"
    assert state.active_model_name == "testmodel.pkl"


def test_switch_model_not_found(tmp_path, monkeypatch):
    monkeypatch.setattr(app._AppState, "_load_startup_remote_peers", lambda self: None)
    state = app._AppState()
    state.models_dir = str(tmp_path)
    os.makedirs(state.models_dir, exist_ok=True)

    app._APP_STATE_GLOBAL = state

    client = app.flask_app.test_client()
    resp = client.post("/models/switch", json={"model": "doesnotexist.pkl"})
    assert resp.status_code == 404
    body = resp.get_json()
    assert "error" in body
