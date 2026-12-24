"""Decision models served by an external `command`, using a real (fake) server process."""

import importlib
import json
import os
import socket
import sys

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

FAKE_SERVER = """
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class H(BaseHTTPRequestHandler):
    def reply(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):  # like kev.serve: no /health route
        self.reply(404, {"detail": "Not Found"})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Connection") != "close":  # like oMLX 0.8.9 on a reused connection
            return self.reply(404, {"detail": "Not Found"})
        if body["state"] == "too long":
            return self.reply(422, {"detail": "state too long"})
        self.reply(200, {"model": body["model"], "answers": {}, "echo": body})

HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


@pytest.fixture()
def client(tmp_path, monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    script = tmp_path / "fake server.py"
    script.write_text(FAKE_SERVER)
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "mlx_port": port,
                "startup_timeout_seconds": 10,
                "models": [
                    {
                        "name": "ext",
                        "type": "decision",
                        "hf_path": "org/ext",
                        "command": [sys.executable, str(script), "{port}"],
                        "upstream_model": "ext-latest",
                    },
                    {
                        "name": "missing",
                        "type": "decision",
                        "hf_path": "org/missing",
                        "command": "/no/such/server --port {port}",
                    },
                ],
            }
        )
    )
    os.environ["MLX_SERVE_CONFIG"] = str(cfg)
    import mlx_serve.config

    importlib.reload(mlx_serve.config)
    from mlx_serve import router
    from mlx_serve.main import app

    # Earlier tests' app shutdown closes the module-level client.
    monkeypatch.setattr(router, "_HTTP_CLIENT", httpx.AsyncClient(timeout=30))
    with TestClient(app) as c:
        yield c
        c.post("/v1/models/unload", json={})
    assert router.process_manager.get_process_pid() is None
    os.environ.pop("MLX_SERVE_CONFIG", None)


def test_external_decision_roundtrip_and_error_passthrough(client):
    body = {
        "model": "ext",
        "state": "x",
        "questions": {"q": {"type": "noul"}},
        "images": ["data:"],
        "keep_alive": "5m",
    }
    r = client.post("/v1/systemone", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["model"] == "ext"
    assert out["echo"]["model"] == "ext-latest"
    assert out["echo"]["images"] == ["data:"]
    assert "keep_alive" not in out["echo"]

    r = client.post("/v1/systemone", json={**body, "state": "too long"})
    assert r.status_code == 422
    assert json.loads(r.text) == {"detail": "state too long"}


def test_missing_executable_fails_fast_every_time(client):
    body = {"model": "missing", "state": "x", "questions": {"q": {"type": "noul"}}}
    for _ in range(2):  # the second request used to hang on a stuck "loading" state
        r = client.post("/v1/systemone", json=body)
        assert r.status_code == 503
        assert "/no/such/server" in r.text


def test_command_rejected_for_other_types(tmp_path, monkeypatch):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {"models": [{"name": "t", "type": "text", "hf_path": "a/b", "command": "x"}]}
        )
    )
    import mlx_serve.config as config

    monkeypatch.setattr(config, "_CONFIG_PATH", cfg)
    with pytest.raises(ValueError, match="only supported for type 'decision'"):
        config._load()
