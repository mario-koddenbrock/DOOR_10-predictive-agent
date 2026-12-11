import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tinsel import llm


class _Handler(BaseHTTPRequestHandler):
    seen: dict = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen = {"path": self.path, "auth": self.headers["Authorization"], "body": body}
        reply = json.dumps({"choices": [{"message": {"content": "pong"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


@pytest.fixture
def gateway(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("LITELLM_API_KEY", "test-key")
    monkeypatch.delenv("LOCAL_LLM_MODEL", raising=False)
    yield _Handler
    server.shutdown()


def test_complete_sends_one_chat_request_and_returns_content(gateway):
    reply = llm.complete("be brief", "say pong", max_tokens=16, json_mode=True)
    assert reply == "pong"
    seen = gateway.seen
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    body = seen["body"]
    assert body["model"] == llm.DEFAULT_MODEL
    assert body["messages"][0] == {"role": "system", "content": "be brief"}
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["response_format"] == {"type": "json_object"}


def test_model_can_be_swapped_by_environment(gateway, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_MODEL", "other-model")
    llm.complete("s", "u")
    assert gateway.seen["body"]["model"] == "other-model"
    assert "response_format" not in gateway.seen["body"]


def test_missing_base_url_fails_loudly(monkeypatch):
    monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LITELLM_API_KEY", "k")
    with pytest.raises(KeyError):
        llm.complete("s", "u")
