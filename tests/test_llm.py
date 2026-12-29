"""Checks the real SDK call against a local stand-in for the Claude API."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import anthropic
import pytest
from pydantic import BaseModel

from app.config import get_settings
from app.llm import LLM


class City(BaseModel):
    name: str


@pytest.fixture
def fake_api(monkeypatch):
    seen, reply = {}, {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["headers"] = dict(self.headers)
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps(reply["body"]).encode()
            self.send_response(reply["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(get_settings(), "llm_mode", "claude")
    client = LLM()
    client._client = anthropic.Anthropic(
        api_key="test", base_url=f"http://127.0.0.1:{server.server_port}", max_retries=0)

    def respond(text="", stop="end_turn", status=200, error=None):
        reply.update(status=status, body={"type": "error", "error": {"type": error, "message": "x"}} if error else {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": text}] if text else [], "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}})
        return client
    yield respond, seen
    server.shutdown()
    server.server_close()


def test_typed_answer_and_request_shape(fake_api):
    respond, seen = fake_api
    llm = respond('{"name": "Graz"}')
    assert llm.parse("system", "user", City) == City(name="Graz")
    assert llm.last_error is None
    body = seen["body"]
    assert body["model"] == get_settings().llm_model
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"


@pytest.mark.parametrize("response, reason", [
    (dict(status=401, error="authentication_error"), "API key"),
    (dict(status=429, error="rate_limit_error"), "rate limit"),
    (dict(status=529, error="overloaded_error"), "529"),
    (dict(text="", stop="refusal"), "refusal"),
    (dict(text='{"name": "Gr', stop="max_tokens"), ""),
])
def test_failures_return_none_with_a_reason(fake_api, response, reason):
    respond, _ = fake_api
    llm = respond(**response)
    assert llm.parse("system", "user", City) is None
    assert llm.last_error and reason in llm.last_error
