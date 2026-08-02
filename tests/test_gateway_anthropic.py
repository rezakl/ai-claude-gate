"""Anthropic Messages passthrough tests (no network; upstream is faked)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_HAS_DEPS = bool(importlib.util.find_spec("litellm")) and bool(
    importlib.util.find_spec("httpx")
)


class _FakeCompletion:
    def model_dump(self):
        return {"id": "fake", "choices": [{"message": {"role": "assistant", "content": "hi"}}]}


class _FakeRouter:
    def __init__(self, **kwargs):
        pass

    async def aclose(self):
        pass

    async def acompletion(self, **kwargs):
        return _FakeCompletion()


class _FakeResponse:
    def __init__(self, status_code=200, content=b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {"content-type": "application/json"}

    async def aread(self):
        return self.content

    async def aclose(self):
        pass

    async def aiter_raw(self):
        yield self.content


class _FakeRequest:
    def __init__(self, url):
        self.url = url
        self.extensions = {}


class _FakeHTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def build_request(self, method, url, headers=None, params=None, json=None):
        self.calls.append(
            {"method": method, "url": str(url), "headers": headers or {}, "json": json}
        )
        return _FakeRequest(str(url))

    async def send(self, request, stream=False):
        self.calls[-1]["stream"] = stream
        if not self.responses:
            return _FakeResponse(500, b'{"error":"no fake response"}')
        return self.responses.pop(0)

    async def aclose(self):
        pass


def _messages_body(model="claude-sonnet-4-5", text="hello"):
    return {
        "model": model,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}],
    }


@unittest.skipUnless(_HAS_DEPS, "litellm and httpx are required")
class AnthropicPassthroughTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from fastapi.testclient import TestClient

        import gateway

        cls.gateway = gateway
        cls._router_patcher = mock.patch.object(gateway, "Router", _FakeRouter)
        cls._router_patcher.start()
        cls.client = TestClient(gateway.app)
        cls.client.__enter__()
        cls.original_http = cls.client.app.state.http

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.app.state.http = cls.original_http
        cls.client.__exit__(None, None, None)
        cls._router_patcher.stop()

    def setUp(self) -> None:
        self.client.app.state.anthropic_cooldowns.clear()

    def tearDown(self) -> None:
        cfg = self.client.app.state.config
        self.client.app.state.http = self.original_http
        self.client.app.state.anthropic_cooldowns.clear()
        cfg.api_key = ""
        cfg.anthropic.passthrough = False

    def test_aliases_loaded(self) -> None:
        cfg = self.client.app.state.config
        self.assertEqual(
            sorted(cfg.anthropic.aliases),
            ["claude-haiku", "claude-opus", "claude-sonnet"],
        )

    def test_sonnet_rewritten_to_openrouter(self) -> None:
        fake = _FakeHTTP(
            [_FakeResponse(200, b'{"type":"message","content":[{"type":"text","text":"OK"}]}')]
        )
        self.client.app.state.http = fake
        response = self.client.post("/v1/messages", json=_messages_body())
        self.assertEqual(response.status_code, 200, response.text)
        call = fake.calls[0]
        self.assertEqual(call["url"], "https://openrouter.ai/api/v1/messages")
        self.assertEqual(
            call["json"]["model"], "nvidia/nemotron-3.5-super-vl:free"
        )
        self.assertEqual(call["headers"]["x-api-key"], self.client.app.state.config.providers["openrouter"].api_key)

    def test_haiku_rewritten_to_lightning(self) -> None:
        fake = _FakeHTTP([_FakeResponse(200, b'{"type":"message"}')])
        self.client.app.state.http = fake
        response = self.client.post(
            "/v1/messages", json=_messages_body(model="claude-haiku-4-5")
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(fake.calls[0]["url"], "https://openrouter.ai/api/v1/messages")
        self.assertEqual(
            fake.calls[0]["json"]["model"], "nvidia/nemotron-3.5-lightning:free"
        )

    def test_haiku_fails_over_to_secondary_target(self) -> None:
        fake = _FakeHTTP(
            [
                _FakeResponse(403, b'{"error":"pool not permitted"}'),
                _FakeResponse(200, b'{"type":"message"}'),
            ]
        )
        self.client.app.state.http = fake
        response = self.client.post(
            "/v1/messages", json=_messages_body(model="claude-haiku-4-5")
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.calls[1]["url"], "https://openrouter.ai/api/v1/messages")
        self.assertEqual(
            fake.calls[1]["json"]["model"], "liquid/lfm-3-1.7b:free"
        )

    def test_failover_moves_to_secondary_target(self) -> None:
        fake = _FakeHTTP(
            [
                _FakeResponse(503, b'{"error":"busy"}'),
                _FakeResponse(200, b'{"type":"message","ok":true}'),
            ]
        )
        self.client.app.state.http = fake
        response = self.client.post("/v1/messages", json=_messages_body())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.calls[1]["url"], "https://openrouter.ai/api/v1/messages")
        self.assertEqual(
            fake.calls[1]["json"]["model"], "nvidia/nemotron-3.5-lightning:free"
        )

    def test_permission_error_fails_over(self) -> None:
        fake = _FakeHTTP(
            [
                _FakeResponse(403, b'{"error":"key limit"}'),
                _FakeResponse(200, b'{"type":"message"}'),
            ]
        )
        self.client.app.state.http = fake
        response = self.client.post("/v1/messages", json=_messages_body())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(fake.calls[0]["url"], "https://openrouter.ai/api/v1/messages")
        self.assertEqual(fake.calls[1]["url"], "https://openrouter.ai/api/v1/messages")
        self.assertEqual(
            fake.calls[1]["json"]["model"], "nvidia/nemotron-3.5-lightning:free"
        )

        # A successful retry clears the provider cooldown, so the next request
        # starts at the primary target again.
        fake2 = _FakeHTTP([_FakeResponse(200, b'{"type":"message"}')])
        self.client.app.state.http = fake2
        second = self.client.post("/v1/messages", json=_messages_body())
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(len(fake2.calls), 1)
        self.assertEqual(
            fake2.calls[0]["json"]["model"], "nvidia/nemotron-3.5-super-vl:free"
        )

    def test_all_upstreams_failing_is_502(self) -> None:
        fake = _FakeHTTP([_FakeResponse(503, b"{}"), _FakeResponse(500, b"{}")])
        self.client.app.state.http = fake
        response = self.client.post("/v1/messages", json=_messages_body())
        self.assertEqual(response.status_code, 502, response.text)
        self.assertEqual(response.json()["type"], "error")

    def test_unknown_claude_model_is_rejected(self) -> None:
        fake = _FakeHTTP([])
        self.client.app.state.http = fake
        response = self.client.post("/v1/messages", json=_messages_body(model="claude-2.1"))
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(fake.calls, [])

    def test_passthrough_off_rejects_non_claude_model(self) -> None:
        fake = _FakeHTTP([])
        self.client.app.state.http = fake
        response = self.client.post(
            "/v1/messages", json=_messages_body(model="vendor/model-x")
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(fake.calls, [])

    def test_passthrough_forwards_raw_model(self) -> None:
        self.client.app.state.config.anthropic.passthrough = True
        fake = _FakeHTTP([_FakeResponse(200, b'{"type":"message"}')])
        self.client.app.state.http = fake
        response = self.client.post(
            "/v1/messages", json=_messages_body(model="vendor/model-x")
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(fake.calls[0]["url"], "https://openrouter.ai/api/v1/messages")
        self.assertEqual(fake.calls[0]["json"]["model"], "vendor/model-x")

    def test_auth_accepts_x_api_key(self) -> None:
        self.client.app.state.config.api_key = "secret"
        fake = _FakeHTTP([_FakeResponse(200, b'{"type":"message"}')])
        self.client.app.state.http = fake
        denied = self.client.post("/v1/messages", json=_messages_body())
        self.assertEqual(denied.status_code, 401)

        allowed = self.client.post(
            "/v1/messages", json=_messages_body(), headers={"x-api-key": "secret"}
        )
        self.assertEqual(allowed.status_code, 200, allowed.text)

    def test_streaming_is_relayed_verbatim(self) -> None:
        payload = (
            b'event: message_start\ndata: {"type":"message_start"}\n\n'
            b'event: content_block_delta\ndata: {"type":"content_block_delta"}\n\n'
            b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        )
        fake = _FakeHTTP(
            [_FakeResponse(200, payload, {"content-type": "text/event-stream"})]
        )
        self.client.app.state.http = fake
        response = self.client.post(
            "/v1/messages", json={**_messages_body(), "stream": True}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.content, payload)
        self.assertEqual(response.headers["content-type"], "text/event-stream")
        self.assertTrue(fake.calls[0]["stream"])

    def test_count_tokens_proxies_upstream(self) -> None:
        fake = _FakeHTTP([_FakeResponse(200, b'{"input_tokens": 42}')])
        self.client.app.state.http = fake
        response = self.client.post(
            "/v1/messages/count_tokens", json=_messages_body(model="claude-haiku-4-5")
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"input_tokens": 42})
        self.assertEqual(
            fake.calls[0]["url"],
            "https://openrouter.ai/api/v1/messages/count_tokens",
        )

    def test_count_tokens_falls_back_to_estimate(self) -> None:
        fake = _FakeHTTP([_FakeResponse(404, b"{}"), _FakeResponse(404, b"{}")])
        self.client.app.state.http = fake
        response = self.client.post(
            "/v1/messages/count_tokens", json=_messages_body()
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertGreater(response.json()["input_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
