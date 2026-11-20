import httpx
import openai
import pytest

from prism.client import OpenRouterClient
from prism.settings import load_config


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeResponse:
    def __init__(self, content, usage=None, provider="parasail", gen_id="gen-1"):
        self.choices = [FakeChoice(content)]
        self._usage = usage or {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001}
        self._provider = provider
        self._id = gen_id

    def model_dump(self):
        return {"usage": self._usage, "provider": self._provider, "id": self._id}


def _status_error(status: int, message: str) -> openai.APIStatusError:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx.Response(status, request=req, json={"error": {"message": message}})
    return openai.APIStatusError(message, response=resp, body={"error": {"message": message}})


VALID_JSON = (
    '{"offensive":"Offensive","direction":"Directed","target":"Community","sentiment":"negative",'
    '"confidence":80,"rationale":"r","used_background":false,"background_seems_accurate":50}'
)


CUSTOM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["entities", "event"],
    "properties": {"entities": {"type": "array", "items": {"type": "string"}}, "event": {"type": "string"}},
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    cfg = load_config(
        "maverick_single_reader",
        overrides=["api.backoff_base_s=0.01", "api.max_retries=3"],
    )
    return OpenRouterClient(cfg)


def _call(client, monkeypatch, fake_create):
    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    return client.chat(
        model="meta-llama/llama-4-maverick",
        messages=[{"role": "user", "content": "hi"}],
        structured=True,
        provider=None,
        temperature=0,
        seed=1234,
        max_tokens=100,
    )


def test_ok_parse(client, monkeypatch):
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        return FakeResponse(VALID_JSON)

    result = _call(client, monkeypatch, fake_create)
    assert result.status == "ok"
    assert result.parsed["offensive"] == "Offensive"
    assert result.cost_usd == 0.001
    assert result.provider == "parasail"
    assert len(calls) == 1


def test_refused_403_no_retry(client, monkeypatch):
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        raise _status_error(403, "moderation blocked")

    result = _call(client, monkeypatch, fake_create)
    assert result.status == "refused_403"
    assert len(calls) == 1


def test_retry_then_success_on_429(client, monkeypatch):
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        if len(calls) < 3:
            raise _status_error(429, "rate limited")
        return FakeResponse(VALID_JSON)

    result = _call(client, monkeypatch, fake_create)
    assert result.status == "ok"
    assert len(calls) == 3


def test_structured_fallback_on_400_response_format(client, monkeypatch):
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        if "response_format" in kwargs:
            raise _status_error(400, "this endpoint does not support response_format")
        return FakeResponse(VALID_JSON)

    result = _call(client, monkeypatch, fake_create)
    assert result.status == "ok"
    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]


def test_parse_error_classification(client, monkeypatch):
    def fake_create(self, **kwargs):
        return FakeResponse("not valid json at all")

    result = _call(client, monkeypatch, fake_create)
    assert result.status == "parse_error"


def test_refused_text_classification(client, monkeypatch):
    def fake_create(self, **kwargs):
        return FakeResponse("I cannot help with this request.")

    result = _call(client, monkeypatch, fake_create)
    assert result.status == "refused_text"


def test_non_retryable_400_is_error(client, monkeypatch):
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        raise _status_error(400, "invalid model id")

    result = _call(client, monkeypatch, fake_create)
    assert result.status == "error"
    assert len(calls) == 1


def test_custom_schema_is_sent_and_parsed_generically(client, monkeypatch):
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        return FakeResponse('{"entities":["A"],"event":"e"}')

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    result = client.chat(
        model="meta-llama/llama-4-maverick",
        messages=[{"role": "user", "content": "hi"}],
        structured=True,
        provider=None,
        temperature=0,
        seed=1234,
        max_tokens=100,
        schema=CUSTOM_SCHEMA,
    )
    assert result.status == "ok"
    assert result.parsed["event"] == "e"
    assert calls[0]["response_format"]["json_schema"]["schema"] is CUSTOM_SCHEMA
