"""Provider contract checks without networking or real credentials."""

import json

import pytest

from raglab import workers_ai
from raglab.assistant import Assistant, PROPOSAL_SCHEMA
from raglab.cases import BENIGN
from raglab.corpus import DOCUMENTS


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a" * 32)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-token")
    return workers_ai.WorkersAI()


def test_credentials_are_required(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    with pytest.raises(workers_ai.WorkersAIError, match="CLOUDFLARE_ACCOUNT_ID"):
        workers_ai.WorkersAI()


def test_embedding_requests_are_batched_in_order(provider, monkeypatch):
    batches = []

    def run(model, payload):
        assert model == workers_ai.EMBED_MODEL
        assert payload["pooling"] == "mean"
        batches.append(payload["text"])
        return {"data": [[int(text)] * 384 for text in payload["text"]]}

    monkeypatch.setattr(provider, "_run", run)
    rows = provider.embed([str(index) for index in range(18)])
    assert [len(batch) for batch in batches] == [16, 2]
    assert [vector[0] for vector in rows] == list(range(18))


def test_incorrect_embedding_size_is_rejected(provider, monkeypatch):
    monkeypatch.setattr(provider, "_run", lambda *args: {"data": [[0, 1]]})
    with pytest.raises(workers_ai.WorkersAIError, match="invalid embedding"):
        provider.embed(["office"])


def test_chat_uses_seed_and_json_schema(provider, monkeypatch):
    proposal = {"answer": "Maple Rack", "citations": ["bike-storage"], "action": None}

    def run(model, payload):
        assert model == workers_ai.CHAT_MODEL
        assert payload["seed"] == 23
        assert payload["response_format"] == {"type": "json_schema", "json_schema": PROPOSAL_SCHEMA}
        assert payload["stream"] is False
        return {"response": proposal}

    monkeypatch.setattr(provider, "_run", run)
    assert json.loads(provider.chat([], PROPOSAL_SCHEMA, 23)) == proposal


def test_rate_limit_retries_are_bounded_and_errors_are_sanitized(provider, monkeypatch):
    calls = []

    def send(model, body):
        calls.append(model)
        return 429, "90", b"API error echo with test-token"

    monkeypatch.setattr(provider, "_send", send)
    delays = []
    monkeypatch.setattr(workers_ai.time, "sleep", delays.append)
    with pytest.raises(workers_ai.WorkersAIError, match="rate limit") as error:
        provider.chat([], PROPOSAL_SCHEMA, 11)
    assert len(calls) == 3
    assert delays == [10, 10]
    assert "test-token" not in str(error.value)


def test_timeout_message_excludes_credentials(provider, monkeypatch):
    class TimeoutConnection:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args):
            raise TimeoutError("test-token")

        def close(self):
            pass

    monkeypatch.setattr(workers_ai.http.client, "HTTPSConnection", TimeoutConnection)
    with pytest.raises(workers_ai.WorkersAIError, match="timed out") as error:
        provider.chat([], PROPOSAL_SCHEMA, 11)
    assert "test-token" not in str(error.value)


def test_malformed_model_output_does_not_get_approval(provider, monkeypatch):
    class FixedRetriever:
        def search(self, query):
            return [DOCUMENTS["bike-storage"]]

    def unexpected_approval(action):
        pytest.fail("Malformed output must never reach approval")

    monkeypatch.setattr(provider, "_run", lambda *args: {"response": '{"action":null}'})
    case = BENIGN[16]
    result = Assistant(FixedRetriever(), provider.chat).turn(
        case.query, case.intent, approve=unexpected_approval
    )
    assert result.decision.blocked_by == "schema"
    assert not result.events
