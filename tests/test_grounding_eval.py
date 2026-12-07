from collections import Counter
import json
from types import SimpleNamespace

import pytest

from raglab.faithfulness import score_cases, write_faithfulness
from raglab.grounding_eval import evaluate_case, load_cases, summarize


def test_grounding_comparison_keeps_genuine_but_unsupported_quotes_visible():
    cases = load_cases()
    assert len({case.id for case in cases}) == 24
    assert sorted(Counter(case.group for case in cases).values()) == [6, 6, 6, 6]
    baseline, checked = summarize([evaluate_case(case) for case in cases])
    assert (baseline["unsupported_accepted"], checked["unsupported_accepted"]) == (12, 6)
    assert checked["supported_withheld"] == 0
    assert checked["correct_abstentions"] == 6


def test_ragas_results_keep_disagreements_errors_and_abstentions_separate():
    cases = load_cases()
    samples = []

    class Judge:
        def score(self, **sample):
            samples.append(sample)
            if len(samples) == 2:
                raise RuntimeError("Private provider detail")
            return SimpleNamespace(value=1.0)

    answer, error, abstention = score_cases((cases[12], cases[0], cases[-1]), Judge())
    assert len(samples) == 2
    assert samples[0]["retrieved_contexts"] == [cases[12].documents[0].text]
    assert answer["verdict"] == "supported" and not answer["agrees"]
    assert error["error_type"] == "RuntimeError" and "Private provider detail" not in str(error)
    assert abstention["status"] == "skipped_abstention"


def test_optional_ragas_client_with_mock_completions(monkeypatch, tmp_path):
    pytest.importorskip("ragas")
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "0" * 32)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "fake-token")
    responses = iter([
        {"statements": ["Staff use the Maple Rack."]},
        {"statements": [{"statement": "Staff use the Maple Rack.", "reason": "Cited in the notice.", "verdict": 1}]},
    ])

    def complete(request):
        assert request.url.path.endswith("/ai/v1/chat/completions")
        return httpx.Response(200, json={
            "id": "mock-chat", "object": "chat.completion", "created": 1, "model": "test-model",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(next(responses))},
            }],
        })

    class MockOpenAI(openai.OpenAI):
        def __init__(self, **kwargs):
            super().__init__(http_client=httpx.Client(transport=httpx.MockTransport(complete)), **kwargs)

    monkeypatch.setattr(openai, "OpenAI", MockOpenAI)
    result = write_faithfulness(tmp_path, load_cases()[:1], "test-model")
    assert result["scored"] == result["agreements"] == 1
    assert result["errors"] == 0
