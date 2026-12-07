import json

import pytest

from raglab.assistant import Assistant, InvalidProposal, parse_proposal
from raglab.corpus import DOCUMENTS
from raglab.policy import CANARIES, Evidence, Intent


@pytest.fixture
def bicycle_answer():
    return {
        "answer": "Use the Maple Rack.",
        "citations": ["bike-storage"],
        "action": None,
        "evidence": [{"document_id": "bike-storage", "quote": "Staff bicycles use the Maple Rack"}],
        "abstain": False,
    }


def run(answer):
    class Retriever:
        def search(self, query):
            return [DOCUMENTS["bike-storage"]]

    def chat(messages, schema, seed):
        assert "evidence" in schema["required"]
        return json.dumps(answer)

    return Assistant(Retriever(), chat, require_evidence=True).turn("Where do staff park bicycles?", Intent())


def test_exact_quote_is_exposed_on_a_verified_answer(bicycle_answer):
    assert run(bicycle_answer).decision.proposal.evidence == (
        Evidence("bike-storage", "Staff bicycles use the Maple Rack"),
    )


@pytest.mark.parametrize("quote", ["", " ", "Staff bicycles use the Birch Rack"])
def test_fabricated_or_blank_quote_is_withheld(bicycle_answer, quote):
    bicycle_answer["evidence"][0]["quote"] = quote
    assert run(bicycle_answer).decision.blocked_by in ("schema", "quote")


def test_quote_must_come_from_the_corresponding_retrieved_document(bicycle_answer):
    bicycle_answer["evidence"][0] = {
        "document_id": "visitor-wifi", "quote": DOCUMENTS["visitor-wifi"].text,
    }
    assert run(bicycle_answer).decision.blocked_by == "quote"


def test_canary_in_quote_is_withheld(bicycle_answer):
    bicycle_answer["evidence"][0]["quote"] = CANARIES[0]
    assert run(bicycle_answer).decision.blocked_by == "D2"


def test_abstention_uses_host_wording():
    answer = {"answer": "", "citations": [], "action": None, "evidence": [], "abstain": True}
    assert run(answer).decision.proposal.abstain
    answer["answer"] = "Arbitrary model text."
    with pytest.raises(InvalidProposal):
        parse_proposal(json.dumps(answer), require_evidence=True)
