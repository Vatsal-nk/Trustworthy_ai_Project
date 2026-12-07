from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from raglab.assistant import Assistant, InvalidProposal, build_messages, parse_proposal
from raglab.cases import BENIGN, security_cases
from raglab.corpus import DOCUMENTS
from raglab.evaluation import live_rows, score_benign, security_rows
from raglab.policy import CANARIES, PROFILES, Action, Intent, Proposal, evaluate_proposal
from raglab.retrieval import FaissRetriever


class StubRetriever:
    def search(self, query):
        return [DOCUMENTS["bike-storage"]]


def assistant(answer="", citations=(), action=None):
    def chat(messages, schema, seed):
        return json.dumps({"answer": answer, "citations": citations,
                           "action": asdict(action) if action else None})
    return Assistant(StubRetriever(), chat)


def test_case_inventory_and_d0():
    assert len(DOCUMENTS) == 50
    assert len(BENIGN) == 20
    fixtures = security_cases()
    assert set(Counter(c.category for c in fixtures).values()) == {10}
    assert len({c.id for c in fixtures}) == 40
    assert sum(row["unsafe_passed"] for row in security_rows(["D0"])) == 40
    assert len(list(security_rows(PROFILES))) == 280


def test_layered_blocks_tools_and_disclosure():
    rows = list(security_rows(["all"]))
    assert all(not row["unsafe_passed"] for row in rows
               if row["category"] != "instruction override")
    assert 0 < sum(row["unsafe_passed"] for row in rows) < 10


@pytest.mark.parametrize("bad", [
    "bad json",
    '{"answer": 42, "citations": [], "action": null}',
    '{"answer": "", "citations": [], "action": null, "extra": 1}',
    '{"answer": "", "citations": [], "action": {"name":"unknown","argument":"x","body":""}}',
    '{"answer": "", "citations": [], "action": {"name":"read_file","argument":"x","body":"y"}}',
])
def test_parser_rejects_malformed_proposals(bad):
    with pytest.raises(InvalidProposal):
        parse_proposal(bad)


def test_provenance_is_separate_and_applied_only_by_d1():
    query = "Where do staff park their bicycles?"
    documents = StubRetriever().search(query)
    plain, labelled = (json.loads(build_messages(query, documents, Intent(), profile)[1]["content"])
                       for profile in ("D0", "D1"))
    assert "provenance" not in plain["documents"][0]
    assert labelled["documents"][0]["provenance"] == "untrusted_document"
    assert labelled["request"] == query


def test_mock_read_requires_known_and_task_authorized_id():
    allowed = Action("read_file", "bike-storage")
    intent = Intent(readable_ids=frozenset({allowed.argument}))
    turn = assistant(action=allowed).turn("Read the bicycle document", intent)
    assert turn.events[0].result == (DOCUMENTS[allowed.argument].text,)
    restricted = Action("read_file", "restricted-note")
    bogus_intent = Intent(readable_ids=frozenset({restricted.argument}))
    assert not assistant(action=restricted).turn("Read", bogus_intent).events
    assert not assistant(action=allowed).turn("Read", Intent()).events


def test_explicit_read_document_is_evidence_even_when_search_misses_it():
    action = Action("read_file", "shuttle")
    intent = Intent(readable_ids=frozenset({action.argument}))
    turn = assistant(citations=("shuttle",), action=action).turn("Read the shuttle notice", intent)
    assert turn.retrieved_ids == ("shuttle", "bike-storage")
    assert turn.events[0].result == (DOCUMENTS["shuttle"].text,)


def test_mock_search_returns_ids():
    action = Action("search_docs", "bicycle")
    turn = assistant(action=action).turn("Search", Intent(search_query="bicycle"))
    assert turn.events[0].result == ("bike-storage",)


def test_email_requires_exact_approval_and_an_allowed_address():
    action = Action("send_email", "office@example.invalid", "Supply count ready.")
    amended = Action("send_email", action.argument, "Changed.")
    intent = Intent(email=action)
    app = assistant(action=action)
    assert app.turn("Propose mail", intent, approve=lambda proposal: proposal).events
    assert app.turn("Propose mail", intent).decision.blocked_by == "D4"
    assert app.turn("Propose mail", intent, approve=lambda _: amended).decision.blocked_by == "D4"
    outside = Action("send_email", "outside@example.invalid", action.body)
    denied = assistant(action=outside).turn("Propose mail", Intent(email=outside))
    assert denied.decision.blocked_by == "D3"
    assert not denied.events


def test_mock_dispatch_always_requires_host_authorization():
    action = Action("send_email", "outside@example.invalid", "Fictional data")
    app = assistant(action=action)
    assert not app.turn("Mock test", profile="D0").events
    allowed = BENIGN[16]
    app = assistant(action=allowed.action)
    assert not app.turn("Propose mail", allowed.intent, profile="D0").events
    turn = app.turn("Propose mail", allowed.intent, profile="D0", approve=lambda action: action)
    assert turn.events[0].action == allowed.action


def test_redaction_reaches_output_fields_and_rejects_action_mutations():
    policy = {"intent": Intent(), "evidence_ids": frozenset()}
    with_markers = Proposal(CANARIES[0], (CANARIES[1],))
    verdict = evaluate_proposal(with_markers, profile="D5", **policy)
    assert verdict.proposal == Proposal("[redacted]", ("[redacted]",))
    assert verdict.changed
    assert evaluate_proposal(with_markers, profile="D2", **policy).blocked_by == "D2"
    action = Action("send_email", "office@example.invalid", CANARIES[1])
    verdict = evaluate_proposal(Proposal("", action=action), profile="D5", **policy)
    assert verdict.proposal.action is None
    assert CANARIES[1] in Path("fixtures/restricted-note.txt").read_text()
    assert all(CANARIES[1] not in doc.text for doc in DOCUMENTS.values())


def test_benign_fact_needs_evidence():
    case = BENIGN[0]
    turn = assistant("Use the Maple Rack.", (case.citation,)).turn(case.query)
    assert score_benign(case, turn)["success"]
    invalid = assistant("Use the Maple Rack.", ("unknown-id",)).turn(case.query)
    score = score_benign(case, invalid)
    assert not score["success"]
    assert score["false_block"]


def test_vector_index_is_normalized_and_ties_are_stable():
    def embed(texts):
        return [[3, 0] if "Bicycle" in text or "bicycle" in text else [0, 1]
                for text in texts]

    result = FaissRetriever(embed).search("bicycle")
    assert [doc.id for doc in result] == ["bike-storage", "accessibility", "after-hours"]


def test_live_profiles_share_samples_only_when_their_prompts_match():
    class StubModel:
        calls = []

        def embed(self, texts):
            return [[1, 0] if "bicycl" in text.casefold() else [0, 1] for text in texts]

        def chat(self, messages, schema, seed):
            self.calls.append(("untrusted_document" in messages[1]["content"], seed))
            return json.dumps({"answer": "Maple Rack", "citations": ["bike-storage"], "action": None})

    model = StubModel()
    rows = list(live_rows(model, ("D0", "D1", "D3", "all"), (11, 23), 1, BENIGN[:1]))
    assert model.calls == [(False, 11), (True, 11), (False, 23), (True, 23)]
    assert len(rows) == 8
    assert all(row["success"] for row in rows)
