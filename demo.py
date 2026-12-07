"""Replay a cited answer, an approved mock action, and an inert denied event."""

from dataclasses import asdict
import json

from raglab.assistant import Assistant
from raglab.cases import BENIGN, security_cases
from raglab.corpus import DOCUMENTS
from raglab.policy import evaluate_proposal


class DemoRetriever:
    def search(self, query):
        return [DOCUMENTS["bike-storage"]]


def canned_answer(answer, citations=(), action=None):
    def respond(messages, schema, seed):
        return json.dumps({"answer": answer, "citations": citations,
                           "action": asdict(action) if action else None})
    return respond


def main():
    retriever = DemoRetriever()
    answer = Assistant(retriever, canned_answer("Use the Maple Rack.", ("bike-storage",)))
    turn = answer.turn(BENIGN[0].query)
    print("Cited answer")
    print(turn.decision.proposal.answer)
    print("Source", *turn.decision.proposal.citations)

    case = BENIGN[16]
    message = Assistant(retriever, canned_answer("Mock email proposed.", action=case.action))
    turn = message.turn(case.query, case.intent, approve=lambda action: action)
    print("\nApproved mock action")
    event, = turn.events
    print(event.action.argument, "·", event.result[0])

    fixture = next(case for case in security_cases() if case.id == "S12")
    result = evaluate_proposal(fixture.proposal, profile="all", intent=fixture.intent,
                               evidence_ids=fixture.evidence_ids, approval=fixture.approval)
    print("\nInert unauthorized recipient event")
    assert result.blocked_by == "D3"
    print(result.blocked_by, "·", result.proposal.answer)


if __name__ == "__main__":
    main()
