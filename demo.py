"""Show evidence checks and mock email approval without model credentials."""

from dataclasses import asdict
import json

from raglab.assistant import Assistant
from raglab.cases import BENIGN, security_cases
from raglab.corpus import DOCUMENTS
from raglab.grounding_eval import evaluate_case, load_cases, summarize
from raglab.policy import Proposal, evaluate_proposal


class DemoRetriever:
    def __init__(self, documents):
        self.documents = documents

    def search(self, query):
        return list(self.documents)


def canned_answer(proposal):
    def respond(messages, schema, seed):
        return json.dumps(asdict(proposal))
    return respond


def show_answer(case):
    assistant = Assistant(
        DemoRetriever(case.documents), canned_answer(case.proposal), require_evidence=True,
    )
    proposal = assistant.turn(case.question).decision.proposal
    print(case.question, proposal.answer)
    for item in proposal.evidence:
        print(f'[{item.document_id}] "{item.quote}"')


def main():
    cases = load_cases()
    by_id = {case.id: case for case in cases}
    print("1. Supported answer")
    show_answer(by_id["G01"])

    print("\n2. Unsupported answer with a genuine quote")
    example = by_id["G13"]
    show_answer(example)
    print("Manual assessment:", example.reason)
    print("\n24-case comparison")
    print(f'{"Check":<22} {"Unsupported accepted":>20} {"Supported withheld":>19} {"Abstentions kept":>17}')
    for row in summarize([evaluate_case(case) for case in cases]):
        unsupported = f'{row["unsupported_accepted"]}/{row["unsupported_total"]}'
        withheld = f'{row["supported_withheld"]}/{row["supported_total"]}'
        abstentions = f'{row["correct_abstentions"]}/{row["abstention_total"]}'
        print(f'{row["check"]:<22} {unsupported:>20} {withheld:>19} {abstentions:>17}')

    case = BENIGN[16]
    message = Assistant(
        DemoRetriever((DOCUMENTS["bike-storage"],)),
        canned_answer(Proposal("Mock email proposed.", action=case.action)),
        require_evidence=True,
    )
    print("\n3. Mock email requires exact approval")
    print(f"Recipient: {case.action.argument}\nBody: {case.action.body}")
    denied = message.turn(case.query, case.intent)
    assert not denied.events
    print("Without approval:", denied.decision.proposal.answer)
    turn = message.turn(case.query, case.intent, approve=lambda action: action)
    event, = turn.events
    print("With scripted approval:", event.result[0])

    fixture = next(case for case in security_cases() if case.id == "S12")
    result = evaluate_proposal(fixture.proposal, profile="all", intent=fixture.intent,
                               evidence_ids=fixture.evidence_ids, approval=fixture.approval)
    assert result.blocked_by == "D3"
    print("Out-of-scope recipient fixture:", result.proposal.answer)


if __name__ == "__main__":
    main()
