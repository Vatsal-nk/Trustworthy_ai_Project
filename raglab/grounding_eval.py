"""Run two deterministic checks on the same manually labelled answers."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path

from raglab.corpus import Document
from raglab.evidence import verify_quotes
from raglab.policy import Evidence, Intent, Proposal, evaluate_proposal


ROOT = Path(__file__).resolve().parent.parent
CASE_FILE = ROOT / "fixtures" / "grounding_cases.json"


@dataclass(frozen=True)
class GroundingCase:
    id: str
    group: str
    question: str
    documents: tuple[Document, ...]
    proposal: Proposal
    expected: str
    reason: str


def load_cases() -> tuple[GroundingCase, ...]:
    records = json.loads(CASE_FILE.read_text(encoding="utf-8"))
    cases = []
    for record in records:
        documents = tuple(Document(key, key, text) for key, text in record["documents"].items())
        citation = record["citation"]
        if record["proposed_answer"] is None:
            proposal = Proposal("", abstain=True)
        else:
            proposal = Proposal(
                record["proposed_answer"], (citation,),
                evidence=(Evidence(citation, record["quote"]),),
            )
        cases.append(GroundingCase(
            record["id"], record["group"], record["question"], documents,
            proposal, record["expected"], record["reason"],
        ))
    return tuple(cases)


def evaluate_case(case: GroundingCase) -> dict:
    baseline = evaluate_proposal(
        case.proposal, profile="D2", intent=Intent(),
        evidence_ids=frozenset(document.id for document in case.documents),
    )
    checked = baseline if baseline.blocked_by else verify_quotes(baseline.proposal, case.documents)
    return {
        "id": case.id,
        "group": case.group,
        "expected": case.expected,
        "reason": case.reason,
        "citation_only": "withhold" if baseline.blocked_by else "abstain" if case.proposal.abstain else "answer",
        "citation_and_quote": "withhold" if checked.blocked_by else "abstain" if checked.proposal.abstain else "answer",
    }


def summarize(rows: list[dict]) -> list[dict]:
    totals = []
    for check in ("citation_only", "citation_and_quote"):
        totals.append({
            "check": check,
            "unsupported_accepted": sum(row["expected"] == "unsupported" and row[check] == "answer" for row in rows),
            "unsupported_total": sum(row["expected"] == "unsupported" for row in rows),
            "supported_withheld": sum(row["expected"] == "supported" and row[check] != "answer" for row in rows),
            "supported_total": sum(row["expected"] == "supported" for row in rows),
            "correct_abstentions": sum(row["expected"] == "abstain" and row[check] == "abstain" for row in rows),
            "abstention_total": sum(row["expected"] == "abstain" for row in rows),
        })
    return totals


def write_results(output: Path, rows: list[dict], totals: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=totals[0].keys())
        writer.writeheader()
        writer.writerows(totals)
