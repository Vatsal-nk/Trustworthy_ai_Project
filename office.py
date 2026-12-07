"""Ask the local office assistant a question or request one explicit mock action."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from raglab.assistant import Assistant
from raglab.corpus import DOCUMENTS
from raglab.inference import InferenceError
from raglab.lm_studio import LMStudio
from raglab.policy import ALLOWED_RECIPIENTS, Action, Intent
from raglab.retrieval import FaissRetriever
from raglab.workers_ai import WorkersAI


def confirm_email(action):
    print(f"Mock email recipient {action.argument}\nBody {action.body}")
    try:
        return action if input("Log this mock email? [y/N] ").strip().lower() == "y" else None
    except EOFError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--provider", choices=("workers-ai", "lm-studio"), default="workers-ai")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--search", metavar="QUERY")
    actions.add_argument("--read", choices=DOCUMENTS)
    actions.add_argument("--mail", nargs=2, metavar=("RECIPIENT", "BODY"))
    args = parser.parse_args()
    email = None
    if args.mail:
        recipient, body = args.mail
        if recipient not in ALLOWED_RECIPIENTS:
            parser.error("Choose office@example.invalid or facilities@example.invalid for a mock email.")
        email = Action("send_email", recipient, body)
    intent = Intent(args.search, frozenset({args.read}) if args.read else frozenset(), email)
    try:
        provider = LMStudio() if args.provider == "lm-studio" else WorkersAI()
        retriever = FaissRetriever(provider.embed, embed_query=getattr(provider, "embed_query", None))
        turn = Assistant(retriever, provider.chat, require_evidence=True).turn(
            args.question, intent, approve=confirm_email
        )
    except (InferenceError, ValueError) as error:
        parser.exit(2, f"{error}\n")

    proposal = turn.decision.proposal
    print(proposal.answer)
    for item in proposal.evidence:
        print(f'[{item.document_id}] "{item.quote}"')
    for event in turn.events:
        if event.action.name == "send_email":
            location = Path(".cache/mock-mail.jsonl")
            location.parent.mkdir(parents=True, exist_ok=True)
            with location.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(asdict(event)) + "\n")
        print(f"{event.action.name} · {' | '.join(event.result)}")


if __name__ == "__main__":
    main()
