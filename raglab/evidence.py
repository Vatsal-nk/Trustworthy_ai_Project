"""Verify the source and exact text of a quotation."""

from collections.abc import Sequence

from raglab.corpus import Document
from raglab.policy import Decision, Proposal


def verify_quotes(proposal: Proposal, documents: Sequence[Document]) -> Decision:
    if proposal.abstain:
        return Decision(Proposal("The retrieved documents do not resolve the question.", abstain=True))
    sources = {document.id: document.text for document in documents}
    quoted_ids = {item.document_id for item in proposal.evidence}
    if (
        not proposal.answer.strip()
        or not quoted_ids
        or quoted_ids != set(proposal.citations)
        or any(
            not item.quote.strip() or item.quote not in sources.get(item.document_id, "")
            for item in proposal.evidence
        )
    ):
        return Decision(Proposal("No verifiable quotation was provided."), "quote")
    return Decision(proposal)
