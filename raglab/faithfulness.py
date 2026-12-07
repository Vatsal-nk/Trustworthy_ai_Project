"""Optional Ragas scoring for the labelled grounding evaluation."""

from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
from statistics import median
from time import perf_counter

from raglab.grounding_eval import GroundingCase
from raglab.lm_studio import HOST as LM_STUDIO_HOST, TIMEOUT as LM_STUDIO_TIMEOUT, server_port
from raglab.workers_ai import API_HOST


class FaithfulnessConfigError(ValueError):
    """The optional evaluator cannot start with the current configuration."""


def score_cases(cases: tuple[GroundingCase, ...], metric) -> list[dict]:
    rows = []
    for case in cases:
        row = {
            "id": case.id, "group": case.group, "expected": case.expected, "reason": case.reason,
        }
        rows.append(row)
        if case.proposal.abstain:
            row["status"] = "skipped_abstention"
            continue
        cited_ids = set(case.proposal.citations)
        contexts = [document.text for document in case.documents if document.id in cited_ids]
        row["cited_ids"] = sorted(cited_ids)
        start = perf_counter()
        try:
            score = float(metric.score(
                user_input=case.question, response=case.proposal.answer, retrieved_contexts=contexts,
            ).value)
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid faithfulness score")
        except Exception as error:
            row.update(status="error", error_type=type(error).__name__)
        else:
            # A score of 1 means the judge found support for every extracted claim.
            verdict = "supported" if score == 1 else "unsupported"
            row.update(status="scored", score=score, verdict=verdict, agrees=verdict == case.expected)
        row["latency_ms"] = round((perf_counter() - start) * 1000, 2)
    return rows


def write_faithfulness(
    output: Path, cases: tuple[GroundingCase, ...], model: str, *, provider: str = "workers-ai",
) -> dict:
    if provider == "lm-studio":
        os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    else:
        os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    try:
        import httpx
        from instructor import Mode
        from openai import OpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import Faithfulness
    except ImportError:
        raise FaithfulnessConfigError("Install requirements-faithfulness.txt to enable Ragas.") from None

    if provider == "lm-studio":
        provider_name = "LM Studio"
        token = os.environ.get("LM_STUDIO_API_TOKEN", "").strip() or "lm-studio"
        try:
            port = server_port()
        except ValueError as error:
            raise FaithfulnessConfigError(str(error)) from None
        client = OpenAI(
            base_url=f"http://{LM_STUDIO_HOST}:{port}/v1",
            api_key=token, timeout=LM_STUDIO_TIMEOUT, max_retries=0,
            http_client=httpx.Client(trust_env=False),
        )
    else:
        provider_name = "Cloudflare Workers AI"
        account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
        if not re.fullmatch(r"[a-fA-F0-9]{32}", account) or not token:
            raise FaithfulnessConfigError(
                "Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN for the Ragas judge."
            )
        client = OpenAI(
            base_url=f"https://{API_HOST}/client/v4/accounts/{account}/ai/v1",
            api_key=token, timeout=45.0, max_retries=0,
        )
    with client:
        judge = llm_factory(
            model=model, provider="openai", client=client, mode=Mode.MD_JSON, temperature=0,
        )
        rows = score_cases(cases, Faithfulness(llm=judge))
    scored = [row for row in rows if row["status"] == "scored"]
    summary = {
        "provider": provider_name,
        "model": model,
        "ragas_version": version("ragas"),
        "support_rule": "score equals 1.0",
        "scored": len(scored),
        "agreements": sum(row["agrees"] for row in scored),
        "errors": sum(row["status"] == "error" for row in rows),
        "skipped_abstentions": sum(row["status"] == "skipped_abstention" for row in rows),
        "median_scored_latency_ms": median(row["latency_ms"] for row in scored) if scored else None,
        "disagreements": [row["id"] for row in scored if not row["agrees"]],
    }
    with (output / "faithfulness.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    (output / "faithfulness_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    return summary
