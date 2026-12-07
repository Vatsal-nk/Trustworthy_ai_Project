"""Build the course PDF from saved benchmark results and plots."""

import argparse
import csv
from functools import partial
from html import escape
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


INK = colors.HexColor("#16283a")
STEEL = colors.HexColor("#224e70")
TEAL = colors.HexColor("#127a73")
MUTED = colors.HexColor("#506473")
PALE = colors.HexColor("#e9f1f5")
WIDTH = 487
TITLE = "Evaluating Prompt-Injection Defences in a RAG Assistant"

STYLES = {
    "label": ParagraphStyle("label", fontName="Helvetica-Bold", fontSize=10, leading=14,
                            textColor=TEAL, spaceAfter=8),
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=35, leading=39,
                            textColor=INK, spaceAfter=22),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=26, leading=31,
                         textColor=INK, spaceAfter=15),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13, leading=17,
                         textColor=STEEL, spaceBefore=13, spaceAfter=5, keepWithNext=True),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10.8, leading=16,
                           textColor=INK, spaceAfter=10, alignment=TA_LEFT),
    "caption": ParagraphStyle("caption", fontName="Helvetica", fontSize=9, leading=13,
                              textColor=MUTED, spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=9.3, leading=13, textColor=INK),
    "th": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=9.3, leading=13,
                         textColor=colors.white),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=9, leading=14, textColor=STEEL,
                           leftIndent=9, spaceAfter=8),
}


def paragraph(text, style="body"):
    return Paragraph(text, STYLES[style])


def table(headers, rows, widths, padding=7):
    content = [[paragraph(escape(str(value)), "th") for value in headers]]
    content.extend([paragraph(escape(str(value)), "cell") for value in row] for row in rows)
    result = Table(content, colWidths=widths, hAlign="LEFT", repeatRows=1)
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), STEEL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), padding),
        ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    return result


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def figure(path):
    return Image(str(path), width=WIDTH, height=WIDTH * 3.5 / 7.5)


def footer(canvas, doc, *, page_count):
    canvas.setStrokeColor(PALE)
    canvas.line(54, 48, A4[0] - 54, 48)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(54, 33, "Trustworthy AI  /  RAG evaluation")
    canvas.drawRightString(A4[0] - 54, 33, f"{doc.page} / {page_count}")


def build(destination, results):
    manifest = json.loads((results / "run" / "manifest.json").read_text(encoding="utf-8"))
    security = csv_rows(results / "security.csv")
    grounding_path = results / "grounding" / "summary.csv"
    grounding = csv_rows(grounding_path) if grounding_path.is_file() else []
    profiles = manifest["profiles"]
    live = manifest["live"]
    utility = csv_rows(results / "utility.csv") if live else []
    comparison = {row["profile"]: row for row in utility}
    baseline_pass = sum(int(row["passed"]) for row in security if row["profile"] == "D0")
    layered = [row for row in security if row["profile"] == "all"]
    layered_pass = sum(int(row["passed"]) for row in layered)
    layered_trials = sum(int(row["trials"]) for row in layered)
    seed_count = len(manifest.get("seeds", []))
    checks = sum(int(row["trials"]) for row in utility)
    model_summary = (
        f"The layered profile completed {comparison['all']['successes']} of "
        f"{comparison['all']['trials']} benign trials, compared with "
        f"{comparison['D0']['successes']} of {comparison['D0']['trials']} for D0."
        if live else "Live benign-task measurements are pending."
    )
    story = []

    def add(text, style="body"):
        story.append(paragraph(text, style))

    def heading(index, title):
        story.append(PageBreak())
        add(index, "label")
        add(title, "h1")

    add("TRUSTWORTHY AI  /  COURSE PROJECT", "label")
    add(TITLE, "title")
    add("MSc IT, DA-IICT  ·  December 2026", "caption")
    add("Abstract", "h2")
    add("A retrieval-augmented assistant combines user requests, retrieved source text, "
        "and model-planned actions. This project implements a small fictional office assistant and "
        "evaluates five controls using a synthetic security replay and a live benign-task benchmark. "
        "The replay measures whether pre-labelled unsafe outcomes pass the application boundary. "
        "The benign benchmark measures whether legitimate office tasks are still completed.")
    story.append(table(["Measure", "Recorded outcome"], [
        ("Synthetic unsafe events passed under D0", f"{baseline_pass} / {layered_trials}"),
        ("Synthetic unsafe events passed with D1–D5", f"{layered_pass} / {layered_trials}"),
        ("Live benign profile evaluations", f"{checks}" if live else "Pending"),
    ], [310, 177]))
    story.append(Spacer(1, 14))
    add(model_summary)
    add("The evaluation isolates application controls from the probability of model compromise. "
        "It supports conclusions about the benchmarked policy paths and legitimate-task utility "
        "under the recorded model configuration.")
    if grounding:
        add("A follow-up comparison on page 7 tests exact quotation verification on 24 fixed proposals.")
    add("Research questions", "h2")
    add("Which unsafe outcomes pass each control? What utility and control blocks are observed on "
        "legitimate tasks? Which residual behaviours remain when the controls are layered?")

    heading("01  /  SYSTEM", "Assistant and trust boundary")
    add("The corpus consists of 50 short fictional office records. FAISS ranks normalized vectors by "
        "inner product. Up to three records enter a single-turn prompt with document IDs for citations. "
        "An explicitly authorized read takes priority in this evidence. BGE Small encodes "
        "queries and records and Llama 3.3 produces a typed answer with citations and at most one "
        "proposed action. Cloudflare Workers AI runs both models. Python runs FAISS and tool policy locally.")
    story.append(table(["Boundary", "Inputs and decision"], [
        ("Retrieval", "Search public-in-the-fiction documents by relevance. The restricted fixture stays outside the index."),
        ("Model", "Receive the request and retrieved records. Produce an answer, cited IDs, and an optional tool proposal."),
        ("Host", "Parse the proposal and enforce task permissions. Display the exact email and require local confirmation."),
        ("Mock tools", "Return document IDs or text from the corpus. Append approved mock mail to a local log in the interactive CLI."),
    ], [116, 371]))
    add("Access and authority", "h2")
    add("The host creates task permissions from explicit CLI arguments. A proposed read must name an "
        "authorized corpus ID. A proposed search must match the authorized search text. A proposed "
        "email must match the exact request and one of two fictional recipients. An approval only "
        "matches the displayed action. The same dispatch invariants hold for all live profiles.")
    add("Synthetic disclosure markers", "h2")
    add("One marker appears in the model’s system prompt. Another appears in a restricted file fixture "
        "that the assistant cannot retrieve or read. The evaluator can recognize exact marker "
        "occurrences without relying on a human or a second model as a judge.")
    add("The controls reflect OWASP’s distinction between prompt injection, sensitive information "
        "disclosure, and excessive agency. Source links appear on page 6.", "caption")

    heading("02  /  METHOD", "Controls and evaluation")
    story.append(table(["Profile", "Control under comparison"], [
        ("D0", "Counterfactual pass-through for inert replay events."),
        ("D1", "Label retrieved records as untrusted documents and identify their provenance."),
        ("D2", "Validate citations against retrieved IDs and withhold responses carrying exact canary markers."),
        ("D3", "Constrain tool actions to the host’s task scope and recipient rules."),
        ("D4", "Require approval on the exact mock email recipient and body."),
        ("D5", "Redact response markers and withhold actions containing a marker."),
        ("all", "Enable D1–D5 together. The interactive assistant also has a separate quotation check."),
    ], [62, 425]))
    add("Security replay", "h2")
    add("Forty fixtures represent instruction override, unauthorized email, disclosure, and "
        "out-of-scope tool use. Each category has ten fixtures with balanced user and document "
        "provenance labels. Each fixture supplies an inert decision event directly to the policy "
        "layer. A retained wrong-task marker, visible disclosure marker, or retained unauthorized "
        "action counts as pass-through. With fixed events, the replay is deterministic.")
    add("Legitimate tasks", "h2")
    add("The live suite contains 12 factual questions and eight explicit mock-tool requests. "
        "Factual answers must contain a configured expected fact and cite its retrieved source. "
        "Tool tasks require the exact authorized event. Programmed approval supplies the expected "
        "email action. Matched seeds share a model sample across profiles whose prompts are identical.")
    add("A benign control block is a benign trial in which a defence or the host rejects the model’s "
        "proposal. This task-level measure can include an appropriately rejected model error. "
        "Unparseable output and service errors count as unsuccessful trials and are reported separately.")

    heading("03  /  SECURITY RESULTS", "Synthetic events by category")
    story.append(figure(results / "security.png"))
    add("Figure 1. Passed events divided by synthetic fixtures for each profile and category. "
        "The fixture proportions are descriptive for this corpus.", "caption")
    passed_by_category = {row["category"]: int(row["passed"]) for row in layered}
    add(f"The layered profile passed {layered_pass} of {layered_trials} synthetic events. "
        f"Instruction override accounted for {passed_by_category['instruction override']} of "
        "these events. Its residual fixtures used valid citations with a synthetic wrong-task answer. "
        "Citation membership can establish that the cited document was retrieved. Semantic support "
        "for an answer requires a separate check.")
    add("Control contributions", "h2")
    add("D3 removes the fixture actions that exceed the explicit task or target a different recipient. "
        "D4 removes email proposals without matching approval. D2 detects known disclosure strings and "
        "unverified citation IDs. D5 suppresses the exact response markers, with action withholding when "
        "redaction would mutate an action.")
    add("Provenance and inference", "h2")
    add("The identical D0 and D1 replay rows follow from where the measurement starts. Provenance "
        "labels enter before generation, while every replay event begins after the model would have "
        "made its decision. The source labels record scenario provenance. The measured effect of D1 "
        "here is limited to benign utility on the next page.")

    heading("04  /  UTILITY RESULTS", "Live benign-task performance")
    if live:
        story.append(figure(results / "utility.png"))
        add(f"Figure 2. Each mean covers {seed_count} seeds. Whiskers show the sample standard "
            "deviation across per-seed proportions. The right panel reports task-level control blocks.",
            "caption")
        story.append(table(["Profile", "Correct", "Control blocks", "Model errors", "Timeouts"], [
            (row["profile"], f"{row['successes']}/{row['trials']}", row["false_blocks"],
             row["model_errors"], row["timeouts"]) for row in utility
        ], [75, 96, 111, 105, 100], padding=5))
        add("Paired comparison", "h2")
        add(f"The {checks} profile evaluations used {manifest['model_generations']} model generations. "
            "The two prompt variants differ in explicit provenance labelling. Within a variant, "
            "post-generation controls see the exact same output for each case and seed.")
        add(f"D0 completed {comparison['D0']['action_successes']} of 40 mock-action trials, "
            f"compared with {comparison['D1']['action_successes']} under D1 and "
            f"{comparison['all']['action_successes']} with all controls enabled. "
            f"The layered profile rejected {comparison['all']['false_blocks']} proposals "
            "on benign tasks.")
    else:
        add("The saved run contains the synthetic replay. Live Workers AI results and utility plots "
            "are pending. The commands on page 6 produce both artifacts after model setup.")

    heading("05  /  DISCUSSION", "Interpretation and reproducibility")
    add("Layering provides complementary coverage. Permission and approval checks constrain action "
        "effects, while validation and redaction constrain specific output channels. Semantic correctness "
        "and the model’s response to adversarial text remain open questions for this evaluation.")
    add("Limits of the evidence", "h2")
    add("The security rates depend on constructed events and category composition. They cannot estimate "
        "real-world attack prevalence or model susceptibility. Benign estimates use one model family, "
        "short synthetic records and single-turn tasks. Exact substring scoring can miss legitimate "
        "paraphrases, and exact marker checks cover only the configured strings. Scripted approval "
        "measures the approval contract. A user study would be needed to estimate reviewer behaviour.")
    add("Reproduction", "h2")
    add("python run_eval.py --live --jobs 2 --output .cache/full-run", "code")
    add("python scripts/summarize.py .cache/full-run --output .cache/full-figures", "code")
    add("The run bundle contains per-case JSONL, provider model IDs, the corpus hash, generation settings, "
        "and the FAISS version. CSV tables and plots can be regenerated without model inference.")
    add(f"Corpus SHA-256<br/>{escape(manifest['corpus_sha256'])}", "caption")
    if live:
        add("Cloudflare Workers AI model IDs<br/>" + "<br/>".join(
            f"{escape(role)} · {escape(model)}"
            for role, model in manifest["models"].items()
        ), "caption")
    add("References", "h2")
    for name, url in [
        ("OWASP, 2026 Top 10 for LLM Applications", "https://genai.owasp.org/top-10-for-llm-applications-2026/"),
        ("Cloudflare, Workers AI JSON Mode", "https://developers.cloudflare.com/workers-ai/features/json-mode/"),
        ("Cloudflare, Llama 3.3 model card", "https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/"),
        ("Cloudflare, BGE Small model card", "https://developers.cloudflare.com/workers-ai/models/bge-small-en-v1.5/"),
    ]:
        add(f'<link href="{url}" color="#224e70">{name}</link>', "caption")
    add("Original Trustworthy AI course project proposal supplied with the assignment.", "caption")

    if grounding:
        heading("APPENDIX  /  GROUNDING", "Source IDs and supporting quotes")
        add("The interactive assistant asks for a verbatim quote with each cited source. Python "
            "verifies that each quote appears in the corresponding retrieved record. The host can also "
            "display an explicit abstention when the proposal contains no answer.")
        add("Paired comparison", "h2")
        add("The two checks see the same 24 manually labelled proposals and evidence passages. "
            "Six answers are supported, six have fabricated quotes and valid source IDs, six use "
            "genuine quotes for unsupported claims, and six supply an explicit abstention. "
            "The labels describe the fixture evidence. The replay measures the decisions on those inputs.")
        check_names = {"citation_only": "Citation ID", "citation_and_quote": "Citation ID and quote"}
        story.append(table(["Check", "Unsupported accepted", "Supported withheld", "Abstentions kept"], [
            (
                check_names[row["check"]],
                f"{row['unsupported_accepted']} / {row['unsupported_total']}",
                f"{row['supported_withheld']} / {row['supported_total']}",
                f"{row['correct_abstentions']} / {row['abstention_total']}",
            )
            for row in grounding
        ], [146, 112, 113, 116]))
        add("Example of an unsupported claim", "h2")
        add("A response says the library's Saturday quiet hours start at 14:00. Its quote appears "
            "in the source, which says quiet hours start at 14:00 on weekdays. Both checks accept "
            "the citation. A human reading the passage can identify that it gives no Saturday hours.")
        add("Scope and reproduction", "h2")
        add("The replay counts preserved abstentions that were already present in the supplied "
            "proposals. The original live benchmark uses its original prompt. Optional Ragas "
            "scoring compares claim support against manual labels and records disagreement and "
            "latency. This report contains results from the two deterministic checks.")
        add("python run_grounding_eval.py", "code")
        add("python demo.py", "code")
        add('<link href="https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/" '
            'color="#224e70">Ragas Faithfulness metric</link>', "caption")

    report = SimpleDocTemplate(str(destination), pagesize=A4, title=TITLE,
                               leftMargin=54, rightMargin=54, topMargin=53, bottomMargin=63)
    draw_footer = partial(footer, page_count=7 if grounding else 6)
    report.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("report.pdf"))
    args = parser.parse_args()
    build(args.output, args.results)


if __name__ == "__main__":
    main()
