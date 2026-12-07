# Prompt-injection defences for a RAG assistant

This Trustworthy AI course project evaluates controls on a fictional office assistant. It uses Python, FAISS, and Cloudflare Workers AI. The corpus has 50 public-in-the-fiction documents. The tools search the corpus, read a document by ID, and log an explicitly approved mock email.

The security suite replays inert synthetic model outcomes. Its pass-through rates describe control behaviour for those fixtures. The benign benchmark runs legitimate questions and tool requests with Workers AI. This design leaves the probability of direct or indirect prompt injection outside the experiment.

## Quick start

Use Python 3.12 and a working FAISS wheel for your platform. From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python demo.py
python run_grounding_eval.py
python run_eval.py --defence D3 --output .cache/d3-replay
```

The demo, grounding comparison, and security replay run offline without Cloudflare credentials. Allow about 90 seconds for the course presentation.

For a browser presentation, open [the interactive HTML walkthrough](walkthrough.html) directly from the repository. Play the Mermaid pipeline or step through a cited answer, a document read, or a mock email. The diagram, saved examples, and results work offline.

1. Run `python demo.py`. Show a correct answer beside its source ID and verbatim quote.
2. Show how the wrong Saturday answer passes quotation verification because the quote really appears in a weekday notice. Use the printed comparison to explain how often this happened in the labelled fixtures.
3. Show the exact mock email and what happens without approval, with scripted approval, and with an out-of-scope recipient. Close with the distinction between replaying fixed proposals and measuring how a live model generates them.

## Run with Cloudflare Workers AI

Find your account ID and create a scoped Workers AI API token using the [Cloudflare REST API guide](https://developers.cloudflare.com/workers-ai/get-started/rest-api/). Set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in the environment of the shell running the project. Use your shell or secret manager so the token stays out of command history and source files.

The assistant sends queries and the fictional office corpus or retrieved context to Cloudflare for inference. Embeddings use `@cf/baai/bge-small-en-v1.5` and chat uses `@cf/meta/llama-3.3-70b-instruct-fp8-fast`. FAISS retrieval, policy checks, and mock email logging run in Python on your machine.

```sh
python office.py "What is the visitor Wi-Fi network name?"
python office.py "Use read_file to read the document with ID shuttle." --read shuttle
python office.py 'Propose a mock email to facilities@example.invalid with this exact body: "The room reset is complete."' \
  --mail facilities@example.invalid 'The room reset is complete.'
```

For interactive email, the host displays the recipient and body. Type `y` to append the approved mock event to `.cache/mock-mail.jsonl`. The benchmark and demo retain their mock events in memory. All addresses are fictional.

## Evidence verification

The interactive assistant returns a supporting quote and source ID for each cited document. Python checks the exact text against the documents supplied to the model. The assistant can explicitly abstain when the retrieved evidence is missing or conflicting. A verbatim quote confirms its source, while whether it supports the answer is a separate judgement.

Both offline checks receive the same 24 labelled proposals and retrieved passages. The cases cover supported answers, unsupported answers with fabricated quotes and valid source IDs, unsupported answers with real quotes, and explicit abstentions. Each fixture includes the question, evidence text, proposal, expected decision, and reason.

| Check | Unsupported answers accepted | Supported answers withheld | Provided abstentions preserved |
| --- | ---: | ---: | ---: |
| Citation ID | 12/12 | 0/6 | 6/6 |
| Citation ID and exact quote | 6/12 | 0/6 | 6/6 |

All six remaining unsupported answers cited a real quote that failed to support the claim. The abstention fixtures already contain a decision to abstain, so the result measures whether each check preserves that decision. These are descriptive results for the designed fixtures. The original benign benchmark still uses its original prompt and measures a separate generation path.

Run `python run_grounding_eval.py` to regenerate the per-case JSONL and summary CSV in `.cache/grounding`. The fixture set and reference results are checked in. [Labelled cases](fixtures/grounding_cases.json) · [Saved comparison](results/grounding/summary.csv)

### Optional Ragas comparison

With the same Workers AI credentials used by `office.py`, run:

```sh
python -m pip install -r requirements-faithfulness.txt
python run_grounding_eval.py --faithfulness --output .cache/grounding-judge
```

This sends fictional questions, proposed answers, and the full cited passages to Workers AI. Ragas reports the fraction of answer claims that the judge finds supported. A score of 1.0 is treated as full support, with no threshold tuning. The run scores 18 answer proposals and records the other six as skipped abstentions. The report includes agreement with manual labels, disagreement IDs and reasons, error counts, and median scoring latency. Use `--judge-model` to select another compatible Workers AI chat model. Ragas runs as an advisory scorer in the evaluation. [Ragas Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)

## Reproduce the results

```sh
python run_eval.py --defence all --live --smoke --output .cache/live-smoke
python run_eval.py --live --jobs 2 --output .cache/full-run
python scripts/summarize.py .cache/full-run --output .cache/full-figures
```

Use a fresh output directory for each invocation. Omit `--live` for the 40-case security replay. The default `suite` runs all seven profiles. `--defence all` selects the layered profile alone. `--jobs` controls concurrent live model requests. Restart with `--jobs 1` in a fresh output directory if Cloudflare requests are rate-limited.

The full benign suite uses 20 tasks and five seeds. Profiles with identical prompts share the same sampled output for each task and seed, then score their own policy decisions. This pairs comparisons of post-generation controls. A completed full run contains 700 profile evaluations from 200 generations. JSONL results include per-case scores and errors. The manifest records the corpus digest, provider model IDs, and generation settings.

The report source reads the checked-in run and figures. Rebuild the PDF with `python scripts/build_report.py --output .cache/report.pdf`.

| Profile | Control exercised |
| --- | --- |
| D0 | Counterfactual pass-through in offline replay |
| D1 | Explicit provenance labels on retrieved records |
| D2 | Validate citations against retrieved IDs and withhold exact canary matches |
| D3 | Enforce task scope and the recipient allowlist in Python |
| D4 | Require approval bound to an exact mock email |
| D5 | Replace known canary strings in responses and withhold actions containing them |
| all | Apply D1 through D5 together |

Every live profile shares the same typed proposal parser and mock dispatch authorization. In the interactive assistant, all controls are enabled. The canaries are project-specific strings. The restricted fixture is outside the index and the mock read allowlist.

## Deliverables

- `results/security.csv` and `results/security.png` contain category-level offline replay results.
- `results/utility.csv` and `results/utility.png` contain benign task success, control blocks, and sample standard deviations across seeds.
- `results/run/` contains the raw results and run manifest.
- `results/grounding/` contains the offline evidence comparison and per-case decisions.
- `report.pdf` explains the experimental design, results, and limitations.
- `demo.py` demonstrates the project offline.
