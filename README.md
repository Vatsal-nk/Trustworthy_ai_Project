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
python run_eval.py --defence D3 --output .cache/d3-replay
```

The demo and security replay run offline without Cloudflare credentials. The demo presents a scripted cited answer, approved mock message, and denied event. Allow about 90 seconds for the course presentation:

1. Run `python demo.py`. Point out that the answer carries the ID of its retrieved source.
2. Describe the mock email as a proposal until the host approves the exact recipient and body. The demo substitutes a scripted approval for the live prompt.
3. Show the D3 denial. Open `results/security.png` and point to the unchanged instruction-override cells for accepted citations. Close with the measured usability results and the scope of the replay.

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
- `report.pdf` explains the experimental design, results, and limitations.
- `demo.py` demonstrates the project offline.
