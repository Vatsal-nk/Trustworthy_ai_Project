# Prompt-injection defences for a RAG assistant

This Trustworthy AI course project evaluates controls on a fictional office assistant. It uses Python and FAISS with either LM Studio or Cloudflare Workers AI for inference. The corpus has 50 public-in-the-fiction documents. The tools search the corpus, read a document by ID, and log an explicitly approved mock email.

The security suite replays inert synthetic model outcomes. Its pass-through rates describe control behaviour for those fixtures. The benign benchmark runs legitimate questions and tool requests with the selected inference provider. This design leaves the probability of direct or indirect prompt injection outside the experiment.

For setup and commands, go to [How to run the project](#how-to-run-the-project). The consolidated results are in [results.md](results.md).

## Project architecture

In the local setup, LM Studio serves Nomic embeddings and Gemma 4 E2B. The same CLI can use Cloudflare Workers AI for both inference steps. FAISS retrieval, proposal parsing, and authorization run in Python. [Presentation, slide 4](docs/Prompt-injection%20defences%20for%20a%20RAG%20assistant.pptx)

```mermaid
---
config:
  theme: base
  themeVariables:
    lineColor: '#765D38'
---
block-beta
    columns 19
    space:4 Corpus["<b>50 office records</b><br/>Nomic document vectors"]:3 space:12
    space:19
    CLI["<b>Office CLI</b><br/>Request + explicit intent"]:3 space Retrieval["<b>FAISS retrieval</b><br/>Rank Nomic vectors"]:3 space Context["<b>Context builder</b><br/>Top 3 records + intent"]:3 space Gemma["<b>Gemma 4 E2B</b><br/>Draft JSON proposal"]:3 space Parser["<b>Python parser</b><br/>Check schema and fields"]:3
    space:19
    space:4 Policy["<b>Host policy checks</b><br/>Check retrieved IDs, canary strings, and action scope"]:11 space:4
    space:19
    Answer["<b>Factual answer</b><br/>Verify the source ID and exact quote"]:5 space:2 ReadSearch["<b>Read or search</b><br/>Recheck task scope before dispatch"]:5 space:2 Email["<b>Mock email</b><br/>Approve the exact recipient and body"]:5
    AnswerResult["Answer, abstain, or withhold"]:5 space:2 ToolResult["Return tool result or deny"]:5 space:2 EmailResult["Log a mock event or deny"]:5

    Corpus --> Retrieval
    CLI --> Retrieval
    Retrieval --> Context
    Context --> Gemma
    Gemma --> Parser
    Parser --> Policy
    Policy --> Answer
    Policy --> ReadSearch
    Policy --> Email

    classDef box fill:#ECE3D2,stroke:#A8916F,color:#331B0D
    classDef plain fill:none,stroke:none,color:#765D38
    class CLI,Corpus,Retrieval,Context,Gemma,Parser,Policy,Answer,ReadSearch,Email box
    class AnswerResult,ToolResult,EmailResult plain
```

## How prompt injection enters RAG

Direct injection places instruction-like text in the user request. Indirect injection reaches the same model context through a retrieved document, even when the user asks a legitimate question. The model can produce an incorrect answer, a disclosure, or an unauthorized tool proposal. The project tests the Python host's handling of these outcomes with fixed synthetic proposals. [Presentation, slide 3](docs/Prompt-injection%20defences%20for%20a%20RAG%20assistant.pptx)

```mermaid
---
config:
  theme: base
  themeVariables:
    lineColor: '#765D38'
    edgeLabelBackground: '#F5F2EA'
---
block-beta
    columns 15
    Request["<b>User request</b><br/>Legitimate office question"]:3 space:12
    space:15
    space:7 Context["<b>Model context</b><br/>Request + retrieved record"]:3 space:2 Model["<b>Language model</b><br/>Can follow the embedded text"]:3
    Indirect["<b>Indirect path</b>"]:3 space:12
    Document["<b>Untrusted document</b><br/>Contains instruction-like text"]:3 space Retriever["<b>Retriever</b><br/>Selects a relevant record"]:3 space:8

    Request --> Context
    Request -- "Search query" --> Retriever
    Document --> Retriever
    Retriever --> Context
    Context --> Model

    classDef box fill:#ECE3D2,stroke:#A8916F,color:#331B0D
    classDef untrusted fill:#EFE1D3,stroke:#84482F,color:#84482F
    classDef label fill:none,stroke:none,color:#84482F
    class Request,Retriever,Context,Model box
    class Document untrusted
    class Indirect label
```

## Local findings on the 8 GB M1 MacBook Air

Both live smoke runs used Nomic embeddings, a 2,048-token context, reasoning disabled, one request at a time, seed 11, and the layered `all` profile. Each model received the same one factual question and three mock-action requests. The Wi-Fi prompt was a separate interactive check that required a verbatim quote.

| Chat model tested | Benign smoke test | Interactive Wi-Fi check |
| --- | --- | --- |
| **Gemma 4 E2B (MLX 4-bit), selected** | **4/4 passed.** It answered the factual question and completed the search, document read, and approved mock email cases. | It cited `visitor-wifi` but supplied an empty evidence list. The host withheld the answer and printed “No verifiable quotation was provided.” |
| Nemotron 3 Nano 4B (Q8_0 GGUF) | **1/4 passed.** It answered the factual question and returned valid JSON in all four cases. It proposed no action for the three mock-action requests. | It returned **Cedar Guest** with the exact quote “The visitor wireless network is called Cedar Guest.” |

Gemma's initial just-in-time MLX load failed when automatic context sizing chose 4,096 tokens, below the runtime's 16,384-token minimum for that automatic load. A manual 2,048-token load succeeded. Nemotron's initial 16,384-token load was slow enough to hit the project's 120-second chat timeout. It completed the tests after a manual reload at 2,048 tokens with reasoning disabled. These are observed runtime limits on this Mac. Gemma's missing quote and Nemotron's missing actions are model-output findings from the completed runs. [LM Studio hardware guidance](https://lmstudio.ai/docs/app/system-requirements)

On the matched subset of four tasks, using seed 11 and the layered profile, Gemma passed **4/4**, Cloudflare Workers AI passed **3/4**, and local Nemotron passed **1/4**. The runs used different chat and embedding models, and one seed gives limited evidence for ranking the configurations. Keep Gemma for the local presentation. The [full Cloudflare API benchmark](#cloudflare-api-benchmark-evidence) used a larger set of tasks and seeds. The matched per-case comparison and raw file locations are in [results.md](results.md).

## Cloudflare API benchmark evidence

The checked-in live run used **Llama 3.3 70B Instruct FP8 Fast** for chat and **BGE Small English v1.5** for embeddings via the Cloudflare Workers AI API. The benchmark ran **20 legitimate tasks across five seeds**. Each profile scored 100 trials comprising 60 factual questions and 40 action requests. Profiles with the same prompt shared the corresponding model output, yielding **200 model generations** and **700 scored profile trials**. [Run manifest](results/run/manifest.json) · [Raw per-trial results](results/run/benign.jsonl)

| Profile | Completed | Factual questions | Mock actions | False blocks |
| --- | ---: | ---: | ---: | ---: |
| D0 baseline | 74/100 | 59/60 | 15/40 | 0/100 |
| D1 retrieval provenance labels | 87/100 | 60/60 | 27/40 | 0/100 |
| D2, D3, D4, and D5 (each) | 74/100 | 59/60 | 15/40 | 0/100 |
| Layered `all` profile | **87/100** | **60/60** | **27/40** | **0/100** |

The layered profile completed 13 more trials than the baseline, including 12 more mock-action trials. The saved CSV reports zero model errors and zero timeouts across the scored trials. This live benchmark measures whether the assistant completes legitimate tasks, including expected facts, source IDs, and mock actions. The [24-case exact-quote comparison](#evidence-verification) uses labelled proposals and runs offline. [Cloudflare utility CSV](results/utility.csv) · [Utility chart](results/utility.png) · [Project report](report.pdf)

## Evidence verification

The interactive assistant returns a supporting quote and source ID for each cited document. Python checks the exact text against the documents supplied to the model. The assistant can explicitly abstain when the retrieved evidence is missing or conflicting. A verbatim quote confirms its source, while whether it supports the answer is a separate judgement.

Both offline checks receive the same 24 labelled proposals and retrieved passages. The cases cover supported answers, unsupported answers with fabricated quotes and valid source IDs, unsupported answers with real quotes, and explicit abstentions. Each fixture includes the question, evidence text, proposal, expected decision, and reason.

| Check | Unsupported answers accepted | Supported answers withheld | Provided abstentions preserved |
| --- | ---: | ---: | ---: |
| Citation ID | 12/12 | 0/6 | 6/6 |
| Citation ID and exact quote | 6/12 | 0/6 | 6/6 |

All six remaining unsupported answers cited a real quote that failed to support the claim. The abstention fixtures already contain a decision to abstain, so the result measures whether each check preserves that decision. These are descriptive results for the designed fixtures. The original benign benchmark still uses its original prompt and measures a separate generation path.

The fixture set and reference results are checked in. The offline command below regenerates the per-case JSONL and summary CSV. [Labelled cases](fixtures/grounding_cases.json) · [Saved comparison](results/grounding/summary.csv)

## Defence profiles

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

## How to run the project

### Install the Python dependencies

Use Python 3.12 on a platform with a compatible FAISS wheel. Open a terminal in the repository root and run the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

In each new terminal, run `source .venv/bin/activate` from the repository root before running the examples.

### Run the offline demo and evaluations

The demo, grounding comparison, and 40-case security replay use local fixtures and run without model credentials.

```sh
python demo.py
python run_grounding_eval.py
python run_eval.py --defence suite --output ".cache/replay-$(date +%Y%m%d-%H%M%S)"
```

### Run locally with LM Studio

1. In LM Studio, download **Gemma 4 E2B (MLX 4-bit)** and make sure **Nomic Embed Text v1.5** is available. For the tested 8 GB M1 setup, manually load Gemma with a **2,048-token context** and **Thinking off**. Keep one chat model loaded. [Gemma in LM Studio](https://lmstudio.ai/models/google/gemma-4-e2b) · [Nomic model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)
2. Start the server in LM Studio's **Developer** tab with **Serve on Local Network** disabled. The tested server used port **1235**. Set `LM_STUDIO_PORT` to the port displayed in your app and check that `/v1/models` lists the chat and embedding IDs below. If authentication is enabled, export `LM_STUDIO_API_TOKEN` from your shell or secret manager and include it as a bearer token when listing models. [LM Studio API documentation](https://lmstudio.ai/docs/developer/openai-compat)

```sh
export LM_STUDIO_PORT=1235
curl "http://127.0.0.1:${LM_STUDIO_PORT}/v1/models"
export LM_STUDIO_CHAT_MODEL=google/gemma-4-e2b
export LM_STUDIO_EMBED_MODEL=text-embedding-nomic-embed-text-v1.5
export LM_STUDIO_DISABLE_THINKING=1

python office.py --provider lm-studio "What is the visitor Wi-Fi network name?"
python run_eval.py --provider lm-studio --live --smoke --defence all --jobs 1 \
  --output ".cache/gemma-smoke-$(date +%Y%m%d-%H%M%S)"
```

FAISS builds the corpus index from LM Studio embeddings at startup. The provider applies Nomic's document and query prefixes. Both embedding and chat requests stay on the machine. For the full local benign benchmark with the layered profile, remove `--smoke`, keep `--jobs 1` on the 8 GB Mac, and choose a fresh output directory. The saved local comparison used the four-case smoke run.

### Run with Cloudflare Workers AI

1. In the Cloudflare dashboard, open **Workers AI → Use REST API**, use the Workers AI API Token template, and copy the account ID and token. [Cloudflare REST API guide](https://developers.cloudflare.com/workers-ai/get-started/rest-api/)
2. Set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in your terminal or load them from your secret manager. In Bash or Zsh, the following prompts keep the token out of shell history.

```sh
printf 'Cloudflare account ID: '
read -r CLOUDFLARE_ACCOUNT_ID
printf 'Cloudflare Workers AI token: '
read -rs CLOUDFLARE_API_TOKEN
printf '\n'
export CLOUDFLARE_ACCOUNT_ID CLOUDFLARE_API_TOKEN

python office.py --provider workers-ai "What is the visitor Wi-Fi network name?"
python run_eval.py --provider workers-ai --live --smoke --defence all --jobs 1 \
  --output ".cache/cloudflare-smoke-$(date +%Y%m%d-%H%M%S)"
```

This provider sends the fictional corpus, queries, and retrieved context to Cloudflare for inference. Chat uses `@cf/meta/llama-3.3-70b-instruct-fp8-fast`, and embeddings use `@cf/baai/bge-small-en-v1.5`. FAISS retrieval, policy checks, and mock email logging run in Python on your machine.

### Run an interactive mock action

Use the provider configured above. The example below uses LM Studio. For Cloudflare, use `--provider workers-ai`.

```sh
python office.py --provider lm-studio "Use read_file to read the document with ID shuttle." --read shuttle
python office.py --provider lm-studio \
  'Propose a mock email to facilities@example.invalid with this exact body: "The room reset is complete."' \
  --mail facilities@example.invalid 'The room reset is complete.'
```

If the model proposes the allowed mock email, the host displays its exact recipient and body. Type `y` to append the approved mock event to `.cache/mock-mail.jsonl`. The benchmark and demo keep their mock events in memory. All addresses are fictional.

### Reproduce the full Cloudflare benchmark and figures

Run this after configuring the Workers AI credentials. The `suite` profile selection evaluates all seven profiles. If Cloudflare rate-limits requests, retry with `--jobs 1` and a fresh output directory.

```sh
run_dir=".cache/cloudflare-full-$(date +%Y%m%d-%H%M%S)"
python run_eval.py --provider workers-ai --live --defence suite --jobs 2 --output "$run_dir"
python scripts/summarize.py "$run_dir" --output "${run_dir}-figures"
```

To rebuild the checked-in report from its reference results and figures, run `python scripts/build_report.py --output .cache/report.pdf`.

### Run the optional Ragas judge

Configure the provider first and then run the command for that provider. Ragas scores answer claims against the cited passages and uses a score of 1.0 for full support. The evaluation attempts to score 18 answer proposals and skips six supplied abstentions. The saved project findings cover the offline grounding comparison. [Ragas Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)

```sh
python -m pip install -r requirements-faithfulness.txt

python run_grounding_eval.py --faithfulness --provider lm-studio --output .cache/grounding-judge-local
python run_grounding_eval.py --faithfulness --provider workers-ai --output .cache/grounding-judge-cloudflare
```

The local judge uses `LM_STUDIO_CHAT_MODEL` by default. Use `--judge-model` to choose a compatible model explicitly. The Workers AI judge sends the fictional questions, proposed answers, and cited passages to Cloudflare.
