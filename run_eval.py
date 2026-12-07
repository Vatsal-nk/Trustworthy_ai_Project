"""Run the security replay and, optionally, the live benign benchmark."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

from raglab.cases import BENIGN
from raglab.evaluation import SEEDS, corpus_digest, live_rows, security_rows
from raglab.inference import InferenceError
from raglab.lm_studio import LMStudio
from raglab.policy import PROFILES, enabled
from raglab.workers_ai import WorkersAI


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for count, row in enumerate(rows, 1):
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            if count % 20 == 0:
                stream.flush()
                print(f"{path.stem}: {count} cases scored", flush=True)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--defence", choices=(*PROFILES, "suite"), default="suite")
    parser.add_argument("--live", action="store_true", help="Also evaluate legitimate tasks with the selected provider.")
    parser.add_argument("--provider", choices=("workers-ai", "lm-studio"), default="workers-ai")
    parser.add_argument("--smoke", action="store_true",
                        help="With --live, run four benign cases using one seed.")
    parser.add_argument("--output", type=Path, default=Path(".cache/eval"))
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    if args.smoke and not args.live:
        parser.error("--smoke requires --live")
    profiles = PROFILES if args.defence == "suite" else (args.defence,)
    try:
        args.output.mkdir(parents=True)
    except FileExistsError:
        parser.error("Output path already exists. Choose a fresh --output directory.")
    metadata = {"profiles": profiles, "corpus_sha256": corpus_digest(), "security_mode": "inert replay"}
    write_rows(args.output / "security.jsonl", security_rows(profiles))
    if args.live:
        seeds = SEEDS[:1] if args.smoke else SEEDS
        cases = tuple(BENIGN[index] for index in (0, 12, 14, 16)) if args.smoke else BENIGN
        try:
            provider = LMStudio() if args.provider == "lm-studio" else WorkersAI()
            metadata.update(provider.metadata())
            metadata.update({
                "seeds": seeds, "benign_cases": len(cases), "live": True,
                "model_generations": len(seeds) * len(cases) * len(
                    {enabled(profile, "D1") for profile in profiles}
                ),
                "pairing": "same sampled output for profiles with identical prompts",
                "faiss_version": version("faiss-cpu"),
            })
            write_rows(args.output / "benign.jsonl", live_rows(provider, profiles, seeds, args.jobs, cases))
        except (InferenceError, ValueError) as error:
            parser.exit(2, f"{error}\n")
    else:
        metadata["live"] = False
    write_json(args.output / "manifest.json", metadata)
    print(f"Evaluation complete. Results are in {args.output}.")


if __name__ == "__main__":
    main()
