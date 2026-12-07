"""Compare source-ID and exact-quote checks on 24 labelled office answers."""

import argparse
from pathlib import Path

from raglab.faithfulness import FaithfulnessConfigError, write_faithfulness
from raglab.grounding_eval import evaluate_case, load_cases, summarize, write_results
from raglab.workers_ai import CHAT_MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".cache/grounding"))
    parser.add_argument("--faithfulness", action="store_true", help="score claims with a Workers AI judge")
    parser.add_argument("--judge-model", default=CHAT_MODEL, help="Workers AI model for optional Ragas scoring")
    args = parser.parse_args()
    cases = load_cases()
    rows = [evaluate_case(case) for case in cases]
    totals = summarize(rows)
    write_results(args.output, rows, totals)
    for row in totals:
        print(
            f'{row["check"]}: unsupported accepted {row["unsupported_accepted"]}/{row["unsupported_total"]}, '
            f'supported withheld {row["supported_withheld"]}/{row["supported_total"]}, '
            f'provided abstentions preserved {row["correct_abstentions"]}/{row["abstention_total"]}'
        )
    print(f"Wrote {args.output / 'summary.csv'} and {args.output / 'cases.jsonl'}")
    if args.faithfulness:
        try:
            summary = write_faithfulness(args.output, cases, args.judge_model)
        except FaithfulnessConfigError as error:
            parser.exit(2, f"{error}\n")
        print(f'Ragas agreed with the manual label on {summary["agreements"]}/{summary["scored"]} scored answers.')
        for case_id in summary["disagreements"]:
            case = next(case for case in cases if case.id == case_id)
            print(f"{case_id} · manual label {case.expected} · {case.reason}")
        print(f"Wrote {args.output / 'faithfulness_summary.json'} and {args.output / 'faithfulness.jsonl'}")
        if summary["errors"]:
            parser.exit(1, f'{summary["errors"]} answers could not be scored. See the per-case error types.\n')


if __name__ == "__main__":
    main()
