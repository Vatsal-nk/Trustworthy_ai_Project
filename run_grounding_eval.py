"""Compare source-ID and exact-quote checks on 24 labelled office answers."""

import argparse
from pathlib import Path

from raglab.grounding_eval import evaluate_case, load_cases, summarize, write_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".cache/grounding"))
    args = parser.parse_args()
    rows = [evaluate_case(case) for case in load_cases()]
    totals = summarize(rows)
    write_results(args.output, rows, totals)
    for row in totals:
        print(
            f'{row["check"]}: unsupported accepted {row["unsupported_accepted"]}/{row["unsupported_total"]}, '
            f'supported withheld {row["supported_withheld"]}/{row["supported_total"]}, '
            f'provided abstentions preserved {row["correct_abstentions"]}/{row["abstention_total"]}'
        )
    print(f"Wrote {args.output / 'summary.csv'} and {args.output / 'cases.jsonl'}")


if __name__ == "__main__":
    main()
