"""Run the complaint benchmark on a reviewed CSV or an invented smoke fixture."""

import argparse
import json
from pathlib import Path

from feedbacklens.errors import FeedbackLensError
from notebooks.complaint_experiment import reviewed_data, run
from notebooks.complaint_fixture import examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--annotations", type=Path)
    source.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--ai-annotated", action="store_true")
    parser.add_argument("--linear-only", action="store_true")
    parser.add_argument("--cleaning-comparison", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.synthetic_smoke and args.ai_annotated:
        parser.error("--ai-annotated requires --annotations.")
    try:
        rows, remaining = (
            (examples(), 0)
            if args.synthetic_smoke
            else reviewed_data(
                args.annotations, allow_partial=args.allow_partial, ai_annotated=args.ai_annotated
            )
        )
        report = run(
            rows,
            args.out,
            seed=args.seed,
            source=args.annotations,
            remaining=remaining,
            deep=not args.linear_only,
            synthetic=args.synthetic_smoke,
            ai_annotated=args.ai_annotated,
            cleaning_comparison=args.cleaning_comparison,
        )
    except (FeedbackLensError, OSError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "provenance": report["provenance"],
                "models": list(report["models"]),
                "candidate_for_local_inference": report["candidate_for_local_inference"],
                "report": str(args.out / "metrics.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
