#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.heterogeneous_selective_hybrid_annotator import predict_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run inference with a heterogeneous selective hybrid annotator.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--abstain-below", type=float, default=0.45)
    args = parser.parse_args()

    report = predict_dataset(
        model_dir=args.model_dir,
        candidates_path=args.candidates,
        output_path=args.output,
        abstain_below=args.abstain_below,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
