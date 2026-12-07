
import argparse
import subprocess
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run_module(module):

    subprocess.run(
        [sys.executable, "-m", module],
        cwd=ROOT,
        check=True
    )

def run_scorer():

    subprocess.run(
        [
            sys.executable,
            "score.py",
            "--predictions",
            "validation_predictions.csv",
            "--december-predictions",
            "data/december_chart_inputs.csv"
        ],
        cwd=ROOT,
        check=True
    )

def main():

    parser = argparse.ArgumentParser(
        description="Spotter Freight Rate Prediction"
    )

    parser.add_argument(
        "--mode",
        choices=[
            "benchmark",
            "optimize",
            "evaluate",
            "train",
            "predict",
            "score",
            "all"
        ],
        default="all"
    )

    args = parser.parse_args()

    if args.mode == "benchmark":

        run_module("src.train")

    elif args.mode == "optimize":

        run_module("src.optimize")

    elif args.mode == "evaluate":

        run_module("src.final_evaluation")

    elif args.mode == "train":

        run_module("src.final_train")

    elif args.mode == "predict":

        run_module("src.predict")

    elif args.mode == "score":

        run_scorer()

    elif args.mode == "all":

        run_module("src.final_evaluation")
        run_module("src.final_train")
        run_module("src.predict")
        run_scorer()

    print("\nPIPELINE COMPLETED SUCCESSFULLY")

if __name__ == "__main__":

    main()