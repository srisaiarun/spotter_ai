
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from src.train import load_data

from src.final_evaluation import (
    train_model,
    prepare_features,
    MODEL_CONFIG
)

from src.features import CATEGORICAL_FEATURES

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "best_model"
OUTPUT_DIR = ROOT / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("FINAL MODEL TRAINING")
    print("=" * 65)

    df = load_data()

    print("Training records:", len(df))
    print("Start date:", df["date"].min())
    print("End date:", df["date"].max())

    assert len(df) == 48000

    model, preprocessor = train_model(df)

    X = prepare_features(
        df,
        preprocessor
    )

    feature_names = X.columns.tolist()

    print("Final feature count:", len(feature_names))

    # Save CatBoost model

    model.save_model(
        str(MODEL_DIR / "catboost_model.cbm")
    )

    # Save fitted preprocessor

    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.joblib"
    )

    # Save feature importance

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.get_feature_importance()
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    importance.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    print("\nTOP 15 IMPORTANT FEATURES")

    print(
        importance.head(15)
        .round(4)
        .to_string(index=False)
    )

    # Save evaluation results

    evaluation_path = (
        OUTPUT_DIR /
        "final_evaluation_summary.csv"
    )

    evaluation = pd.read_csv(
        evaluation_path
    )

    metadata = {
        "model_name": "RPM_No_Annual",
        "algorithm": "CatBoostRegressor",
        "target": "posted_rate / distance",
        "feature_set": "core",
        "feature_selection": "no_annual",
        "training_records": len(df),
        "training_start": str(
            df["date"].min().date()
        ),
        "training_end": str(
            df["date"].max().date()
        ),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "categorical_features": [
            col
            for col in CATEGORICAL_FEATURES
            if col in feature_names
        ],
        "hyperparameters": MODEL_CONFIG,
        "evaluation_results": (
            evaluation.to_dict(orient="records")
        )
    }

    with open(
        MODEL_DIR / "metadata.json",
        "w"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4
        )

    elapsed = time.perf_counter() - start

    print("\nMODEL SAVED SUCCESSFULLY")

    print(
        MODEL_DIR / "catboost_model.cbm"
    )

    print(
        MODEL_DIR / "preprocessor.joblib"
    )

    print(
        MODEL_DIR / "metadata.json"
    )

    print(
        f"\nTraining time: {elapsed:.2f} seconds"
    )

    print("\nFINAL TRAINING COMPLETED")

if __name__ == "__main__":

    main()