
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor

from src.final_evaluation import prepare_features

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

MODEL_DIR = ROOT / "models" / "best_model"

OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_artifacts():

    model = CatBoostRegressor()

    model.load_model(
        str(MODEL_DIR / "catboost_model.cbm")
    )

    preprocessor = joblib.load(
        MODEL_DIR / "preprocessor.joblib"
    )

    with open(
        MODEL_DIR / "metadata.json",
        "r"
    ) as f:

        metadata = json.load(f)

    return model, preprocessor, metadata

def generate_predictions(
    df,
    model,
    preprocessor,
    metadata
):

    X = prepare_features(
        df,
        preprocessor
    )

    expected_features = metadata[
        "feature_names"
    ]

    assert list(X.columns) == expected_features, (
        "Feature schema mismatch."
    )

    distance = X["distance"].to_numpy()

    assert np.isfinite(distance).all()
    assert (distance > 0).all()

    predicted_rpm = model.predict(X)

    predicted_rate = (
        predicted_rpm * distance
    )

    predicted_rate = np.maximum(
        predicted_rate,
        1.0
    )

    predicted_rate = np.round(
        predicted_rate,
        2
    )

    assert np.isfinite(predicted_rate).all()

    assert (predicted_rate > 0).all()

    return predicted_rate

def generate_validation(
    model,
    preprocessor,
    metadata
):

    print("\n" + "=" * 65)
    print("GENERATING VALIDATION PREDICTIONS")
    print("=" * 65)

    validation = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    template = pd.read_csv(
        DATA_DIR /
        "validation_predictions_template.csv"
    )

    assert len(validation) == 12000
    assert len(template) == 12000

    assert validation["load_id"].is_unique
    assert template["load_id"].is_unique

    assert set(validation["load_id"]) == set(
        template["load_id"]
    )

    predictions = generate_predictions(
        validation,
        model,
        preprocessor,
        metadata
    )

    prediction_map = pd.Series(
        predictions,
        index=validation["load_id"]
    )

    submission = pd.DataFrame({
        "load_id": template["load_id"],
        "predicted_rate": (
            template["load_id"].map(
                prediction_map
            )
        )
    })

    assert len(submission) == 12000

    assert list(submission.columns) == [
        "load_id",
        "predicted_rate"
    ]

    assert submission["load_id"].is_unique

    assert submission["predicted_rate"].notna().all()

    assert np.isfinite(
        submission["predicted_rate"]
    ).all()

    assert (
        submission["predicted_rate"] > 0
    ).all()

    expected_ids = {
        f"TE-{i:06d}"
        for i in range(1, 12001)
    }

    assert set(submission["load_id"]) == expected_ids

    output_path = (
        ROOT / "validation_predictions.csv"
    )

    submission.to_csv(
        output_path,
        index=False,
        float_format="%.2f"
    )

    print("\nFirst 10 predictions:")

    print(
        submission.head(10)
        .to_string(index=False)
    )

    print("\nPrediction statistics:")

    print(
        submission["predicted_rate"]
        .describe()
    )

    print("\nRows:", len(submission))

    print("Duplicate IDs:",
          submission["load_id"].duplicated().sum())

    print("Missing predictions:",
          submission["predicted_rate"].isna().sum())

    print("\nSaved:", output_path)

def generate_december(
    model,
    preprocessor,
    metadata
):

    print("\n" + "=" * 65)
    print("GENERATING DECEMBER PREDICTIONS")
    print("=" * 65)

    path = (
        DATA_DIR / "december_chart_inputs.csv"
    )

    december = pd.read_csv(path)

    assert len(december) == 31

    dates = pd.to_datetime(
        december["date"],
        errors="raise"
    )

    expected_dates = pd.date_range(
        "2025-12-01",
        "2025-12-31",
        freq="D"
    )

    assert dates.is_unique

    assert set(dates) == set(expected_dates)

    assert december["pickup"].eq(
        "Lexington"
    ).all()

    assert december["delivery"].eq(
        "Fort Wayne"
    ).all()

    assert december["distance"].eq(
        360
    ).all()

    assert december["equipment"].eq(
        "Dry Van"
    ).all()

    assert december["weight"].eq(
        32000
    ).all()

    predictions = generate_predictions(
        december,
        model,
        preprocessor,
        metadata
    )

    december["predicted_rate"] = predictions

    december = december[
        [
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "weight",
            "date",
            "predicted_rate"
        ]
    ]

    december = december.sort_values(
        "date"
    )

    december.to_csv(
        path,
        index=False,
        float_format="%.2f"
    )

    december.to_csv(
        OUTPUT_DIR /
        "december_predictions.csv",
        index=False,
        float_format="%.2f"
    )

    print(
        december[
            ["date", "predicted_rate"]
        ].to_string(index=False)
    )

    print("\nDecember prediction statistics:")

    print(
        december["predicted_rate"]
        .describe()
    )

    print(
        "\nUnique predicted rates:",
        december["predicted_rate"].nunique()
    )

    print("\nSaved:", path)

def main():

    print("=" * 65)
    print("SPOTTER FINAL PREDICTION PIPELINE")
    print("=" * 65)

    model, preprocessor, metadata = (
        load_artifacts()
    )

    generate_validation(
        model,
        preprocessor,
        metadata
    )

    generate_december(
        model,
        preprocessor,
        metadata
    )

    print("\nALL PREDICTIONS GENERATED SUCCESSFULLY")

if __name__ == "__main__":

    main()