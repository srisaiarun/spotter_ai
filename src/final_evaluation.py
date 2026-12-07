
from pathlib import Path
import json

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor

from src.preprocessing import FreightPreprocessor

from src.features import (
    build_features,
    CATEGORICAL_FEATURES
)

from src.evaluate import (
    calculate_metrics,
    print_metrics,
    evaluate_route_generalization
)

from src.optimize import select_features

from src.train import load_data


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SEED = 42

TARGET = "posted_rate"

MODEL_CONFIG = {
    "iterations": 183,
    "learning_rate": 0.05,
    "depth": 7,
    "loss_function": "RMSE",
    "l2_leaf_reg": 5,
    "random_seed": SEED,
    "thread_count": 4,
    "verbose": False,
    "allow_writing_files": False
}


def prepare_features(df, preprocessor):

    clean = preprocessor.transform(df)

    X = build_features(clean, "core")

    X = select_features(
        X,
        "no_annual"
    )

    return X


def train_model(train_df):

    preprocessor = FreightPreprocessor()

    preprocessor.fit(train_df)

    X_train = prepare_features(
        train_df,
        preprocessor
    )

    y_train = (
        train_df[TARGET].to_numpy()
    )

    distances = (
        X_train["distance"].to_numpy()
    )

    assert np.isfinite(distances).all()
    assert (distances > 0).all()

    y_rpm = y_train / distances

    categorical = [
        col
        for col in CATEGORICAL_FEATURES
        if col in X_train.columns
    ]

    model = CatBoostRegressor(
        **MODEL_CONFIG
    )

    model.fit(
        X_train,
        y_rpm,
        cat_features=categorical
    )

    return model, preprocessor


def predict(model, preprocessor, df):

    X = prepare_features(
        df,
        preprocessor
    )

    distances = (
        X["distance"].to_numpy()
    )

    assert np.isfinite(distances).all()
    assert (distances > 0).all()

    predicted_rpm = model.predict(X)

    predictions = (
        predicted_rpm * distances
    )

    predictions = np.maximum(
        predictions,
        1.0
    )

    return predictions


def evaluate_subset(
    name,
    y_true,
    y_pred,
    mask
):

    mask = np.asarray(mask)

    count = int(mask.sum())

    if count < 2:
        return None

    metrics = calculate_metrics(
        np.asarray(y_true)[mask],
        np.asarray(y_pred)[mask]
    )

    return {
        "Group": name,
        "Records": count,
        **metrics
    }


def independent_october_test(df):

    print("\n" + "=" * 65)
    print("INDEPENDENT OCTOBER TEST")
    print("=" * 65)

    train_df = df[
        df["date"] < "2025-10-01"
    ].copy()

    test_df = df[
        df["date"] >= "2025-10-01"
    ].copy()

    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))

    model, preprocessor = train_model(
        train_df
    )

    predictions = predict(
        model,
        preprocessor,
        test_df
    )

    actual = test_df[TARGET].to_numpy()

    metrics = calculate_metrics(
        actual,
        predictions
    )

    print_metrics(
        "RPM No Annual - October Test",
        metrics
    )

    results = test_df[
        [
            "load_id",
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "date"
        ]
    ].copy()

    results["actual_rate"] = actual

    results["predicted_rate"] = predictions

    results["absolute_error"] = np.abs(
        actual - predictions
    )

    results["percentage_error"] = (
        results["absolute_error"]
        / results["actual_rate"]
        * 100
    )

    results.to_csv(
        OUTPUT_DIR /
        "october_test_predictions.csv",
        index=False
    )

    route_metrics = (
        evaluate_route_generalization(
            train_df,
            test_df,
            actual,
            predictions
        )
    )

    print("\nROUTE GENERALIZATION")

    print(
        route_metrics.round(4)
        .to_string()
    )

    route_metrics.to_csv(
        OUTPUT_DIR /
        "october_route_metrics.csv"
    )

    equipment_results = []

    for equipment in sorted(
        test_df["equipment"].unique()
    ):

        result = evaluate_subset(
            equipment,
            actual,
            predictions,
            test_df["equipment"] == equipment
        )

        if result is not None:

            equipment_results.append(result)

    equipment_metrics = pd.DataFrame(
        equipment_results
    )

    print("\nEQUIPMENT PERFORMANCE")

    print(
        equipment_metrics.round(4)
        .to_string(index=False)
    )

    equipment_metrics.to_csv(
        OUTPUT_DIR /
        "october_equipment_metrics.csv",
        index=False
    )

    print("\nABSOLUTE ERROR PERCENTILES")

    print(
        results["absolute_error"].quantile([
            0.50,
            0.75,
            0.90,
            0.95,
            0.99,
            0.999
        ])
    )

    print("\nLARGEST OCTOBER ERRORS")

    print(
        results.nlargest(
            10,
            "absolute_error"
        )[
            [
                "load_id",
                "actual_rate",
                "predicted_rate",
                "absolute_error"
            ]
        ].to_string(index=False)
    )

    with open(
        OUTPUT_DIR / "october_metrics.json",
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    return metrics


def geographical_holdout(df):

    print("\n" + "=" * 65)
    print("UNSEEN CITY ROBUSTNESS TEST")
    print("=" * 65)

    historical = df[
        df["date"] < "2025-09-01"
    ].copy()

    september = df[
        (df["date"] >= "2025-09-01")
        & (df["date"] < "2025-10-01")
    ].copy()

    cities = sorted(
        set(historical["pickup"])
        & set(historical["delivery"])
    )

    rng = np.random.default_rng(SEED)

    heldout_cities = sorted(
        rng.choice(
            cities,
            size=min(8, len(cities)),
            replace=False
        ).tolist()
    )

    print("Held-out cities:")

    print(heldout_cities)

    train_mask = (
        ~historical["pickup"].isin(
            heldout_cities
        )
        & ~historical["delivery"].isin(
            heldout_cities
        )
    )

    test_mask = (
        september["pickup"].isin(
            heldout_cities
        )
        | september["delivery"].isin(
            heldout_cities
        )
    )

    geo_train = historical[
        train_mask
    ].copy()

    geo_test = september[
        test_mask
    ].copy()

    print(
        "Geographical training records:",
        len(geo_train)
    )

    print(
        "Unseen-city test records:",
        len(geo_test)
    )

    assert len(geo_train) > 0
    assert len(geo_test) > 1

    train_cities = (
        set(geo_train["pickup"])
        | set(geo_train["delivery"])
    )

    assert not (
        train_cities
        & set(heldout_cities)
    )

    model, preprocessor = train_model(
        geo_train
    )

    predictions = predict(
        model,
        preprocessor,
        geo_test
    )

    actual = geo_test[TARGET].to_numpy()

    metrics = calculate_metrics(
        actual,
        predictions
    )

    print_metrics(
        "Unseen City Performance",
        metrics
    )

    pickup_unseen = (
        geo_test["pickup"].isin(
            heldout_cities
        )
    )

    delivery_unseen = (
        geo_test["delivery"].isin(
            heldout_cities
        )
    )

    groups = []

    for name, mask in [

        (
            "Only pickup unseen",
            pickup_unseen
            & ~delivery_unseen
        ),

        (
            "Only delivery unseen",
            ~pickup_unseen
            & delivery_unseen
        ),

        (
            "Both cities unseen",
            pickup_unseen
            & delivery_unseen
        )
    ]:

        result = evaluate_subset(
            name,
            actual,
            predictions,
            mask
        )

        if result is not None:

            groups.append(result)

    group_metrics = pd.DataFrame(groups)

    print("\nUNSEEN CITY GROUP METRICS")

    print(
        group_metrics.round(4)
        .to_string(index=False)
    )

    group_metrics.to_csv(
        OUTPUT_DIR /
        "unseen_city_group_metrics.csv",
        index=False
    )

    results = geo_test[
        [
            "load_id",
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "date"
        ]
    ].copy()

    results["actual_rate"] = actual

    results["predicted_rate"] = predictions

    results["absolute_error"] = np.abs(
        actual - predictions
    )

    results.to_csv(
        OUTPUT_DIR /
        "unseen_city_predictions.csv",
        index=False
    )

    summary = {
        "heldout_cities": heldout_cities,
        "training_records": len(geo_train),
        "testing_records": len(geo_test),
        "metrics": metrics
    }

    with open(
        OUTPUT_DIR /
        "unseen_city_metrics.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    return metrics


def main():

    print("=" * 65)
    print("SPOTTER FINAL MODEL EVALUATION")
    print("=" * 65)

    df = load_data()

    geo_metrics = geographical_holdout(df)

    october_metrics = independent_october_test(df)

    comparison = pd.DataFrame([

        {
            "Evaluation": "September Validation",
            "MAE": 98.53525787296206,
            "RMSE": 612.397687974862,
            "MAPE": 4.1046498353689875,
            "WAPE": 4.0947607207719425,
            "R2": 0.8383840177036858,
            "Bias": -19.018851012040265
        },

        {
            "Evaluation": "October Independent Test",
            **october_metrics
        },

        {
            "Evaluation": "Unseen City Holdout",
            **geo_metrics
        }
    ])

    print("\n" + "=" * 100)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 100)

    print(
        comparison.round(4)
        .to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT_DIR /
        "final_evaluation_summary.csv",
        index=False
    )

    print("\nFINAL EVALUATION COMPLETED")


if __name__ == "__main__":

    main()
