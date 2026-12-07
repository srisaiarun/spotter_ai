
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor

from src.preprocessing import FreightPreprocessor

from src.features import (
    build_features,
    CATEGORICAL_FEATURES
)

from src.evaluate import calculate_metrics

from src.train import (
    load_data,
    chronological_split
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SEED = 42
THREADS = 4


def analyze_residuals():

    path = (
        OUTPUT_DIR /
        "internal_validation_predictions.csv"
    )

    df = pd.read_csv(path)

    df["prediction"] = (
        df["CatBoost_Rate_Per_Mile"]
    )

    df["error"] = (
        df["actual_rate"] - df["prediction"]
    )

    df["absolute_error"] = (
        df["error"].abs()
    )

    df["percentage_error"] = (
        df["absolute_error"]
        / df["actual_rate"] * 100
    )

    print("\nRESIDUAL ANALYSIS")
    print("=" * 60)

    print(
        df["absolute_error"].describe()
    )

    print("\nAbsolute error percentiles:")

    print(
        df["absolute_error"].quantile([
            0.50,
            0.75,
            0.90,
            0.95,
            0.99,
            0.999
        ])
    )

    print("\nPrediction error distribution:")

    for threshold in [
        50, 100, 250, 500, 1000, 5000
    ]:

        percentage = (
            df["absolute_error"] <= threshold
        ).mean() * 100

        print(
            f"Within ${threshold}: "
            f"{percentage:.2f}%"
        )

    print("\nLargest prediction errors:")

    print(
        df.nlargest(15, "absolute_error")[
            [
                "load_id",
                "actual_rate",
                "prediction",
                "absolute_error",
                "percentage_error"
            ]
        ].to_string(index=False)
    )

    top_count = max(
        1, int(len(df) * 0.01)
    )

    squared_errors = df["error"] ** 2

    contribution = (
        squared_errors.nlargest(
            top_count
        ).sum()
        / squared_errors.sum()
        * 100
    )

    print(
        "\nTop 1% error contribution "
        f"to squared error: {contribution:.2f}%"
    )

    df.to_csv(
        OUTPUT_DIR / "residual_analysis.csv",
        index=False
    )


def transform_target(y, X, mode):

    y = np.asarray(y, dtype=float)

    distance = X["distance"].to_numpy()

    if mode == "rpm":

        return y / distance

    if mode == "log_rpm":

        return np.log1p(y / distance)

    if mode == "log":

        return np.log1p(y)

    return y


def inverse_target(pred, X, mode):

    pred = np.asarray(pred, dtype=float)

    distance = X["distance"].to_numpy()

    if mode == "rpm":

        pred = pred * distance

    elif mode == "log_rpm":

        pred = np.expm1(pred) * distance

    elif mode == "log":

        pred = np.expm1(pred)

    return np.maximum(pred, 1.0)


def select_features(X, feature_group):

    X = X.copy()

    if feature_group == "no_route":

        X = X.drop(
            columns=[
                "route",
                "equipment_route"
            ],
            errors="ignore"
        )

    elif feature_group == "no_city":

        X = X.drop(
            columns=[
                "pickup",
                "delivery",
                "route",
                "equipment_route"
            ],
            errors="ignore"
        )

    elif feature_group == "no_annual":

        X = X.drop(
            columns=[
                "month",
                "quarter",
                "week_of_year",
                "day_of_year",
                "month_sin",
                "month_cos",
                "annual_sin",
                "annual_cos"
            ],
            errors="ignore"
        )

    return X


def run_experiment(
    config,
    X_train,
    X_val,
    y_train,
    y_val
):

    start = time.perf_counter()

    name = config["name"]

    print("\n" + "=" * 65)
    print("EXPERIMENT:", name)
    print("=" * 65)

    X_tr = select_features(
        X_train,
        config["features"]
    )

    X_va = select_features(
        X_val,
        config["features"]
    )

    categorical = [
        col
        for col in CATEGORICAL_FEATURES
        if col in X_tr.columns
    ]

    y_tr = transform_target(
        y_train,
        X_tr,
        config["target"]
    )

    y_va = transform_target(
        y_val,
        X_va,
        config["target"]
    )

    model = CatBoostRegressor(
        iterations=1200,
        learning_rate=config["lr"],
        depth=config["depth"],
        loss_function=config["loss"],
        l2_leaf_reg=config["l2"],
        random_seed=SEED,
        thread_count=THREADS,
        verbose=200,
        allow_writing_files=False
    )

    model.fit(
        X_tr,
        y_tr,
        cat_features=categorical,
        eval_set=(X_va, y_va),
        early_stopping_rounds=100,
        use_best_model=True
    )

    predictions = inverse_target(
        model.predict(X_va),
        X_va,
        config["target"]
    )

    metrics = calculate_metrics(
        y_val,
        predictions
    )

    result = {
        "Model": name,
        "Target": config["target"],
        "Loss": config["loss"],
        "Depth": config["depth"],
        "Learning_Rate": config["lr"],
        "L2": config["l2"],
        "Features": config["features"],
        "Best_Iterations": model.tree_count_,
        **metrics,
        "Time_Seconds": round(
            time.perf_counter() - start,
            2
        )
    }

    for key, value in metrics.items():

        print(f"{key}: {value:.4f}")

    print(
        "Best iterations:",
        model.tree_count_
    )

    return result, predictions


def main():

    analyze_residuals()

    df = load_data()

    train, validation, test = (
        chronological_split(df)
    )

    preprocessor = FreightPreprocessor()

    train_clean = (
        preprocessor.fit_transform(train)
    )

    val_clean = (
        preprocessor.transform(validation)
    )

    X_train = build_features(
        train_clean, "core"
    )

    X_val = build_features(
        val_clean, "core"
    )

    y_train = train["posted_rate"].to_numpy()

    y_val = validation[
        "posted_rate"
    ].to_numpy()

    assert (
        X_train["distance"].gt(0).all()
    )

    assert (
        X_val["distance"].gt(0).all()
    )

    experiments = [

        {
            "name": "RPM_MAE_D6",
            "target": "rpm",
            "loss": "MAE",
            "depth": 6,
            "lr": 0.05,
            "l2": 5,
            "features": "all"
        },

        {
            "name": "RPM_MAE_D8",
            "target": "rpm",
            "loss": "MAE",
            "depth": 8,
            "lr": 0.04,
            "l2": 7,
            "features": "all"
        },

        {
            "name": "RPM_Huber",
            "target": "rpm",
            "loss": "Huber:delta=0.2",
            "depth": 7,
            "lr": 0.05,
            "l2": 5,
            "features": "all"
        },

        {
            "name": "Log_RPM_RMSE",
            "target": "log_rpm",
            "loss": "RMSE",
            "depth": 7,
            "lr": 0.05,
            "l2": 5,
            "features": "all"
        },

        {
            "name": "Log_RPM_MAE",
            "target": "log_rpm",
            "loss": "MAE",
            "depth": 7,
            "lr": 0.05,
            "l2": 5,
            "features": "all"
        },

        {
            "name": "RPM_RMSE_D5",
            "target": "rpm",
            "loss": "RMSE",
            "depth": 5,
            "lr": 0.03,
            "l2": 5,
            "features": "all"
        },

        {
            "name": "RPM_RMSE_D9",
            "target": "rpm",
            "loss": "RMSE",
            "depth": 9,
            "lr": 0.03,
            "l2": 10,
            "features": "all"
        },

        {
            "name": "RPM_No_Route",
            "target": "rpm",
            "loss": "RMSE",
            "depth": 7,
            "lr": 0.05,
            "l2": 5,
            "features": "no_route"
        },

        {
            "name": "RPM_No_City",
            "target": "rpm",
            "loss": "RMSE",
            "depth": 7,
            "lr": 0.05,
            "l2": 5,
            "features": "no_city"
        },

        {
            "name": "RPM_No_Annual",
            "target": "rpm",
            "loss": "RMSE",
            "depth": 7,
            "lr": 0.05,
            "l2": 5,
            "features": "no_annual"
        },

        {
            "name": "Raw_MAE",
            "target": "raw",
            "loss": "MAE",
            "depth": 7,
            "lr": 0.05,
            "l2": 5,
            "features": "all"
        }
    ]

    results = []

    prediction_frame = pd.read_csv(
        OUTPUT_DIR /
        "internal_validation_predictions.csv"
    )

    assert np.array_equal(
        prediction_frame["load_id"].to_numpy(),
        validation["load_id"].to_numpy()
    )

    for config in experiments:

        result, predictions = run_experiment(
            config,
            X_train,
            X_val,
            y_train,
            y_val
        )

        results.append(result)

        prediction_frame[
            config["name"]
        ] = predictions

        pd.DataFrame(results).sort_values(
            "MAE"
        ).to_csv(
            OUTPUT_DIR /
            "optimization_results.csv",
            index=False
        )

        prediction_frame.to_csv(
            OUTPUT_DIR /
            "optimized_validation_predictions.csv",
            index=False
        )

    # Include original best model

    baseline_name = "CatBoost_Rate_Per_Mile"

    baseline_metrics = calculate_metrics(
        y_val,
        prediction_frame[baseline_name]
    )

    results.append({
        "Model": baseline_name,
        "Target": "rpm",
        "Loss": "RMSE",
        "Depth": 7,
        "Learning_Rate": 0.05,
        "L2": 5,
        "Features": "all",
        "Best_Iterations": 72,
        **baseline_metrics,
        "Time_Seconds": 17.04
    })

    comparison = pd.DataFrame(
        results
    ).sort_values("MAE")

    comparison.to_csv(
        OUTPUT_DIR /
        "optimization_results.csv",
        index=False
    )

    # Ensemble experiments

    top_models = (
        comparison["Model"]
        .head(3)
        .tolist()
    )

    ensemble_results = []

    ensemble_configs = [

        {
            "name": "Top_2_Equal",
            "models": top_models[:2],
            "weights": [0.5, 0.5]
        },

        {
            "name": "Top_3_Equal",
            "models": top_models,
            "weights": [
                1 / 3, 1 / 3, 1 / 3
            ]
        },

        {
            "name": "Top_3_Weighted",
            "models": top_models,
            "weights": [0.5, 0.3, 0.2]
        }
    ]

    for config in ensemble_configs:

        predictions = np.average(
            prediction_frame[
                config["models"]
            ].to_numpy(),
            axis=1,
            weights=config["weights"]
        )

        metrics = calculate_metrics(
            y_val,
            predictions
        )

        ensemble_results.append({
            "Model": config["name"],
            "Members": json.dumps(
                config["models"]
            ),
            "Weights": json.dumps(
                config["weights"]
            ),
            **metrics
        })

        prediction_frame[
            config["name"]
        ] = predictions

    ensemble_df = pd.DataFrame(
        ensemble_results
    ).sort_values("MAE")

    ensemble_df.to_csv(
        OUTPUT_DIR /
        "ensemble_results.csv",
        index=False
    )

    prediction_frame.to_csv(
        OUTPUT_DIR /
        "optimized_validation_predictions.csv",
        index=False
    )

    print("\n" + "=" * 100)
    print("OPTIMIZATION LEADERBOARD")
    print("=" * 100)

    print(
        comparison[
            [
                "Model",
                "MAE",
                "RMSE",
                "MAPE",
                "WAPE",
                "R2",
                "Best_Iterations"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nENSEMBLE RESULTS")

    print(
        ensemble_df[
            [
                "Model",
                "MAE",
                "RMSE",
                "MAPE",
                "WAPE",
                "R2"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nBEST SINGLE MODEL")

    print(
        comparison.iloc[0].to_string()
    )

    print("\nBEST ENSEMBLE")

    print(
        ensemble_df.iloc[0].to_string()
    )

    print("\nOPTIMIZATION COMPLETED")


if __name__ == "__main__":

    main()
