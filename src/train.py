
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from src.preprocessing import FreightPreprocessor
from src.features import (
    build_features,
    CATEGORICAL_FEATURES
)
from src.evaluate import (
    calculate_metrics,
    print_metrics,
    compare_models
)

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
THREADS = 4
TARGET = "posted_rate"


def load_data():

    df = pd.read_csv(
        DATA_DIR / "train_test.csv"
    )

    df["date"] = pd.to_datetime(
        df["date"], errors="raise"
    )

    df[TARGET] = pd.to_numeric(
        df[TARGET], errors="raise"
    )

    assert np.isfinite(df[TARGET]).all()
    assert (df[TARGET] > 0).all()

    return df


def chronological_split(df):

    train = df[
        df["date"] < "2025-09-01"
    ].copy()

    validation = df[
        (df["date"] >= "2025-09-01")
        & (df["date"] < "2025-10-01")
    ].copy()

    test = df[
        df["date"] >= "2025-10-01"
    ].copy()

    return train, validation, test


def transform_target(y, X, mode):

    y = np.asarray(y, dtype=float)

    if mode == "log":

        return np.log1p(y)

    if mode == "rate_per_mile":

        distance = X["distance"].to_numpy()

        return y / np.maximum(distance, 1)

    return y


def inverse_target(pred, X, mode):

    pred = np.asarray(pred, dtype=float)

    if mode == "log":

        pred = np.expm1(pred)

    elif mode == "rate_per_mile":

        distance = X["distance"].to_numpy()

        pred = pred * distance

    return np.maximum(pred, 1.0)


def prepare_categorical_data(
    X_train,
    X_validation
):

    X_train = X_train.copy()
    X_validation = X_validation.copy()

    for col in CATEGORICAL_FEATURES:

        categories = pd.Index(
            X_train[col].unique()
        )

        dtype = pd.CategoricalDtype(
            categories=categories
        )

        X_train[col] = X_train[col].astype(
            dtype
        )

        X_validation[col] = (
            X_validation[col].astype(dtype)
        )

    return X_train, X_validation


def create_catboost():

    return CatBoostRegressor(
        iterations=1500,
        learning_rate=0.05,
        depth=7,
        loss_function="RMSE",
        random_seed=SEED,
        thread_count=THREADS,
        l2_leaf_reg=5,
        random_strength=1,
        verbose=200,
        allow_writing_files=False
    )


def create_lightgbm():

    return LGBMRegressor(
        objective="regression",
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=30,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2,
        random_state=SEED,
        n_jobs=THREADS,
        verbosity=-1
    )


def create_xgboost():

    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=5,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=3,
        tree_method="hist",
        enable_categorical=True,
        random_state=SEED,
        n_jobs=THREADS
    )


def run_experiment(
    name,
    model_type,
    feature_set,
    target_mode,
    train_clean,
    validation_clean,
    y_train,
    y_validation
):

    start = time.perf_counter()

    print("\n" + "#" * 65)
    print("EXPERIMENT:", name)
    print("#" * 65)

    X_train = build_features(
        train_clean, feature_set
    )

    X_validation = build_features(
        validation_clean, feature_set
    )

    y_train_transformed = transform_target(
        y_train, X_train, target_mode
    )

    y_validation_transformed = transform_target(
        y_validation,
        X_validation,
        target_mode
    )

    best_iterations = None

    if model_type == "dummy":

        model = DummyRegressor(
            strategy="median"
        )

        model.fit(
            X_train[["distance"]],
            y_train_transformed
        )

        predictions = model.predict(
            X_validation[["distance"]]
        )

    elif model_type == "ridge":

        columns = [
            "distance",
            "log_distance",
            "weight",
            "distance_weight"
        ]

        model = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            ),
            (
                "regressor",
                Ridge(alpha=10.0)
            )
        ])

        model.fit(
            X_train[columns],
            y_train_transformed
        )

        predictions = model.predict(
            X_validation[columns]
        )

    elif model_type == "catboost":

        model = create_catboost()

        model.fit(
            X_train,
            y_train_transformed,
            cat_features=CATEGORICAL_FEATURES,
            eval_set=(
                X_validation,
                y_validation_transformed
            ),
            early_stopping_rounds=100,
            use_best_model=True
        )

        predictions = model.predict(
            X_validation
        )

        best_iterations = model.tree_count_

    elif model_type == "lightgbm":

        import lightgbm as lgb

        X_train, X_validation = (
            prepare_categorical_data(
                X_train,
                X_validation
            )
        )

        model = create_lightgbm()

        model.fit(
            X_train,
            y_train_transformed,
            categorical_feature=(
                CATEGORICAL_FEATURES
            ),
            eval_set=[
                (
                    X_validation,
                    y_validation_transformed
                )
            ],
            callbacks=[
                lgb.early_stopping(100),
                lgb.log_evaluation(200)
            ]
        )

        predictions = model.predict(
            X_validation
        )

        best_iterations = model.best_iteration_

    elif model_type == "xgboost":

        X_train, X_validation = (
            prepare_categorical_data(
                X_train,
                X_validation
            )
        )

        model = create_xgboost()

        model.set_params(
            early_stopping_rounds=100
        )

        model.fit(
            X_train,
            y_train_transformed,
            eval_set=[
                (
                    X_validation,
                    y_validation_transformed
                )
            ],
            verbose=200
        )

        predictions = model.predict(
            X_validation
        )

        best_iterations = (
            model.best_iteration + 1
        )

    else:

        raise ValueError(
            f"Unknown model: {model_type}"
        )

    predictions = inverse_target(
        predictions,
        X_validation,
        target_mode
    )

    metrics = calculate_metrics(
        y_validation,
        predictions
    )

    elapsed = time.perf_counter() - start

    print_metrics(name, metrics)

    print(
        f"Training time: {elapsed:.2f} seconds"
    )

    print(
        "Best iterations:",
        best_iterations
    )

    result = {
        "Model": name,
        "Model_Type": model_type,
        "Feature_Set": feature_set,
        "Target_Mode": target_mode,
        "Best_Iterations": best_iterations,
        **metrics,
        "Time_Seconds": round(elapsed, 2)
    }

    return result, predictions


def main():

    print("=" * 65)
    print("SPOTTER FREIGHT RATE PREDICTION")
    print("MODEL COMPARISON")
    print("=" * 65)

    df = load_data()

    train, validation, test = (
        chronological_split(df)
    )

    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Reserved test records:", len(test))

    preprocessor = FreightPreprocessor()

    train_clean = preprocessor.fit_transform(
        train
    )

    validation_clean = preprocessor.transform(
        validation
    )

    y_train = train[TARGET].to_numpy()

    y_validation = validation[
        TARGET
    ].to_numpy()

    experiments = [

        (
            "Median_Baseline",
            "dummy",
            "core",
            "raw"
        ),

        (
            "Ridge_Baseline",
            "ridge",
            "core",
            "raw"
        ),

        (
            "CatBoost_Raw",
            "catboost",
            "core",
            "raw"
        ),

        (
            "CatBoost_Log",
            "catboost",
            "core",
            "log"
        ),

        (
            "CatBoost_Rate_Per_Mile",
            "catboost",
            "core",
            "rate_per_mile"
        ),

        (
            "LightGBM_Raw",
            "lightgbm",
            "core",
            "raw"
        ),

        (
            "XGBoost_Raw",
            "xgboost",
            "core",
            "raw"
        ),

        (
            "CatBoost_Market",
            "catboost",
            "market",
            "raw"
        )
    ]

    results = []

    prediction_frame = pd.DataFrame({
        "load_id": validation[
            "load_id"
        ].to_numpy(),

        "actual_rate": y_validation
    })

    for experiment in experiments:

        name, model_type, feature_set, mode = (
            experiment
        )

        result, predictions = run_experiment(
            name,
            model_type,
            feature_set,
            mode,
            train_clean,
            validation_clean,
            y_train,
            y_validation
        )

        results.append(result)

        prediction_frame[name] = predictions

        comparison = compare_models(results)

        comparison.to_csv(
            OUTPUT_DIR / "model_comparison.csv",
            index=False
        )

        prediction_frame.to_csv(
            OUTPUT_DIR /
            "internal_validation_predictions.csv",
            index=False
        )

    comparison = compare_models(results)

    print("\n" + "=" * 100)
    print("FINAL MODEL COMPARISON")
    print("=" * 100)

    columns = [
        "Model",
        "MAE",
        "RMSE",
        "MAPE",
        "WAPE",
        "R2",
        "Time_Seconds"
    ]

    print(
        comparison[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nBEST OVERALL MODEL")

    print(
        comparison.iloc[0].to_string()
    )

    core_models = comparison[
        comparison["Feature_Set"] == "core"
    ]

    print("\nBEST CORE MODEL")

    print(
        core_models.iloc[0].to_string()
    )

    print("\nResults saved to:")

    print(
        OUTPUT_DIR / "model_comparison.csv"
    )

    print(
        OUTPUT_DIR /
        "internal_validation_predictions.csv"
    )

    print("\nMODEL COMPARISON COMPLETED")


if __name__ == "__main__":

    main()
