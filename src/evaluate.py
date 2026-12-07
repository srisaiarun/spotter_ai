
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(
        y_true, dtype=float
    )

    y_pred = np.asarray(
        y_pred, dtype=float
    )

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Actual and predicted lengths differ."
        )

    if not np.isfinite(y_pred).all():
        raise ValueError(
            "Predictions contain invalid values."
        )

    errors = y_true - y_pred

    mae = mean_absolute_error(
        y_true, y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    nonzero = np.abs(y_true) > 1e-8

    mape = (
        np.mean(
            np.abs(
                errors[nonzero] / y_true[nonzero]
            )
        ) * 100
        if nonzero.any()
        else np.nan
    )

    denominator = np.abs(y_true).sum()

    wape = (
        np.abs(errors).sum()
        / denominator * 100
        if denominator > 0
        else np.nan
    )

    r2 = r2_score(y_true, y_pred)

    bias = np.mean(y_pred - y_true)

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape),
        "WAPE": float(wape),
        "R2": float(r2),
        "Bias": float(bias)
    }


def print_metrics(model_name, metrics):

    print("\n" + "=" * 55)
    print(model_name)
    print("=" * 55)

    for metric, value in metrics.items():

        print(f"{metric:10s}: {value:.4f}")


def compare_models(results):

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "MAE", ascending=True
    ).reset_index(drop=True)

    return comparison


def evaluate_route_generalization(
    train_df,
    test_df,
    y_true,
    y_pred
):

    train_routes = set(
        zip(
            train_df["pickup"],
            train_df["delivery"]
        )
    )

    test_routes = list(
        zip(
            test_df["pickup"],
            test_df["delivery"]
        )
    )

    known = np.array([
        route in train_routes
        for route in test_routes
    ])

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    results = {}

    for name, mask in [
        ("Known routes", known),
        ("Unseen routes", ~known)
    ]:

        if mask.sum() > 1:

            results[name] = {
                "Records": int(mask.sum()),
                **calculate_metrics(
                    y_true[mask],
                    y_pred[mask]
                )
            }

    return pd.DataFrame(results).T
