
from pathlib import Path

import pandas as pd

from src.preprocessing import FreightPreprocessor
from src.features import (
    build_features,
    CATEGORICAL_FEATURES
)

ROOT = Path(__file__).resolve().parent

train = pd.read_csv(
    ROOT / "data/train_test.csv"
)

validation = pd.read_csv(
    ROOT / "data/validation.csv"
)

december = pd.read_csv(
    ROOT / "data/december_chart_inputs.csv"
)

train["date"] = pd.to_datetime(train["date"])

# Chronological development split

train_split = train[
    train["date"] < "2025-09-01"
].copy()

validation_split = train[
    (train["date"] >= "2025-09-01")
    & (train["date"] < "2025-10-01")
].copy()

test_split = train[
    train["date"] >= "2025-10-01"
].copy()

print("CHRONOLOGICAL SPLIT")

print("Training:", train_split.shape)
print("Internal validation:", validation_split.shape)
print("Internal test:", test_split.shape)

# Fit only on initial training partition

preprocessor = FreightPreprocessor()

train_clean = preprocessor.fit_transform(
    train_split
)

validation_clean = preprocessor.transform(
    validation_split
)

test_clean = preprocessor.transform(
    test_split
)

final_clean = preprocessor.transform(
    validation
)

december_clean = preprocessor.transform(
    december
)

print("\nPREPROCESSING RESULTS")

print("Weight medians:")
print(preprocessor.weight_medians)

print("Global median weight:")
print(preprocessor.global_weight_median)

print(
    "Remaining training missing weights:",
    train_clean["weight"].isna().sum()
)

print(
    "Remaining final missing weights:",
    final_clean["weight"].isna().sum()
)

print(
    "Remaining negative weights:",
    (final_clean["weight"] < 0).sum()
)

# Test all feature configurations

for config in ["core", "market", "full"]:

    print(f"\nFEATURE CONFIGURATION: {config}")

    X_train = build_features(
        train_clean, config
    )

    X_val = build_features(
        validation_clean, config
    )

    X_test = build_features(
        test_clean, config
    )

    X_final = build_features(
        final_clean, config
    )

    X_december = build_features(
        december_clean, config
    )

    print("Training:", X_train.shape)
    print("Internal validation:", X_val.shape)
    print("Internal test:", X_test.shape)
    print("Final validation:", X_final.shape)
    print("December:", X_december.shape)

    assert list(X_train.columns) == list(X_val.columns)

    assert list(X_train.columns) == list(X_test.columns)

    assert list(X_train.columns) == list(X_final.columns)

    assert list(X_train.columns) == list(X_december.columns)

    assert "posted_rate" not in X_train.columns

    assert "load_id" not in X_train.columns

    print("Feature consistency: PASSED")

print("\nDECEMBER COORDINATES")

print(
    december_clean[
        [
            "pickup",
            "delivery",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon"
        ]
    ].head(1).to_string(index=False)
)

print("\nDECEMBER CORE MISSING FEATURES")

X_december = build_features(
    december_clean, "core"
)

print(
    X_december.isna().sum().loc[
        lambda x: x > 0
    ]
)

print("\nPIPELINE TEST COMPLETED SUCCESSFULLY")
