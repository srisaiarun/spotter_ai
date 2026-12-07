
import numpy as np
import pandas as pd


CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
    "route",
    "equipment_route"
]


def haversine_distance(lat1, lon1, lat2, lon2):

    radius = 3958.8

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return radius * 2 * np.arcsin(np.sqrt(a))


def build_features(df, feature_set="core"):

    df = df.copy()

    features = pd.DataFrame(index=df.index)

    # Categorical features

    features["pickup"] = df["pickup"]
    features["delivery"] = df["delivery"]
    features["equipment"] = df["equipment"]

    features["route"] = (
        df["pickup"] + " -> " + df["delivery"]
    )

    features["equipment_route"] = (
        df["equipment"] + "_" + features["route"]
    )

    # Distance and weight

    features["distance"] = df["distance"]

    features["log_distance"] = np.log1p(
        df["distance"]
    )

    features["weight"] = df["weight"]

    features["log_weight"] = np.log1p(
        df["weight"]
    )

    features["weight_invalid"] = df["weight_invalid"]

    features["weight_missing"] = df["weight_missing"]

    features["weight_per_mile"] = (
        df["weight"] / df["distance"]
    )

    features["distance_weight"] = (
        df["distance"] * df["weight"] / 1000000
    )

    # Geographical features

    for col in [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon"
    ]:
        features[col] = df[col]

    features["latitude_difference"] = (
        df["delivery_lat"] - df["pickup_lat"]
    )

    features["longitude_difference"] = (
        df["delivery_lon"] - df["pickup_lon"]
    )

    features["absolute_latitude_difference"] = (
        features["latitude_difference"].abs()
    )

    features["absolute_longitude_difference"] = (
        features["longitude_difference"].abs()
    )

    features["haversine_distance"] = haversine_distance(
        df["pickup_lat"],
        df["pickup_lon"],
        df["delivery_lat"],
        df["delivery_lon"]
    )

    features["distance_ratio"] = (
        df["distance"]
        / features["haversine_distance"].replace(
            0, np.nan
        )
    )

    features["distance_difference"] = (
        df["distance"]
        - features["haversine_distance"]
    )

    features["midpoint_latitude"] = (
        df["pickup_lat"] + df["delivery_lat"]
    ) / 2

    features["midpoint_longitude"] = (
        df["pickup_lon"] + df["delivery_lon"]
    ) / 2

    # Temporal features

    dates = df["date"]

    features["month"] = dates.dt.month
    features["day"] = dates.dt.day
    features["day_of_week"] = dates.dt.dayofweek
    features["day_of_year"] = dates.dt.dayofyear
    features["quarter"] = dates.dt.quarter

    features["week_of_year"] = (
        dates.dt.isocalendar().week.astype(float)
    )

    features["is_weekend"] = (
        dates.dt.dayofweek >= 5
    ).astype(int)

    features["is_month_start"] = (
        dates.dt.is_month_start.astype(int)
    )

    features["is_month_end"] = (
        dates.dt.is_month_end.astype(int)
    )

    # Cyclical temporal encoding

    features["weekday_sin"] = np.sin(
        2 * np.pi * dates.dt.dayofweek / 7
    )

    features["weekday_cos"] = np.cos(
        2 * np.pi * dates.dt.dayofweek / 7
    )

    features["month_sin"] = np.sin(
        2 * np.pi * (dates.dt.month - 1) / 12
    )

    features["month_cos"] = np.cos(
        2 * np.pi * (dates.dt.month - 1) / 12
    )

    features["annual_sin"] = np.sin(
        2 * np.pi * (dates.dt.dayofyear - 1) / 365.25
    )

    features["annual_cos"] = np.cos(
        2 * np.pi * (dates.dt.dayofyear - 1) / 365.25
    )

    # Optional market features

    if feature_set in ["market", "full"]:

        features["market_index"] = df["market_index"]

        features["market_index_missing"] = (
            df["market_index_missing"]
        )

        features["distance_market"] = (
            df["distance"] * df["market_index"]
        )

    # Optional quote features

    if feature_set == "full":

        features["quote_signal"] = df["quote_signal"]

        features["quote_distance_interaction"] = (
            df["quote_signal"] * df["distance"]
        )

    # Ensure valid categorical values

    for col in CATEGORICAL_FEATURES:

        features[col] = (
            features[col]
            .fillna("Unknown")
            .astype(str)
        )

    # Remove infinite numerical values

    numeric_cols = features.select_dtypes(
        include=np.number
    ).columns

    features[numeric_cols] = (
        features[numeric_cols].replace(
            [np.inf, -np.inf], np.nan
        )
    )

    return features
