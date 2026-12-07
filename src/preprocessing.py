
import numpy as np
import pandas as pd


class FreightPreprocessor:

    NUMERIC_COLUMNS = [
        "distance",
        "weight",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "market_index",
        "quote_signal"
    ]

    CATEGORICAL_COLUMNS = [
        "pickup",
        "delivery",
        "equipment"
    ]

    def __init__(self):
        self.weight_medians = {}
        self.global_weight_median = None
        self.city_coordinates = None
        self.fitted = False

    def clean(self, df):

        df = df.copy()

        for col in self.CATEGORICAL_COLUMNS:
            if col in df.columns:
                df[col] = (
                    df[col]
                    .astype("string")
                    .str.strip()
                    .fillna("Unknown")
                    .astype(str)
                )

        for col in self.NUMERIC_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan

            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

            df[col] = df[col].replace(
                [np.inf, -np.inf], np.nan
            )

        df["date"] = pd.to_datetime(
            df["date"], errors="coerce"
        )

        df["weight_invalid"] = (
            df["weight"] <= 0
        ).astype(int)

        df["weight_missing"] = (
            df["weight"].isna()
        ).astype(int)

        df.loc[
            df["weight"] <= 0, "weight"
        ] = np.nan

        df.loc[
            df["distance"] <= 0, "distance"
        ] = np.nan

        df["market_index_missing"] = (
            df["market_index"].isna()
        ).astype(int)

        for prefix in ["pickup", "delivery"]:

            lat = f"{prefix}_lat"
            lon = f"{prefix}_lon"

            df.loc[
                ~df[lat].between(-90, 90), lat
            ] = np.nan

            df.loc[
                ~df[lon].between(-180, 180), lon
            ] = np.nan

        return df

    def fit(self, df):

        df = self.clean(df)

        self.weight_medians = (
            df.groupby("equipment")["weight"]
            .median()
            .to_dict()
        )

        self.global_weight_median = (
            df["weight"].median()
        )

        pickup_coordinates = df[
            ["pickup", "pickup_lat", "pickup_lon"]
        ].rename(columns={
            "pickup": "city",
            "pickup_lat": "lat",
            "pickup_lon": "lon"
        })

        delivery_coordinates = df[
            ["delivery", "delivery_lat", "delivery_lon"]
        ].rename(columns={
            "delivery": "city",
            "delivery_lat": "lat",
            "delivery_lon": "lon"
        })

        coordinates = pd.concat(
            [
                pickup_coordinates,
                delivery_coordinates
            ],
            ignore_index=True
        )

        self.city_coordinates = (
            coordinates.groupby("city")[
                ["lat", "lon"]
            ].median()
        )

        self.fitted = True

        return self

    def transform(self, df):

        if not self.fitted:
            raise RuntimeError(
                "Preprocessor must be fitted first."
            )

        df = self.clean(df)

        equipment_weights = (
            df["equipment"]
            .map(self.weight_medians)
        )

        df["weight"] = (
            df["weight"]
            .fillna(equipment_weights)
            .fillna(self.global_weight_median)
        )

        for prefix in ["pickup", "delivery"]:

            for coordinate in ["lat", "lon"]:

                col = f"{prefix}_{coordinate}"

                mapped_values = df[prefix].map(
                    self.city_coordinates[coordinate]
                )

                df[col] = df[col].fillna(
                    mapped_values
                )

        return df

    def fit_transform(self, df):

        return self.fit(df).transform(df)
