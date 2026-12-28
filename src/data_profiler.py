
import pandas as pd


def profile_dataset(df):

    profile = {}

    profile["overview"] = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "total_cells": df.size,
        "memory_usage_kb": round(
            df.memory_usage(deep=True).sum() / 1024, 2
        )
    }

    profile["column_analysis"] = {}

    for column in df.columns:

        series = df[column]

        column_info = {
            "data_type": str(series.dtype),
            "missing_values": int(series.isnull().sum()),
            "missing_percentage": round(
                series.isnull().mean() * 100, 2
            ),
            "unique_values": int(series.nunique())
        }

        if pd.api.types.is_numeric_dtype(series):

            column_info["statistics"] = {
                "mean": round(series.mean(), 2),
                "median": round(series.median(), 2),
                "minimum": series.min(),
                "maximum": series.max(),
                "standard_deviation": round(
                    series.std(), 2
                )
            }

        else:

            column_info["top_values"] = (
                series.value_counts()
                .head(5)
                .to_dict()
            )

        profile["column_analysis"][column] = column_info

    return profile