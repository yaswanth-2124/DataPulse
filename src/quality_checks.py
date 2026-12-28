
import pandas as pd


def run_quality_checks(df):

    results = {}

    # 1. Missing values
    results["missing_values"] = (
        df.isnull().sum().to_dict()
    )

    # 2. Duplicate records
    results["duplicate_rows"] = int(
        df.duplicated().sum()
    )

    # 3. Negative numerical values
    negative_values = {}

    for column in df.select_dtypes(include="number"):
        count = int((df[column] < 0).sum())

        if count > 0:
            negative_values[column] = count

    results["negative_values"] = negative_values

    # 4. Constant columns
    constant_columns = [
        column for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]

    results["constant_columns"] = constant_columns

    # 5. Data types
    results["data_types"] = {
        column: str(dtype)
        for column, dtype in df.dtypes.items()
    }

    # 6. Overall quality score
    total_cells = df.size

    missing_count = int(df.isnull().sum().sum())

    duplicate_count = int(df.duplicated().sum())

    if total_cells > 0:
        score = max(
            0,
            round(
                100 * (
                    1 - (
                        missing_count + duplicate_count
                    ) / total_cells
                ),
                2
            )
        )
    else:
        score = 0

    results["quality_score"] = score

    return results
