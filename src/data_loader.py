
import pandas as pd
from pathlib import Path


def load_dataset(file_path):
    """
    Load CSV or Excel datasets.
    Supports CSV, XLS and XLSX files.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    extension = file_path.suffix.lower()

    try:
        if extension == ".csv":
            df = pd.read_csv(file_path)

        elif extension in [".xlsx", ".xls"]:
            df = pd.read_excel(file_path)

        else:
            raise ValueError(
                "Unsupported file format. "
                "Use CSV or Excel files."
            )

        if df.empty:
            raise ValueError("The uploaded dataset is empty.")

        return df

    except pd.errors.EmptyDataError:
        raise ValueError("The CSV file contains no data.")

    except pd.errors.ParserError:
        raise ValueError("Unable to parse the dataset.")


def get_dataset_info(df):
    """
    Generate basic dataset information.
    """

    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": df.columns.tolist(),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage": round(
            df.memory_usage(deep=True).sum() / 1024, 2
        )
    }