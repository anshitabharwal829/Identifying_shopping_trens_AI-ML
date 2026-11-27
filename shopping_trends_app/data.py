"""Loading, validating and filtering the shopping trends dataset."""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "shopping_trends.csv"

AMOUNT = "Purchase Amount (USD)"
AGE_BINS = [17, 30, 43, 56, 70]  # near-equal widths, so bar totals compare fairly
AGE_LABELS = ["18-30", "31-43", "44-56", "57-70"]
SEASONS = ["Spring", "Summer", "Fall", "Winter"]

REQUIRED_COLUMNS = {
    "Customer ID", "Age", "Gender", "Item Purchased", "Category", AMOUNT,
    "Location", "Size", "Color", "Season", "Review Rating",
    "Subscription Status", "Payment Method", "Shipping Type",
    "Discount Applied", "Promo Code Used", "Previous Purchases",
    "Preferred Payment Method", "Frequency of Purchases",
}


def load_data(path=DATA_PATH):
    """Read the CSV, check its columns and add an ``Age Group`` column."""
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    df["Age Group"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    return df


def filter_data(df, selections):
    """Keep rows matching every non-empty ``{column: [values]}`` selection."""
    for column, values in selections.items():
        if values:
            df = df[df[column].isin(values)]
    return df
