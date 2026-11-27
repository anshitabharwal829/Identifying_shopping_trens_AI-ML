"""Descriptive summaries and data quality checks."""
from .data import AMOUNT


def kpis(df):
    """Headline numbers. Averages are None when there are no rows."""
    empty = df.empty
    return {
        "customers": len(df),
        "revenue": int(df[AMOUNT].sum()),
        "avg_purchase": None if empty else float(df[AMOUNT].mean()),
        "avg_rating": None if empty else float(df["Review Rating"].mean()),
        "subscription_rate": None if empty else float((df["Subscription Status"] == "Yes").mean()),
    }


def summarise(df, by):
    """Purchases, revenue, average spend and rating per value of ``by``."""
    out = df.groupby(by, observed=True).agg(
        purchases=(AMOUNT, "size"),
        revenue=(AMOUNT, "sum"),
        avg_purchase=(AMOUNT, "mean"),
        avg_rating=("Review Rating", "mean"),
    )
    return out.sort_values("revenue", ascending=False).reset_index()


def data_warnings(df):
    """Patterns in the data that would make a naive conclusion wrong."""
    warnings = []
    if df.empty:
        return warnings

    if (df["Discount Applied"] == df["Promo Code Used"]).all():
        warnings.append(
            "'Discount Applied' and 'Promo Code Used' are identical in every row, "
            "so they carry one piece of information, not two."
        )

    for column in ["Discount Applied", "Subscription Status"]:
        rates = (df[column] == "Yes").groupby(df["Gender"]).mean()
        if len(rates) > 1 and rates.min() == 0 and rates.max() > 0:
            groups = ", ".join(rates[rates == 0].index)
            warnings.append(
                f"No {groups} customer has '{column}' = Yes. This looks like a "
                "collection or generation artefact; do not read it as behaviour."
            )

    subscribed = df["Subscription Status"] == "Yes"
    if subscribed.any() and (df.loc[subscribed, "Discount Applied"] == "Yes").all():
        warnings.append(
            "Every subscriber received a discount, so the effect of subscribing "
            "cannot be separated from the effect of discounting."
        )
    return warnings
