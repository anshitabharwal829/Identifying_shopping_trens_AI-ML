"""Machine learning: segmentation, subscription and spend prediction."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from .data import AMOUNT

SEGMENT_FEATURES = ["Age", AMOUNT, "Review Rating", "Previous Purchases"]
SEED = 42

# Columns tied to the artefacts reported by analysis.data_warnings().
CONFOUNDED = ["Discount Applied", "Promo Code Used", "Gender"]


def _scaled(df):
    return StandardScaler().fit_transform(df[SEGMENT_FEATURES])


def silhouette_by_k(df, ks=range(2, 8)):
    """Cluster separation for each k (-1 to 1; below about 0.25 is weak)."""
    x = _scaled(df)
    scores = {
        k: silhouette_score(x, KMeans(k, n_init=10, random_state=SEED).fit_predict(x))
        for k in ks
    }
    return pd.Series(scores, name="silhouette")


def segment_customers(df, k=4):
    """Return (df with a ``Segment`` column, average profile of each segment)."""
    labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(_scaled(df))
    out = df.assign(Segment=labels + 1)
    profile = out.groupby("Segment")[SEGMENT_FEATURES].mean()
    profile.insert(0, "customers", out.groupby("Segment").size())
    return out, profile.reset_index()


def _features(df, drop):
    return pd.get_dummies(df.drop(columns=["Customer ID", "Age Group", *drop], errors="ignore"))


def subscription_model(df):
    """Compare cross-validated ROC AUC with and without confounded columns.

    0.5 AUC is no better than guessing.
    """
    y = df["Subscription Status"] == "Yes"
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    model = RandomForestClassifier(150, min_samples_leaf=10, random_state=SEED, n_jobs=-1)

    feature_sets = {
        "All columns": ["Subscription Status"],
        "Without discount, promo and gender": ["Subscription Status", *CONFOUNDED],
    }
    scores = {}
    for name, drop in feature_sets.items():
        x = _features(df, drop)
        scores[name] = cross_val_score(model, x, y, cv=cv, scoring="roc_auc").mean()
    return pd.Series(scores, name="roc_auc")


def spend_model(df):
    """Cross-validated mean absolute error (USD) against predicting the mean."""
    x = _features(df, [AMOUNT])
    y = df[AMOUNT]
    cv = KFold(5, shuffle=True, random_state=SEED)
    models = {
        "Always predict the average": DummyRegressor(),
        "Random forest": RandomForestRegressor(
            100, min_samples_leaf=20, random_state=SEED, n_jobs=-1
        ),
    }
    errors = {
        name: -cross_val_score(m, x, y, cv=cv, scoring="neg_mean_absolute_error").mean()
        for name, m in models.items()
    }
    return pd.Series(errors, name="mae_usd")
