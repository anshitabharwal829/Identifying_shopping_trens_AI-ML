import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from shopping_trends_app import analysis, models
from shopping_trends_app.data import AMOUNT, filter_data, load_data


@pytest.fixture(scope="module")
def df():
    return load_data()


def test_load_data(df):
    assert len(df) == 3900
    assert df["Age Group"].notna().all()


def test_load_data_rejects_other_schema(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_data(path)


def test_filter_data(df):
    out = filter_data(df, {"Gender": ["Female"], "Season": []})
    assert set(out["Gender"]) == {"Female"}
    assert len(filter_data(df, {})) == len(df)


def test_summaries_add_up(df):
    summary = analysis.summarise(df, "Category")
    assert summary["revenue"].sum() == analysis.kpis(df)["revenue"] == df[AMOUNT].sum()
    assert summary["purchases"].sum() == len(df)


def test_kpis_empty(df):
    assert analysis.kpis(df.iloc[0:0])["avg_purchase"] is None
    assert analysis.data_warnings(df.iloc[0:0]) == []


def test_warnings_find_known_artefacts(df):
    text = " ".join(analysis.data_warnings(df))
    assert "identical" in text
    assert "No Female customer" in text
    assert "Every subscriber" in text


def test_segments_cover_everyone(df):
    segmented, profile = models.segment_customers(df, 3)
    assert profile["customers"].sum() == len(df)
    assert set(segmented["Segment"]) == {1, 2, 3}
    pd.testing.assert_series_equal(segmented["Customer ID"], df["Customer ID"])


def test_subscription_score_depends_on_confounded_columns(df):
    auc = models.subscription_model(df)
    assert auc.iloc[0] > auc.iloc[1]
    assert abs(auc.iloc[1] - 0.5) < 0.05


def run_app():
    return AppTest.from_file("../app.py", default_timeout=180).run()


def test_app_renders():
    app = run_app()
    assert not app.exception
    assert app.metric[0].value == "3,900"


def test_app_trains_models():
    app = run_app()
    app.button[0].click().run()
    assert not app.exception
    assert any(m.label.startswith("ROC AUC") for m in app.metric)


def test_app_filters_and_small_selection():
    app = run_app()
    app.sidebar.multiselect[4].set_value(["Kansas"])
    app.sidebar.multiselect[3].set_value(["Summer"])
    app.sidebar.multiselect[0].set_value(["Female"]).run()
    assert not app.exception
