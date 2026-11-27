"""Streamlit dashboard. Run with: streamlit run app.py"""
import plotly.express as px
import streamlit as st

from shopping_trends_app import analysis, models
from shopping_trends_app.data import AGE_LABELS, SEASONS, filter_data, load_data

BLUE = "#2a78d6"
METRICS = {"Revenue (USD)": "revenue", "Purchases": "purchases",
           "Average purchase (USD)": "avg_purchase", "Average rating": "avg_rating"}
FREQUENCIES = ["Weekly", "Bi-Weekly", "Fortnightly", "Monthly",
               "Quarterly", "Every 3 Months", "Annually"]

st.set_page_config(page_title="Shopping Trends", layout="wide")

get_data = st.cache_data(load_data)
get_silhouettes = st.cache_data(models.silhouette_by_k)
get_segments = st.cache_data(models.segment_customers)
get_subscription = st.cache_data(models.subscription_model)
get_spend = st.cache_data(models.spend_model)


def bar(data, x, y, title, x_title, y_title="", order=None, horizontal=False):
    """Single-series bar chart with a zero baseline and a hover tooltip."""
    fig = px.bar(data, x=y if horizontal else x, y=x if horizontal else y,
                 orientation="h" if horizontal else "v", title=title)
    fig.update_traces(marker_color=BLUE, marker_cornerradius=4)
    fig.update_layout(bargap=0.35, margin=dict(l=10, r=10, t=50, b=10))
    category_axis = dict(title="" if horizontal else x_title)
    value_axis = dict(title=x_title if horizontal else y_title)
    if order:
        category_axis.update(categoryorder="array", categoryarray=order)
    if horizontal:
        category_axis["autorange"] = "reversed"
        fig.update_layout(yaxis=category_axis, xaxis=value_axis)
    else:
        fig.update_layout(xaxis=category_axis, yaxis=value_axis)
    st.plotly_chart(fig, width="stretch")


def breakdown(df, column, label, order=None, top=None):
    summary = analysis.summarise(df, column).sort_values(metric, ascending=False)
    if top:
        summary = summary.head(top)
    bar(summary, column, metric, f"{metric_label} by {label}",
        metric_label if top else "", order=order, horizontal=bool(top))


df_all = get_data()

st.title("Shopping Trends")
st.caption("Exploratory analysis and machine learning on shopping_trends.csv")

with st.sidebar:
    st.header("Filters")
    selections = {
        column: st.multiselect(column, options, placeholder="All")
        for column, options in {
            "Gender": sorted(df_all["Gender"].unique()),
            "Age Group": AGE_LABELS,
            "Category": sorted(df_all["Category"].unique()),
            "Season": SEASONS,
            "Location": sorted(df_all["Location"].unique()),
            "Subscription Status": ["Yes", "No"],
        }.items()
    }
    metric_label = st.selectbox("Chart measure", list(METRICS))
    metric = METRICS[metric_label]

df = filter_data(df_all, selections)
if df.empty:
    st.warning("No purchases match these filters.")
    st.stop()

k = analysis.kpis(df)
cols = st.columns(5)
cols[0].metric("Purchases", f"{k['customers']:,}")
cols[1].metric("Revenue", f"${k['revenue']:,}")
cols[2].metric("Average purchase", f"${k['avg_purchase']:.2f}")
cols[3].metric("Average rating", f"{k['avg_rating']:.2f}")
cols[4].metric("Subscribers", f"{k['subscription_rate']:.0%}")
st.download_button("Download filtered data (CSV)", df.to_csv(index=False),
                   "shopping_trends_filtered.csv", "text/csv")

products, customers, behaviour, segments, ml, quality = st.tabs(
    ["Products", "Customers", "Buying behaviour", "Segments", "Predictions", "Data quality"])

with products:
    left, right = st.columns(2)
    with left:
        breakdown(df, "Category", "category")
        breakdown(df, "Item Purchased", "item (top 10)", top=10)
        breakdown(df, "Size", "size", order=["S", "M", "L", "XL"])
    with right:
        breakdown(df, "Season", "season", order=SEASONS)
        breakdown(df, "Color", "colour (top 10)", top=10)

with customers:
    left, right = st.columns(2)
    with left:
        breakdown(df, "Age Group", "age group", order=AGE_LABELS)
        breakdown(df, "Gender", "gender")
    with right:
        breakdown(df, "Location", "state (top 15)", top=15)
    st.dataframe(analysis.summarise(df, "Location"), hide_index=True, width="stretch")

with behaviour:
    left, right = st.columns(2)
    with left:
        breakdown(df, "Frequency of Purchases", "purchase frequency", order=FREQUENCIES)
        breakdown(df, "Payment Method", "payment method")
    with right:
        breakdown(df, "Shipping Type", "shipping type")
        breakdown(df, "Discount Applied", "discount applied")

with segments:
    st.write("K-means groups customers by age, purchase amount, rating and previous purchases.")
    if len(df) < 50:
        st.info("Select at least 50 purchases to build segments.")
    else:
        n = st.slider("Number of segments", 2, 7, 4)
        scores = get_silhouettes(df)
        st.warning(
            f"Silhouette score at {n} segments: {scores[n]:.2f} (-1 to 1). Below about "
            "0.25 the groups overlap heavily: use them as convenient slices, "
            "not as distinct kinds of customer.")
        segmented, profile = get_segments(df, n)
        st.dataframe(profile.round(2), hide_index=True, width="stretch")
        bar(scores.rename_axis("k").reset_index(), "k", "silhouette",
            "Separation by number of segments", "Segments", "Silhouette score")
        st.download_button("Download segmented customers (CSV)", segmented.to_csv(index=False),
                           "customer_segments.csv", "text/csv")

with ml:
    st.write("Models are 5-fold cross-validated on the full dataset; filters do not apply here.")
    if st.button("Train and evaluate models"):
        st.session_state["trained"] = True
    if st.session_state.get("trained"):
        with st.spinner("Training..."):
            auc = get_subscription(df_all)
            mae = get_spend(df_all)

        st.subheader("Who subscribes?")
        for col, (name, value) in zip(st.columns(2), auc.items()):
            col.metric(f"ROC AUC: {name.lower()}", f"{value:.2f}")
        st.write("0.50 is guessing. A high score that disappears once discount, promo and "
                 "gender are removed comes from the artefacts listed under Data quality, "
                 "not from anything useful for targeting.")

        st.subheader("How much will a purchase be?")
        for col, (name, value) in zip(st.columns(2), mae.items()):
            col.metric(f"Typical error: {name.lower()}", f"${value:.2f}")
        st.write("If the model does not clearly beat the average, these columns "
                 "do not predict purchase amount.")

with quality:
    st.write("Checks run on the full dataset.")
    for message in analysis.data_warnings(df_all):
        st.warning(message)
    st.info("The data has no purchase dates, so trends over time cannot be measured. "
            "'Season' is a label on each row.")
    st.write(f"Rows: {len(df_all):,}. Missing values: {int(df_all.isna().sum().sum())}. "
             f"Duplicate rows: {int(df_all.duplicated().sum())}.")
