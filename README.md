# Identifying_shopping_trens_AI-ML

this is my project of Identifying shopping trends with data analysis with AICTE

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Then open http://localhost:8501. Run the tests with `.venv/bin/python -m pytest`.

## What's here

| Path | Contents |
|---|---|
| `app.py` | Streamlit dashboard: filters, charts, segments, predictions, data checks, CSV export |
| `shopping_trends_app/` | Data loading, summaries, quality checks and models |
| `shopping_trends.csv` | 3,900 purchases, one per customer |
| `tests/` | Tests for the package and the dashboard |
| `*-checkpoint.ipynb` | Original EDA notebook (see note below) |

## What the data can and cannot tell you

- Removing discount, promo and gender drops the subscription model's ROC AUC from
  about 0.90 to 0.50 (guessing). No female customer has a discount or subscription,
  and every subscriber has a discount.
- Purchase amount is not predictable from these columns: a random forest does no
  better than always predicting the average.
- Customer segments overlap heavily (silhouette about 0.2).
- There are no dates, so there are no trends over time.

## Note on the original notebook

The notebook reads `Shopping Trends Data.csv`, which is not in this repository and has
different columns (orders, states of India, cities). It will not run against
`shopping_trends.csv`, and its conclusions do not apply to that file.
