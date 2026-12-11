# 📈 Marketplace Demand Forecasting (real Olist data)

**▶ [Try the live app](https://surya-dark-store-forecast.streamlit.app)** · by Surya Prakash

Forecasts daily orders for the 10 biggest product categories 7 days ahead and shows the hourly order pattern for staffing. Built on **real data**: about 97,000 orders from Olist, a Brazilian online marketplace (Jan 2017 - Aug 2018, CC BY-NC-SA 4.0). Python, pandas, scikit-learn (HistGradientBoosting with Poisson loss), Streamlit. The raw CSVs are not stored here (see `data/raw/README.md`).

## Results (last 70 days held out)
| Method | Error (WAPE) |
|---|---|
| Same weekday last week | 36.5% |
| Average of last 4 same weekdays | 31.5% |
| **Gradient boosting (Poisson)** | **31.2%** |

The model beats "copy last week" by about 15% but is only level with a simple 4-week average. Per-category daily counts are small (a few orders a day), which makes them noisy. I report that honestly instead of hiding the simple baseline.

## How it avoids cheating
Every feature uses data at least 7 days before the day being predicted (lags of 7, 14, 21 days and rolling means), so a 7-day forecast needs no guessed inputs. The test set is the last 70 days, never used to fit. Black Friday 2017, the biggest spike in the data, is a feature.

## Limits
- Only about 20 months of data, so seasonality is learned from one year.
- Olist is a marketplace, not a single dark store. I use the same method (7-day demand and hourly staffing) on real data.
- Forecasts are for the week after the data ends (late Aug 2018), a demo of the method.

## Run it
```bash
pip install -r requirements.txt
# download the Olist CSVs into data/raw/ (see data/raw/README.md)
python src/build.py
streamlit run app.py
```
