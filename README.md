# 🛵 Dark Store Demand Forecasting (Python, scikit-learn, Streamlit)

**▶ [Try the live app](https://surya-dark-store-forecast.streamlit.app)**

Forecasts for a quick-commerce dark store: **daily units per product** (stock planning) and **hourly orders** (picker staffing).
Python, pandas, scikit-learn (HistGradientBoosting with Poisson loss), Streamlit.

> **Data is simulated** (`src/generate_data.py`): 6 stores, 12 products, 2 years, about 105,000 hourly rows and 52,000 daily product rows. It includes weekday and hour patterns, rain, festivals, paydays, temperature, promotions and stock-outs. Replace the CSVs in `data/` with real sales (same columns) to get real forecasts.

## Method
- **No data leakage:** every lag feature is at least 7 days old, so the next 7 days are forecast in one step with only known data. Features: same weekday in the last 4 weeks, 7 and 28 day rolling averages, weekday, month, payday, rain, temperature, festival, promo and price.
- **Time-ordered test:** the last 56 days are held out, never a random split. Stock-out days are left out of training and out of the lag features, because their sales were cut by empty shelves, not by demand.
- **Stock suggestion:** forecast for the cover days + safety stock (z x forecast error of that product x sqrt of cover days) minus current stock.
- **Staffing:** pickers needed per hour = forecast orders / orders one picker packs per hour.

## Results (WAPE = total absolute error / total sales, lower is better)
| Forecast | Model | Average of last 4 same weekdays | Same day last week |
|---|---|---|---|
| Daily units per product | **9.5%** | 15.2% | 18.5% |
| Hourly orders per store | **11.5%** | 13.5% | 16.9% |

Daily total orders per store are within **4.6%**. Part of the remaining error is random noise that no model can remove.

## Run it
```bash
pip install -r requirements.txt
python src/generate_data.py   # simulated data
python src/train.py           # trains both models, saves models/forecast_models.joblib
streamlit run app.py
```
The data and model files are not stored in git. If they are missing, the app creates them on first start (about 15 seconds).

In **VS Code**: File > Open Folder, open a terminal and run the commands above.

## Structure
```
app.py               Streamlit app: stock, staffing, accuracy
src/common.py        stores, products, seasonality helpers
src/generate_data.py simulated data
src/features.py      lag and rolling features
src/train.py         trains and evaluates both models
src/forecast.py      next-7-days forecast used by the app
reports/             metrics.json, forecast_check.png
```
