"""Train daily (units per store/SKU) and hourly (orders per store) forecasts. Run: python src/train.py"""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from common import DATA, MODELS, REPORTS
from features import DAILY_NUM, HOURLY_NUM, daily_features, hourly_features

cal = pd.read_csv(DATA / "calendar.csv", parse_dates=["date"])
daily = pd.read_csv(DATA / "daily_sku_sales.csv", parse_dates=["date"])
hourly = pd.read_csv(DATA / "hourly_orders.csv", parse_dates=["date"])

# WAPE = total absolute error / total sales. MAE = average miss per row.
def wape(y, p): return float(np.abs(y - p).sum() / max(y.sum(), 1))
def mae(y, p): return float(np.abs(y - p).mean())

TEST_DAYS = 56                                                      # last 8 weeks are never used for training
cut = cal.date.max() - pd.Timedelta(days=TEST_DAYS - 1)
out = {}

# ---------------- daily SKU model ----------------
# Train on rows before the cut, test on the last 56 days. Stock-out days are skipped in both.
D = daily_features(daily, cal).dropna(subset=DAILY_NUM[:7])
stores, skus = sorted(D.store.unique()), sorted(D.sku.unique())
smap, kmap = {s: i for i, s in enumerate(stores)}, {s: i for i, s in enumerate(skus)}
def X_daily(d):
    d = d.reset_index(drop=True)
    return pd.concat([d[DAILY_NUM], d.store.map(smap).rename("store_id"), d.sku.map(kmap).rename("sku_id")], axis=1)
tr = D[(D.date < cut) & (D.stockout == 0)]; te = D[(D.date >= cut) & (D.stockout == 0)]
cat_mask = [c in ("store_id", "sku_id") for c in X_daily(tr.head(5)).columns]
# Poisson loss suits count data (units sold); store and product are treated as categories.
m_d = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.06, categorical_features=cat_mask, random_state=0)
m_d.fit(X_daily(tr), tr.units_sold)
p = m_d.predict(X_daily(te))
te = te.assign(pred=p, err=te.units_sold.values - p)
out["daily"] = {"test_days": TEST_DAYS,
                "model_WAPE": round(wape(te.units_sold, p), 4), "model_MAE": round(mae(te.units_sold, p), 2),
                "naive_last_week_WAPE": round(wape(te.units_sold, te.lag_7), 4),
                "avg_4_weeks_same_day_WAPE": round(wape(te.units_sold, te.mean_4wk_same_dow), 4)}
# Typical forecast error per product: used by the app for safety stock.
sku_sigma = te.groupby("sku").err.std().round(2).to_dict()

# ---------------- hourly orders model ----------------
# Same idea for hourly orders per store.
H = hourly_features(hourly, cal).dropna(subset=HOURLY_NUM[1:6])
def X_hourly(h):
    h = h.reset_index(drop=True)
    return pd.concat([h[HOURLY_NUM], h.store.map(smap).rename("store_id")], axis=1)
trh, teh = H[H.date < cut], H[H.date >= cut]
catm = [c == "store_id" for c in X_hourly(trh.head(5)).columns]
m_h = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.06, categorical_features=catm, random_state=0)
m_h.fit(X_hourly(trh), trh.orders)
ph = m_h.predict(X_hourly(teh)); teh = teh.assign(pred=ph)
out["hourly"] = {"model_WAPE": round(wape(teh.orders, ph), 4), "model_MAE": round(mae(teh.orders, ph), 2),
                 "naive_last_week_WAPE": round(wape(teh.orders, teh.lag_1w), 4),
                 "avg_4_weeks_same_hour_WAPE": round(wape(teh.orders, teh.mean_4wk_same_hour), 4)}
dt = teh.groupby(["store", "date"])[["orders", "pred"]].sum()
out["hourly"]["daily_total_orders_WAPE"] = round(wape(dt.orders, dt.pred), 4)
print(json.dumps(out, indent=1))

# Save everything the app needs: models, id maps, column order, errors, metrics.
joblib.dump({"daily_model": m_d, "hourly_model": m_h, "stores": smap, "skus": kmap, "sku_sigma": sku_sigma,
             "daily_cols": list(X_daily(tr.head(2)).columns), "hourly_cols": list(X_hourly(trh.head(2)).columns),
             "metrics": out}, MODELS / "forecast_models.joblib")
with open(REPORTS / "metrics.json", "w") as f: json.dump(out, f, indent=1)

# Chart: forecast vs actual for one product, and one day of hourly orders.
s0, k0 = stores[0], "Milk 1L"
z = te[(te.store == s0) & (te.sku == k0)]
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(z.date, z.units_sold, label="actual"); ax[0].plot(z.date, z.pred, label="forecast", ls="--"); ax[0].set_title(f"{k0}, {s0}: daily units (test weeks)"); ax[0].legend()
q = teh[(teh.store == s0) & (teh.date == teh.date.max())]
ax[1].bar(q.hour - 0.2, q.orders, 0.4, label="actual"); ax[1].bar(q.hour + 0.2, q.pred, 0.4, label="forecast"); ax[1].set_title(f"{s0}: orders per hour on {teh.date.max().date()}"); ax[1].legend()
plt.tight_layout(); plt.savefig(REPORTS / "forecast_check.png", dpi=110)
