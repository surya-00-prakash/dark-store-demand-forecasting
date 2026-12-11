"""Forecast the next days for one store (and SKU) using the saved models."""
import numpy as np
import pandas as pd
from common import temperature
from features import DAILY_NUM, HOURLY_NUM, daily_features, hourly_features

def future_calendar(dates, rain=None, festival=None):
    dates = pd.DatetimeIndex(dates)
    return pd.DataFrame({"date": dates, "temp": temperature(dates),
                         "rain": rain if rain is not None else 0, "festival": festival if festival is not None else 0,
                         "payday": (dates.day <= 5).astype(int), "dow": dates.dayofweek})

def forecast_daily(M, daily, cal, store, sku, days=7, rain=None, festival=None, promo=None):
    """Next `days` days after the last date in `daily`. rain/festival/promo: lists of 0/1 per day (default 0)."""
    # Keep ~10 weeks of history for this product: enough for the 28 day lags and rolling averages.
    h = daily[(daily.store == store) & (daily.sku == sku)].sort_values("date").tail(70)
    start = daily.date.max() + pd.Timedelta(days=1)
    dates = pd.date_range(start, periods=days)
    promo = np.array(promo if promo is not None else [0] * days)
    price = h.price.iloc[-1] if (h.promo.iloc[-1] == 0) else h[h.promo == 0].price.iloc[-1]
    # Future rows: units unknown (NaN), planned promo and the matching discounted price.
    fut = pd.DataFrame({"store": store, "sku": sku, "category": h.category.iloc[0], "date": dates, "units_sold": np.nan,
                        "price": np.where(promo == 1, round(price * 0.85, 1), price), "promo": promo, "stockout": 0})
    fcal = future_calendar(dates, rain, festival)
    cal_all = pd.concat([cal[cal.date < start], fcal], ignore_index=True)
    D = daily_features(pd.concat([h, fut], ignore_index=True), cal_all)
    # Build features on history + future, then keep only the future rows.
    D = D[D.date >= start].reset_index(drop=True)
    X = pd.concat([D[DAILY_NUM], D.store.map(M["stores"]).rename("store_id"), D.sku.map(M["skus"]).rename("sku_id")], axis=1)[M["daily_cols"]]
    return pd.DataFrame({"date": D.date, "forecast_units": np.round(M["daily_model"].predict(X), 1)})

def forecast_hourly(M, hourly, cal, store, days=1, rain=None, festival=None):
    h = hourly[hourly.store == store].sort_values(["date", "hour"])
    h = h[h.date >= h.date.max() - pd.Timedelta(days=35)]   # 5 weeks is enough for the 4-week lags
    start = hourly.date.max() + pd.Timedelta(days=1)
    dates = pd.date_range(start, periods=days)
    fut = pd.DataFrame([(store, d, hr, np.nan) for d in dates for hr in range(24)], columns=["store", "date", "hour", "orders"])
    cal_all = pd.concat([cal[cal.date < start], future_calendar(dates, rain, festival)], ignore_index=True)
    H = hourly_features(pd.concat([h, fut], ignore_index=True), cal_all)
    H = H[H.date >= start].reset_index(drop=True)
    X = pd.concat([H[HOURLY_NUM], H.store.map(M["stores"]).rename("store_id")], axis=1)[M["hourly_cols"]]
    return pd.DataFrame({"date": H.date, "hour": H.hour, "forecast_orders": np.round(M["hourly_model"].predict(X), 1)})
