"""Feature building. Every lag is >= 7 days, so the next 7 days can be forecast in one step
(no recursive forecasting) - lags only use data that is already known."""
import numpy as np
import pandas as pd

def daily_features(df, cal):
    """df: store, sku, date, units_sold (NaN for future days), price, promo. cal: date, temp, rain, festival, payday, dow."""
    d = df.merge(cal, on="date", how="left").sort_values(["store", "sku", "date"]).reset_index(drop=True)
    # Days with an empty shelf under-report demand, so they must not feed the lags (they stay as NaN history).
    d["clean"] = d.units_sold.where(d.get("stockout", 0) == 0)
    g = d.groupby(["store", "sku"])["clean"]
    for k in (7, 14, 21, 28): d[f"lag_{k}"] = g.shift(k)
    d["mean_4wk_same_dow"] = d[["lag_7", "lag_14", "lag_21", "lag_28"]].mean(axis=1)
    for k in (7, 14, 21, 28): d[f"lag_{k}"] = d[f"lag_{k}"].fillna(d["mean_4wk_same_dow"])
    s7 = g.shift(7)
    d["roll_7"] = s7.groupby([d.store, d.sku]).rolling(7, min_periods=4).mean().reset_index(level=[0, 1], drop=True)
    d["roll_28"] = s7.groupby([d.store, d.sku]).rolling(28, min_periods=20).mean().reset_index(level=[0, 1], drop=True)
    d["month"] = d.date.dt.month
    return d

DAILY_NUM = ["lag_7", "lag_14", "lag_21", "lag_28", "mean_4wk_same_dow", "roll_7", "roll_28", "dow", "month",
             "festival", "rain", "temp", "payday", "promo", "price"]

def hourly_features(df, cal):
    """df: store, date, hour, orders (NaN for future)."""
    h = df.merge(cal, on="date", how="left").sort_values(["store", "date", "hour"]).reset_index(drop=True)
    g = h.groupby("store")["orders"]
    for k in (1, 2, 3, 4): h[f"lag_{k}w"] = g.shift(168 * k)
    h["mean_4wk_same_hour"] = h[["lag_1w", "lag_2w", "lag_3w", "lag_4w"]].mean(axis=1)
    return h

HOURLY_NUM = ["hour", "lag_1w", "lag_2w", "lag_3w", "lag_4w", "mean_4wk_same_hour", "dow", "festival", "rain", "temp", "payday"]
