"""Simulated dark-store (quick commerce) data. SIMULATED: no real company data.
Run: python src/generate_data.py"""
import numpy as np
import pandas as pd
from common import DATA, SKUS, STORES, hour_profile, temperature

def generate(days=730, end="2026-12-10", seed=5):
    # Fixed seed: the same data every run.
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=end, periods=days)
    doy_f = rng.choice(np.arange(days), 28, replace=False)           # ~14 festival days a year
    cal = pd.DataFrame({"date": dates})
    cal["temp"] = temperature(dates) + np.round(rng.normal(0, 1.5, days), 1)
    cal["rain"] = (rng.random(days) < np.where(dates.month.isin([6, 7, 8, 9]), 0.45, 0.08)).astype(int)
    cal["festival"] = 0; cal.loc[doy_f, "festival"] = 1
    cal["payday"] = (dates.day <= 5).astype(int)
    cal["dow"] = dates.dayofweek
    t = np.arange(days)
    # Orders per day per store = base level x growth x weekday x rain x festival x payday x temperature.
    hourly, daily = [], []
    for s, (kind, base) in STORES.items():
        level = base * (1 + 0.0004 * t) * np.where(cal.dow >= 5, 1.15, np.where(cal.dow == 4, 1.08, 1.0)) \
            * (1 + 0.22 * cal.rain) * (1 + 0.30 * cal.festival) * (1 + 0.08 * cal.payday) * (1 + 0.004 * (cal.temp - 25))
        for i, d in enumerate(dates):
            # Split the day's orders over 24 hours (peaks differ for office and residential stores).
            share = hour_profile(kind, d.dayofweek >= 5)
            if cal.rain[i]: share = share * (1 + 0.25 * np.exp(-((np.arange(24) - 13) / 4) ** 2)); share /= share.sum()
            orders = rng.poisson(level[i] * share)
            hourly.append(pd.DataFrame({"store": s, "date": d, "hour": np.arange(24), "orders": orders}))
            total = int(orders.sum())
            # Units per product = orders x units-per-order x weather/payday/promo effects, with Poisson noise.
            for sku, (cat, per_order, price, tfx, rfx, pfx) in SKUS.items():
                promo = int(rng.random() < 0.06)
                mean = total * per_order * np.exp(tfx * (cal.temp[i] - 25)) * (rfx if cal.rain[i] else 1) \
                    * (pfx if cal.payday[i] else 1) * (1.4 if promo else 1.0) * (1.1 if cal.festival[i] else 1)
                units = int(rng.poisson(mean))
                stockout = int(rng.random() < 0.025)
                if stockout: units = int(units * rng.uniform(0.3, 0.8))   # sales lost when shelf is empty
                daily.append((s, sku, cat, d, units, round(price * (0.85 if promo else 1.0), 1), promo, stockout))
    hourly = pd.concat(hourly, ignore_index=True)
    daily = pd.DataFrame(daily, columns=["store", "sku", "category", "date", "units_sold", "price", "promo", "stockout"])
    return cal, hourly, daily

if __name__ == "__main__":
    cal, hourly, daily = generate()
    cal.to_csv(DATA / "calendar.csv", index=False); hourly.to_csv(DATA / "hourly_orders.csv", index=False)
    daily.to_csv(DATA / "daily_sku_sales.csv", index=False)
    print(cal.shape, hourly.shape, daily.shape)
    print("orders/day per store:", (hourly.groupby(["store", "date"]).orders.sum().groupby("store").mean()).round(0).to_dict())
    print("stockout share:", round(daily.stockout.mean(), 3))
