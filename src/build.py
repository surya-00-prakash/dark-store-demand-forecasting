"""Demand forecasting on real Olist orders: daily orders per category (7 days ahead) and hourly order pattern."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor

R = "data/raw/"
o = pd.read_csv(R + "olist_orders_dataset.csv", parse_dates=["order_purchase_timestamp"])
it = pd.read_csv(R + "olist_order_items_dataset.csv")
pr = pd.read_csv(R + "olist_products_dataset.csv")[["product_id", "product_category_name"]]
tr = pd.read_csv(R + "product_category_name_translation.csv")
cat = it.merge(pr, on="product_id").drop_duplicates("order_id")[["order_id", "product_category_name"]]
cat["cat"] = cat.product_category_name.map(dict(zip(tr.product_category_name, tr.product_category_name_english))).fillna(cat.product_category_name)
o = o[o.order_status != "canceled"].merge(cat[["order_id", "cat"]], on="order_id")
o = o[(o.order_purchase_timestamp >= "2017-01-01") & (o.order_purchase_timestamp < "2018-08-21")]  # months before 2017 and after Aug 2018 are almost empty
o["date"] = o.order_purchase_timestamp.dt.normalize()
print("orders used:", len(o), "from", o.date.min().date(), "to", o.date.max().date())

TOP = o.cat.value_counts().index[:10].tolist()
days = pd.date_range(o.date.min(), o.date.max())
daily = o[o.cat.isin(TOP)].groupby(["cat", "date"]).size().unstack(0).reindex(days).fillna(0)
BF = pd.Timestamp("2017-11-24")  # Black Friday 2017: the one big demand spike in the data


def feats(s, cat_name, idx):
    """Features only use data at least 7 days before the day predicted, so a 7-day-ahead forecast needs no guessing."""
    f = pd.DataFrame(index=idx)
    f["lag7"], f["lag14"], f["lag21"] = s.shift(7), s.shift(14), s.shift(21)
    f["mean7"] = s.shift(7).rolling(7).mean()
    f["mean28"] = s.shift(7).rolling(28).mean()
    f["mean14"] = s.shift(7).rolling(14).mean()
    f["same_dow_mean"] = (s.shift(7) + s.shift(14) + s.shift(21) + s.shift(28)) / 4
    f["dow"], f["month"] = idx.dayofweek, idx.month
    f["bf_window"] = ((idx - BF).days.to_series(index=idx).abs() <= 3).astype(int).values
    f["cat"] = TOP.index(cat_name)
    return f


rows = []
for c in TOP:
    f = feats(daily[c], c, daily.index); f["y"] = daily[c]; f["category"] = c; rows.append(f)
D = pd.concat(rows).dropna()
split = days[-70]  # test = last 10 weeks
train, test = D[D.index < split], D[D.index >= split]
X = [c for c in D.columns if c not in ("y", "category")]
m = HistGradientBoostingRegressor(loss="poisson", max_iter=150, learning_rate=0.04, max_depth=4, min_samples_leaf=40, l2_regularization=2.0, categorical_features=[X.index("cat")], random_state=42).fit(train[X], train.y)
test = test.assign(pred=m.predict(test[X]))
wape = lambda a, p: float(np.abs(a - p).sum() / a.sum())
res = {"Same weekday last week (naive)": wape(test.y, test.lag7), "Average of last 4 weeks, same weekday": wape(test.y, test[["lag7", "lag14", "lag21"]].mean(axis=1)),
       "Gradient boosting (Poisson)": wape(test.y, test.pred)}
res = {k: round(v, 3) for k, v in res.items()}
print(res)
per_cat = {c: [round(wape(g.y, g.lag7), 3), round(wape(g.y, g.pred), 3)] for c, g in test.groupby("category")}
final = HistGradientBoostingRegressor(loss="poisson", max_iter=150, learning_rate=0.04, max_depth=4, min_samples_leaf=40, l2_regularization=2.0, categorical_features=[X.index("cat")], random_state=42).fit(D[X], D.y)
joblib.dump(final, "models/demand_model.joblib")

# forecast the 7 days after the last day in the data (demo) for every top category
fut = pd.date_range(days[-1] + pd.Timedelta(days=1), periods=7)
ext = pd.date_range(days[0], fut[-1])
fc = {}
for c in TOP:
    s = daily[c].reindex(ext)
    f = feats(s.fillna(0), c, ext).loc[fut]
    fc[c] = np.round(final.predict(f[X]), 1)
fcdf = pd.DataFrame(fc, index=fut.strftime("%a %d %b"))
fcdf.to_csv("reports/forecast_next_7_days.csv")
daily[TOP].loc[days[-56]:].to_csv("reports/recent_daily_orders.csv")

# hourly pattern for staffing (all orders, last 6 months of data)
rec = o[o.order_purchase_timestamp >= "2018-02-01"]
hp = rec.groupby([rec.order_purchase_timestamp.dt.dayofweek, rec.order_purchase_timestamp.dt.hour]).size().unstack(0).fillna(0)
hp = (hp / rec.date.nunique() * 7).round(1)  # average orders per hour for that weekday
hp.columns = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]; hp.index.name = "hour"; hp.to_csv("reports/orders_by_hour_weekday.csv")
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.plot(hp.index, hp.mean(axis=1), color="#2f6fba", lw=2); ax.set_xlabel("Hour of day"); ax.set_ylabel("Avg orders per hour")
ax.set_title("Orders by hour (Feb-Aug 2018)"); plt.tight_layout(); plt.savefig("reports/orders_by_hour.png", dpi=120); plt.close()
json.dump({"top": TOP, "results": res, "per_cat": per_cat, "n_orders": int(len(o)), "start": str(days[0].date()), "end": str(days[-1].date()), "test_days": 70}, open("models/metrics.json", "w"), indent=1)
