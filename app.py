import json
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Marketplace Demand Forecasting | Surya Prakash", page_icon="📈", layout="wide")
st.title("📈 Marketplace Demand Forecasting")
st.caption("Real data: about 97,000 orders from Olist, a Brazilian online marketplace (Jan 2017 - Aug 2018). Daily orders per product category, 7 days ahead, plus hourly staffing.")
M = json.load(open("models/metrics.json"))
fc = pd.read_csv("reports/forecast_next_7_days.csv", index_col=0)
rec = pd.read_csv("reports/recent_daily_orders.csv", index_col=0, parse_dates=True)
hp = pd.read_csv("reports/orders_by_hour_weekday.csv", index_col=0)

t1, t2, t3 = st.tabs(["Forecast by category", "Staffing by hour", "How accurate is it?"])
with t1:
    c = st.selectbox("Product category", M["top"])
    st.write(f"Forecast for the 7 days after the last day in the data ({M['end']}). Orders per day:")
    a, b = st.columns(2)
    a.subheader("Last 8 weeks (actual)"); a.line_chart(rec[c])
    b.subheader("Next 7 days (forecast)"); b.bar_chart(fc[c])
    st.metric("Forecast orders next 7 days", f"{fc[c].sum():.0f}", help="Sum of the daily forecasts")
with t2:
    st.write("Average orders per hour for each weekday (Feb-Aug 2018). Enter how many orders one picker can handle per hour.")
    rate = st.slider("Orders one picker can handle per hour", 1, 20, 5)
    day = st.selectbox("Weekday", list(hp.columns), index=0)
    need = (hp[day] / rate).apply(lambda v: int(-(-v // 1)))
    st.bar_chart(need.rename("Pickers needed"))
    st.caption("Pickers needed = orders in that hour / orders one picker can handle, rounded up. The marketplace peaks late morning to evening.")
with t3:
    r = M["results"]
    st.write(f"Tested on the last {M['test_days']} days of the data (never used for training). Error is WAPE: total miss divided by total orders, lower is better.")
    st.dataframe(pd.DataFrame({"Method": r.keys(), "Error (WAPE)": [f"{v:.1%}" for v in r.values()]}), hide_index=True)
    st.write("Gradient boosting is about 15% better than copying last week, and about equal to a simple 4-week average. Per-category numbers are noisy because most categories have only a few orders a day.")
    st.dataframe(pd.DataFrame(M["per_cat"], index=["Naive WAPE", "Model WAPE"]).T)
