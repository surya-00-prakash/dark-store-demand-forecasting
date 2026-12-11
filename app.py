"""Streamlit app: daily stock planning, hourly staffing and model accuracy for a dark store.
Run: streamlit run app.py"""
import math
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Paths are built from this file's location, so the app works from any working folder.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from forecast import forecast_daily, forecast_hourly  # noqa: E402

# ---- page setup: title, banner and card styling ----
st.set_page_config(page_title="Dark Store Demand Forecasting | Surya Prakash", page_icon="🛵", layout="wide")
st.markdown("""<style>
.block-container{padding-top:3.5rem;max-width:1250px}
.hero{background:linear-gradient(120deg,#0f766e,#14b8a6);color:#fff;padding:18px 24px;border-radius:14px;margin-bottom:14px}
.hero h1{margin:0;font-size:1.7rem;color:#fff}.hero p{margin:4px 0 0;opacity:.9}
div[data-testid=stMetric]{background:#f0fdfa;border:1px solid #99f6e4;border-radius:12px;padding:10px 14px}
div[data-testid=stMetric] *{color:#134e4a!important}
button[data-baseweb=tab]{font-size:1rem;font-weight:600}
</style>
<div class="hero"><h1>🛵 Dark Store Demand Forecasting</h1>
<p>Daily product demand for stock planning and hourly orders for staffing. Models are trained on simulated data.</p></div>""",
unsafe_allow_html=True)
# Emoji shown next to each product in the product picker.
ICON = {"Milk 1L": "🥛", "Bread": "🍞", "Eggs (6)": "🥚", "Bananas 1kg": "🍌", "Tomatoes 1kg": "🍅", "Chips": "🥔",
        "Instant noodles": "🍜", "Cold drink 750ml": "🥤", "Ice cream": "🍦", "Curd 400g": "🥣", "Atta 5kg": "🌾",
        "Detergent 1kg": "🧴"}

def run(script):
    """Run one of the scripts in src/ (used to create data or retrain the model)."""
    subprocess.run([sys.executable, str(ROOT / "src" / script)], check=True, cwd=ROOT / "src")

@st.cache_resource   # load once, not on every click
def load_all():
    """Load models and data. Create the data or retrain if they are missing."""
    if not (ROOT / "data" / "hourly_orders.csv").exists(): run("generate_data.py")
    try:                                    # a model saved by another scikit-learn version fails to load: retrain
        M = joblib.load(ROOT / "models" / "forecast_models.joblib")
    except Exception:
        run("train.py"); M = joblib.load(ROOT / "models" / "forecast_models.joblib")
    d = pd.read_csv(ROOT / "data" / "daily_sku_sales.csv", parse_dates=["date"])
    h = pd.read_csv(ROOT / "data" / "hourly_orders.csv", parse_dates=["date"])
    c = pd.read_csv(ROOT / "data" / "calendar.csv", parse_dates=["date"])
    return M, d, h, c

M, daily, hourly, cal = load_all()
# ---- sidebar: choose the store ----
stores = list(M["stores"]); skus = list(M["skus"])
last = daily.date.max()
st.sidebar.write(f"📅 Data until **{last:%d %b %Y}**. Forecasts start {last + pd.Timedelta(days=1):%d %b %Y}.")
store = st.sidebar.selectbox("🏬 Dark store", stores)

# Three tabs: stock (daily), staffing (hourly), accuracy.
tab1, tab2, tab3 = st.tabs(["📦 Stock planning", "🧑‍🍳 Staffing", "🎯 Model accuracy"])

def scenario_editor(key, days, with_promo=False):
    dates = pd.date_range(last + pd.Timedelta(days=1), periods=days)
    cols = {"date": dates.strftime("%a %d %b"), "rain": False, "festival": False}
    if with_promo: cols["promo"] = False
    ed = st.data_editor(pd.DataFrame(cols), hide_index=True, disabled=["date"], key=key)
    return ed

# ---------- Tab 1: how many units of a product to order ----------
with tab1:
    sku = st.selectbox("Product", skus, format_func=lambda x: f"{ICON.get(x, '📦')}  {x}")
    st.write("Tick the days with expected rain, a festival or a promotion on this product:")
    ed = scenario_editor(f"ed1_{store}_{sku}", 7, True)
    fc = forecast_daily(M, daily, cal, store, sku, 7, rain=ed.rain.astype(int).values,
                        festival=ed.festival.astype(int).values, promo=ed.promo.astype(int).values)
    hist = daily[(daily.store == store) & (daily.sku == sku)].set_index("date").units_sold.tail(28)
    chart = pd.concat([hist.rename("actual"), fc.set_index("date").forecast_units.rename("forecast")], axis=1)
    st.line_chart(chart)
    c1, c2, c3 = st.columns(3)
    cover = c1.slider("Days of cover to order for", 1, 7, 2)
    service = c2.selectbox("Service level", [0.90, 0.95, 0.98], index=1, format_func=lambda x: f"{x:.0%}")
    stock = c3.number_input("Units in stock now", 0, 100000, 0)
    # z = how many standard deviations of forecast error to keep as safety stock for the chosen service level.
    z = {0.90: 1.28, 0.95: 1.65, 0.98: 2.05}[service]
    sigma = M["sku_sigma"].get(sku, 0)
    # Order = forecast for the cover days + safety stock - what is already in stock (never below 0).
    need = fc.forecast_units.head(cover).sum(); safety = z * sigma * math.sqrt(cover)
    order = max(0, math.ceil(need + safety - stock))
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("📈 Next 7 days", f"{fc.forecast_units.sum():.0f} units")
    k2.metric(f"🗓️ Next {cover} day(s)", f"{need:.0f} units")
    k3.metric("🛡️ Safety stock", f"{safety:.0f} units")
    k4.metric("🛒 Order now", f"{order} units")
    st.dataframe(fc.assign(date=fc.date.dt.strftime("%a %d %b")), hide_index=True)

# ---------- Tab 2: how many pickers are needed in each hour ----------
with tab2:
    c1, c2 = st.columns(2)
    days = c1.slider("Days to forecast", 1, 3, 1)
    per_picker = c2.number_input("Orders one picker can pack per hour", 4, 30, 10)
    ed2 = scenario_editor(f"ed2_{store}_{days}", days)
    fh = forecast_hourly(M, hourly, cal, store, days, rain=ed2.rain.astype(int).values,
                         festival=ed2.festival.astype(int).values)
    # Pickers needed = orders that hour / orders one picker can pack per hour, rounded up.
    fh["pickers_needed"] = (fh.forecast_orders / per_picker).apply(math.ceil)
    for d, g in fh.groupby("date"):
        st.subheader(d.strftime("%A %d %b"))
        peak = g.loc[g.forecast_orders.idxmax()]
        k1, k2, k3 = st.columns(3)
        k1.metric("📦 Orders in the day", f"{g.forecast_orders.sum():.0f}")
        k2.metric("⏰ Peak hour", f"{int(peak.hour):02d}:00", f"{peak.forecast_orders:.0f} orders", delta_color="off")
        k3.metric("🧑‍🍳 Pickers at peak", f"{int(peak.pickers_needed)}")
        st.bar_chart(g.set_index("hour").forecast_orders)
        with st.expander("Hour-by-hour table"):
            st.dataframe(g[["hour", "forecast_orders", "pickers_needed"]], hide_index=True)

# ---------- Tab 3: test results (last 56 days, never seen in training) ----------
with tab3:
    m = M["metrics"]
    st.write(f"Tested on the last {m['daily']['test_days']} days, which the models never saw during training. "
             "WAPE = total absolute error / total sales (lower is better).")
    a, b = st.columns(2)
    a.subheader("Daily units per SKU")
    a.dataframe(pd.DataFrame({"WAPE": {"Gradient boosting model": m["daily"]["model_WAPE"],
                                      "Average of last 4 same weekdays": m["daily"]["avg_4_weeks_same_day_WAPE"],
                                      "Same day last week": m["daily"]["naive_last_week_WAPE"]}}).style.format("{:.1%}"))
    b.subheader("Hourly orders per store")
    b.dataframe(pd.DataFrame({"WAPE": {"Gradient boosting model": m["hourly"]["model_WAPE"],
                                      "Average of last 4 same weekday-hours": m["hourly"]["avg_4_weeks_same_hour_WAPE"],
                                      "Same hour last week": m["hourly"]["naive_last_week_WAPE"]}}).style.format("{:.1%}"))
    img = ROOT / "reports" / "forecast_check.png"
    if img.exists(): st.image(str(img))
