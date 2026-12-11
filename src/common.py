from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS, REPORTS = ROOT / "data", ROOT / "models", ROOT / "reports"
for _p in (DATA, MODELS, REPORTS): _p.mkdir(exist_ok=True)   # folders are not stored in git when empty

STORES = {  # store: (type, base orders per day)
    "DS1 Hazaribagh Central": ("residential", 900), "DS2 Matwari": ("residential", 700),
    "DS3 Court Road": ("office", 800), "DS4 Canary Hill": ("residential", 600),
    "DS5 Bus Stand": ("office", 1100), "DS6 Sindoor": ("residential", 500)}

# sku: (category, units per order, price INR, temperature effect, rain effect, payday effect)
SKUS = {
    "Milk 1L": ("Dairy", 0.30, 62, 0.0, 1.00, 1.0), "Bread": ("Bakery", 0.12, 45, 0.0, 1.00, 1.0),
    "Eggs (6)": ("Dairy", 0.10, 60, 0.0, 1.00, 1.0), "Bananas 1kg": ("Fruit & veg", 0.11, 55, 0.0, 0.95, 1.0),
    "Tomatoes 1kg": ("Fruit & veg", 0.10, 40, 0.0, 0.95, 1.0), "Chips": ("Snacks", 0.14, 20, 0.0, 1.20, 1.0),
    "Instant noodles": ("Snacks", 0.08, 14, 0.0, 1.35, 1.0), "Cold drink 750ml": ("Beverages", 0.12, 40, 0.05, 0.85, 1.0),
    "Ice cream": ("Frozen", 0.07, 50, 0.07, 0.80, 1.0), "Curd 400g": ("Dairy", 0.10, 35, 0.02, 1.00, 1.0),
    "Atta 5kg": ("Staples", 0.04, 240, 0.0, 1.00, 1.35), "Detergent 1kg": ("Home care", 0.025, 130, 0.0, 1.00, 1.30)}

def temperature(dates):
    """Seasonal temperature (C) used by the simulation; also the app's default forecast."""
    doy = pd.DatetimeIndex(dates).dayofyear.values
    return np.round(25 + 7 * np.sin(2 * np.pi * (doy - 100) / 365), 1)

def hour_profile(kind, weekend):
    h = np.arange(24)
    if kind == "office":
        w = 0.2 + 2.2 * np.exp(-((h - 13) / 2.2) ** 2) + 2.0 * np.exp(-((h - 19) / 2.0) ** 2)
    else:
        w = 0.2 + 2.4 * np.exp(-((h - 9) / 2.0) ** 2) + 2.6 * np.exp(-((h - 20) / 2.2) ** 2)
    if weekend: w = np.roll(w, 1) * 1.0
    w[:6] *= 0.15; w[23] *= 0.6                                   # store is quiet at night
    return w / w.sum()
