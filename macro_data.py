"""
STEP 3 - Macro & Flows Data
---------------------------
Collects every evening:
  1. Market macro (Yahoo Finance): Nifty, Bank Nifty, sector indices, India VIX,
     USD/INR, crude, gold, copper, aluminium, US 10Y, dollar index, S&P 500, etc.
  2. US rates & credit (FRED, St. Louis Fed - no API key needed): 10Y, 2Y,
     Fed funds rate, high-yield credit spread
  3. NSE participant-wise open interest: how FIIs, DIIs, Pros and retail clients
     are positioned in index futures and options

For each series it works out 1-day, 5-day and 20-day change, whether it is above
its 50-day average, and where today's level sits in its 1-year range.
Everything is saved into fno.db (same database as Step 1) and a CSV in data/.

Usage:
  python macro_data.py              # normal daily run
  python macro_data.py --backfill 20   # also fetch the last 20 days of participant OI
"""

import argparse
import io
import sqlite3
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "fno.db"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}

# name: (yahoo symbol, group)
YAHOO = {
    "NIFTY":          ("^NSEI", "India"),
    "BANKNIFTY":      ("^NSEBANK", "India"),
    "INDIA_VIX":      ("^INDIAVIX", "India"),
    "NIFTY_IT":       ("^CNXIT", "Sector"),
    "NIFTY_METAL":    ("^CNXMETAL", "Sector"),
    "NIFTY_AUTO":     ("^CNXAUTO", "Sector"),
    "NIFTY_FMCG":     ("^CNXFMCG", "Sector"),
    "NIFTY_PHARMA":   ("^CNXPHARMA", "Sector"),
    "NIFTY_ENERGY":   ("^CNXENERGY", "Sector"),
    "NIFTY_REALTY":   ("^CNXREALTY", "Sector"),
    "NIFTY_PSU_BANK": ("^CNXPSUBANK", "Sector"),
    "USDINR":         ("INR=X", "FX & Commodities"),
    "BRENT":          ("BZ=F", "FX & Commodities"),
    "GOLD":           ("GC=F", "FX & Commodities"),
    "COPPER":         ("HG=F", "FX & Commodities"),
    "ALUMINIUM":      ("ALI=F", "FX & Commodities"),
    "NAT_GAS":        ("NG=F", "FX & Commodities"),
    "DXY":            ("DX-Y.NYB", "Global"),
    "US10Y":          ("^TNX", "Global"),
    "SP500":          ("^GSPC", "Global"),
    "NASDAQ":         ("^IXIC", "Global"),
    "US_VIX":         ("^VIX", "Global"),
    "HANG_SENG":      ("^HSI", "Global"),
    "CHINA_LARGECAP": ("FXI", "Global"),
}

# name: (FRED series id, group)
FRED = {
    "FRED_US10Y":   ("DGS10", "US Rates"),
    "FRED_US2Y":    ("DGS2", "US Rates"),
    "FED_FUNDS":    ("DFF", "US Rates"),
    "US_HY_SPREAD": ("BAMLH0A0HYM2", "US Rates"),
}

# series measured in % (yields, spreads): changes shown in basis points, not %
RATE_SERIES = {"US10Y", "FRED_US10Y", "FRED_US2Y", "FED_FUNDS", "US_HY_SPREAD"}


# ---------------------------------------------------------------- fetchers
def fetch_yahoo() -> pd.DataFrame:
    import yfinance as yf
    symbols = {sym: name for name, (sym, _) in YAHOO.items()}
    try:
        raw = yf.download(list(symbols), period="2y", interval="1d",
                          auto_adjust=False, progress=False, threads=True)
        close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    except Exception as e:
        print(f"  Yahoo download failed: {e}")
        return pd.DataFrame()
    close = close.rename(columns=symbols)
    long = close.reset_index().melt(id_vars=close.index.name or "Date",
                                    var_name="series", value_name="value")
    long.columns = ["date", "series", "value"]
    missing = sorted(set(YAHOO) - set(long.dropna()["series"]))
    if missing:
        print(f"  Yahoo returned no data for: {', '.join(missing)}")
    return long.dropna()


def fetch_fred() -> pd.DataFrame:
    frames = []
    for name, (sid, _) in FRED.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        try:
            r = requests.get(url, headers=UA, timeout=30)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text), na_values=".")
            df.columns = ["date", "value"]
            df["date"] = pd.to_datetime(df["date"])
            df = df[df["date"] >= pd.Timestamp.today() - pd.Timedelta(days=730)]
            df["series"] = name
            frames.append(df.dropna())
        except Exception as e:
            print(f"  FRED {sid} failed: {e}")
    return pd.concat(frames) if frames else pd.DataFrame()


def fetch_participant_oi(day: date) -> pd.DataFrame | None:
    url = (f"https://nsearchives.nseindia.com/content/nsccl/"
           f"fao_participant_oi_{day.strftime('%d%m%Y')}.csv")
    try:
        r = requests.get(url, headers=UA, timeout=30)
    except requests.RequestException:
        return None
    if r.status_code != 200 or "Client Type" not in r.text:
        return None
    lines = r.text.splitlines()
    start = next(i for i, l in enumerate(lines) if "Client Type" in l)
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    return parse_participant_oi(df, day)


def parse_participant_oi(df: pd.DataFrame, day: date) -> pd.DataFrame:
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(axis=1, how="all")
    df["Client Type"] = df["Client Type"].astype(str).str.strip().str.upper()
    df = df[df["Client Type"].isin(["CLIENT", "DII", "FII", "PRO"])].copy()
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip(),
                              errors="coerce").fillna(0)
    out = pd.DataFrame({
        "date": day.isoformat(),
        "participant": df["Client Type"],
        "idx_fut_long": df["Future Index Long"],
        "idx_fut_short": df["Future Index Short"],
        "idx_call_long": df["Option Index Call Long"],
        "idx_call_short": df["Option Index Call Short"],
        "idx_put_long": df["Option Index Put Long"],
        "idx_put_short": df["Option Index Put Short"],
        "stk_fut_long": df["Future Stock Long"],
        "stk_fut_short": df["Future Stock Short"],
    })
    out["idx_fut_net"] = out["idx_fut_long"] - out["idx_fut_short"]
    out["idx_fut_long_pct"] = (out["idx_fut_long"] /
                               (out["idx_fut_long"] + out["idx_fut_short"]) * 100).round(1)
    # options tilt: net calls held minus net puts held (positive = bullish tilt)
    out["idx_opt_tilt"] = ((out["idx_call_long"] - out["idx_call_short"]) -
                           (out["idx_put_long"] - out["idx_put_short"]))
    out["stk_fut_net"] = out["stk_fut_long"] - out["stk_fut_short"]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- features
def compute_features(prices: pd.DataFrame) -> pd.DataFrame:
    groups = {**{k: g for k, (_, g) in YAHOO.items()}, **{k: g for k, (_, g) in FRED.items()}}
    rows = []
    for name, g in prices.groupby("series"):
        s = g.sort_values("date").set_index("date")["value"].astype(float)
        if len(s) < 25:
            continue
        last = s.iloc[-1]
        is_rate = name in RATE_SERIES

        def chg(n):
            if len(s) <= n:
                return None
            prev = s.iloc[-1 - n]
            return round((last - prev) * 100, 1) if is_rate else round((last / prev - 1) * 100, 2)

        yr = s.tail(252)
        rng = yr.max() - yr.min()
        rows.append({
            "series": name,
            "group": groups.get(name, ""),
            "as_of": s.index[-1].strftime("%Y-%m-%d"),
            "value": round(last, 4),
            "unit_chg": "bp" if is_rate else "%",
            "chg_1d": chg(1),
            "chg_5d": chg(5),
            "chg_20d": chg(20),
            "above_50dma": bool(last > s.tail(50).mean()),
            "pctile_1y": round((last - yr.min()) / rng * 100) if rng else 50,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- storage
def save(prices, features, pois, run_date):
    with sqlite3.connect(DB_PATH) as con:
        if not prices.empty:
            p = prices.copy()
            p["date"] = pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d")
            p.to_sql("macro_prices", con, if_exists="replace", index=False)
        if not features.empty:
            con.execute("""CREATE TABLE IF NOT EXISTS macro_snapshot (
                run_date TEXT, series TEXT, "group" TEXT, as_of TEXT, value REAL,
                unit_chg TEXT, chg_1d REAL, chg_5d REAL, chg_20d REAL,
                above_50dma INTEGER, pctile_1y REAL, PRIMARY KEY (run_date, series))""")
            con.execute("DELETE FROM macro_snapshot WHERE run_date = ?", (run_date,))
            f = features.copy()
            f.insert(0, "run_date", run_date)
            f.to_sql("macro_snapshot", con, if_exists="append", index=False)
        for poi in pois:
            con.execute("""CREATE TABLE IF NOT EXISTS participant_oi (
                date TEXT, participant TEXT, idx_fut_long REAL, idx_fut_short REAL,
                idx_call_long REAL, idx_call_short REAL, idx_put_long REAL,
                idx_put_short REAL, stk_fut_long REAL, stk_fut_short REAL,
                idx_fut_net REAL, idx_fut_long_pct REAL, idx_opt_tilt REAL,
                stk_fut_net REAL, PRIMARY KEY (date, participant))""")
            con.execute("DELETE FROM participant_oi WHERE date = ?", (poi["date"].iloc[0],))
            poi.to_sql("participant_oi", con, if_exists="append", index=False)
    DATA_DIR.mkdir(exist_ok=True)
    if not features.empty:
        features.to_csv(DATA_DIR / f"macro_{run_date}.csv", index=False)


def participant_with_change() -> pd.DataFrame:
    try:
        with sqlite3.connect(DB_PATH) as con:
            df = pd.read_sql("SELECT * FROM participant_oi ORDER BY date", con)
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    df["idx_fut_net_chg"] = df.groupby("participant")["idx_fut_net"].diff()
    last = df["date"].max()
    return df[df["date"] == last]


# ---------------------------------------------------------------- report
def report(features: pd.DataFrame, run_date: str):
    pd.set_option("display.width", 160)
    print(f"\n===== MACRO SNAPSHOT - {run_date} =====")
    if features.empty:
        print("  no macro data fetched")
    else:
        cols = ["series", "value", "chg_1d", "chg_5d", "chg_20d", "unit_chg",
                "above_50dma", "pctile_1y"]
        for grp in ["India", "Sector", "FX & Commodities", "Global", "US Rates"]:
            g = features[features["group"] == grp]
            if not g.empty:
                print(f"\n--- {grp} ---")
                print(g[cols].to_string(index=False))

    p = participant_with_change()
    if not p.empty:
        print(f"\n--- Participant positioning (index F&O) - {p['date'].iloc[0]} ---")
        print(p[["participant", "idx_fut_long", "idx_fut_short", "idx_fut_net",
                 "idx_fut_net_chg", "idx_fut_long_pct", "idx_opt_tilt"]]
              .to_string(index=False))
        print("  idx_fut_long_pct: share of index-futures book that is long. "
              "idx_opt_tilt: >0 bullish options tilt, <0 bearish.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", type=int, default=0,
                    help="also fetch participant OI for this many past days")
    a = ap.parse_args()
    run_date = date.today().isoformat()

    print("Fetching Yahoo Finance ...")
    y = fetch_yahoo()
    print("Fetching FRED ...")
    f = fetch_fred()
    prices = pd.concat([d for d in (y, f) if not d.empty]) if not (y.empty and f.empty) else pd.DataFrame()
    features = compute_features(prices) if not prices.empty else pd.DataFrame()

    print("Fetching NSE participant-wise OI ...")
    pois = []
    for i in range(max(a.backfill, 7)):
        d = date.today() - timedelta(days=i)
        if d.weekday() >= 5:
            continue
        poi = fetch_participant_oi(d)
        if poi is not None:
            pois.append(poi)
            if not a.backfill:
                break  # normal run: just the latest available day
        time.sleep(0.5)
    if not pois:
        print("  participant OI not available (NSE not published yet or blocked)")

    save(prices, features, pois, run_date)
    report(features, run_date)
    if features.empty and not pois:
        raise SystemExit("No macro data could be fetched from any source.")


if __name__ == "__main__":
    main()
