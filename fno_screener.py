"""
STEP 1 - F&O Positioning Screener
---------------------------------
Downloads NSE's daily F&O bhavcopy (UDiFF format), works out for every F&O stock:
  - price change (near-month future)
  - total open interest (all expiries combined) and OI change
  - buildup type: Long Buildup / Short Buildup / Short Covering / Long Unwinding
  - options PCR (put OI / call OI)
Saves everything to a local SQLite database (fno.db) so history builds up day by day,
exports a CSV, and prints the top setups.

Usage:
  python fno_screener.py                    # latest trading day
  python fno_screener.py --date 2026-12-11  # a specific day
  python fno_screener.py --file path/to/BhavCopy_NSE_FO_....csv.zip   # use a file you downloaded manually
"""

import argparse
import io
import sqlite3
import sys
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "fno.db"
URL = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d}_F_0000.csv.zip"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/all-reports-derivatives",
}

# A move smaller than this (in %) is treated as "flat" and not classified
MIN_PRICE_MOVE = 0.25
MIN_OI_MOVE = 1.0


# ---------------------------------------------------------------- download
def download_bhavcopy(day: date) -> bytes | None:
    """Return the zip bytes for one day, or None if not published (holiday / too early)."""
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        session.get("https://www.nseindia.com", timeout=10)  # picks up cookies
    except requests.RequestException:
        pass
    url = URL.format(d=day.strftime("%Y%m%d"))
    try:
        r = session.get(url, timeout=30)
    except requests.RequestException as e:
        print(f"  network error for {day}: {e}")
        return None
    if r.status_code == 200 and r.content[:2] == b"PK":
        return r.content
    return None


def get_latest(start: date, max_back: int = 7) -> tuple[date, bytes]:
    for i in range(max_back):
        d = start - timedelta(days=i)
        if d.weekday() >= 5:  # skip Sat/Sun
            continue
        print(f"Trying {d} ...")
        content = download_bhavcopy(d)
        if content:
            return d, content
        time.sleep(1)
    sys.exit("Could not download a bhavcopy. NSE may not have published today's file yet "
             "(it usually comes out in the evening), or it's blocking requests. "
             "Download it manually from nseindia.com/all-reports-derivatives and use --file.")


def read_bhavcopy(raw: bytes | Path) -> pd.DataFrame:
    if isinstance(raw, Path):
        if raw.suffix == ".csv":
            return pd.read_csv(raw)
        raw = raw.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        return pd.read_csv(z.open(name))


# ---------------------------------------------------------------- analysis
def classify(price_pct: float, oi_pct: float) -> str:
    if abs(price_pct) < MIN_PRICE_MOVE or abs(oi_pct) < MIN_OI_MOVE:
        return "Neutral"
    if price_pct > 0 and oi_pct > 0:
        return "Long Buildup"
    if price_pct < 0 and oi_pct > 0:
        return "Short Buildup"
    if price_pct > 0 and oi_pct < 0:
        return "Short Covering"
    return "Long Unwinding"


def analyse(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    df.columns = [c.strip() for c in df.columns]
    trade_date = str(df["TradDt"].iloc[0])

    num_cols = ["ClsPric", "PrvsClsgPric", "SttlmPric", "UndrlygPric",
                "OpnIntrst", "ChngInOpnIntrst", "TtlTradgVol", "TtlTrfVal"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["XpryDt"] = pd.to_datetime(df["XpryDt"], errors="coerce")
    df["TckrSymb"] = df["TckrSymb"].str.strip()
    df["FinInstrmTp"] = df["FinInstrmTp"].str.strip()

    fut = df[df["FinInstrmTp"].isin(["STF", "IDF"])].copy()
    opt = df[df["FinInstrmTp"].isin(["STO", "IDO"])].copy()

    rows = []
    for sym, g in fut.groupby("TckrSymb"):
        g = g.sort_values("XpryDt")
        near = g.iloc[0]
        close = near["ClsPric"] or near["SttlmPric"]
        prev = near["PrvsClsgPric"]
        if not prev or not close:
            continue
        price_pct = (close - prev) / prev * 100
        oi = g["OpnIntrst"].sum()
        oi_chg = g["ChngInOpnIntrst"].sum()
        prev_oi = oi - oi_chg
        oi_pct = (oi_chg / prev_oi * 100) if prev_oi > 0 else 0.0
        rows.append({
            "date": trade_date,
            "symbol": sym,
            "type": "INDEX" if near["FinInstrmTp"] == "IDF" else "STOCK",
            "fut_close": round(close, 2),
            "spot": round(near["UndrlygPric"], 2),
            "price_chg_pct": round(price_pct, 2),
            "fut_oi": int(oi),
            "oi_chg": int(oi_chg),
            "oi_chg_pct": round(oi_pct, 2),
            "fut_volume": int(g["TtlTradgVol"].sum()),
            "fut_turnover_cr": round(g["TtlTrfVal"].sum() / 1e7, 2),
            "buildup": classify(price_pct, oi_pct),
        })
    out = pd.DataFrame(rows)

    # options: PCR by open interest
    if not opt.empty:
        opt["OptnTp"] = opt["OptnTp"].str.strip()
        oi_by = opt.pivot_table(index="TckrSymb", columns="OptnTp",
                                values="OpnIntrst", aggfunc="sum").fillna(0)
        oi_by["pcr"] = (oi_by.get("PE", 0) / oi_by.get("CE", 1).replace(0, pd.NA)).round(2)
        out = out.merge(oi_by[["pcr"]], left_on="symbol", right_index=True, how="left")
    else:
        out["pcr"] = pd.NA

    # strength = how big both moves are together (simple ranking signal)
    out["strength"] = (out["price_chg_pct"].abs() * out["oi_chg_pct"].abs()).round(2)
    return out.sort_values("strength", ascending=False), trade_date


# ---------------------------------------------------------------- storage
def save(out: pd.DataFrame, trade_date: str) -> None:
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS fno_daily (
            date TEXT, symbol TEXT, type TEXT, fut_close REAL, spot REAL,
            price_chg_pct REAL, fut_oi INTEGER, oi_chg INTEGER, oi_chg_pct REAL,
            fut_volume INTEGER, fut_turnover_cr REAL, buildup TEXT, pcr REAL,
            strength REAL, PRIMARY KEY (date, symbol))""")
        con.execute("DELETE FROM fno_daily WHERE date = ?", (trade_date,))
        out.to_sql("fno_daily", con, if_exists="append", index=False)
    DATA_DIR.mkdir(exist_ok=True)
    out.to_csv(DATA_DIR / f"screener_{trade_date}.csv", index=False)


def report(out: pd.DataFrame, trade_date: str, top: int = 10) -> None:
    pd.set_option("display.width", 160)
    cols = ["symbol", "fut_close", "price_chg_pct", "oi_chg_pct", "pcr", "fut_turnover_cr"]
    print(f"\n===== F&O POSITIONING - {trade_date} =====")
    idx = out[out["type"] == "INDEX"]
    if not idx.empty:
        print("\nIndices:")
        print(idx[cols + ["buildup"]].to_string(index=False))
    stocks = out[out["type"] == "STOCK"]
    for b in ["Long Buildup", "Short Buildup", "Short Covering", "Long Unwinding"]:
        s = stocks[stocks["buildup"] == b].head(top)
        print(f"\n--- {b} ({(stocks['buildup'] == b).sum()} stocks) - top {len(s)} ---")
        print(s[cols].to_string(index=False) if not s.empty else "  none")
    print(f"\nSaved to {DB_PATH.name} and data/screener_{trade_date}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="YYYY-MM-DD (default: latest available)")
    ap.add_argument("--file", help="path to a manually downloaded bhavcopy .zip or .csv")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()

    if a.file:
        df = read_bhavcopy(Path(a.file))
    else:
        start = datetime.strptime(a.date, "%Y-%m-%d").date() if a.date else date.today()
        _, raw = get_latest(start, max_back=1 if a.date else 7)
        df = read_bhavcopy(raw)

    out, trade_date = analyse(df)
    save(out, trade_date)
    report(out, trade_date, a.top)


if __name__ == "__main__":
    main()
