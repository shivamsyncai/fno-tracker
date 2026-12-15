"""
STEP 4 - Scorer & Shortlist
---------------------------
Combines everything collected in Steps 1 and 3 into one score per F&O stock:

  pos_today   today's buildup (long/short buildup, covering, unwinding), sized by strength
  pos_5d      the same idea over the last 5 sessions (needs 5+ days of history)
  macro       is the stock's sector getting a macro tailwind or headwind?
              (from sector_map.yaml: driver's 5-day move vs its normal size x weight)
  momentum    is the sector index beating or lagging Nifty over 20 days?
  rel_str     is the stock beating or lagging Nifty futures over 5 days?

Positive score = bullish setup, negative = bearish. "agree" counts how many components
point the same way as the total; the shortlist only keeps setups where most agree.
It also flags DIVERGENCES: strong F&O positioning that goes against the macro picture.

Outputs: printed shortlist, table `shortlist` in fno.db, data/shortlist_<date>.csv and
data/packet_<date>.json (everything Claude will need in Step 5).

Usage:  python scorer.py            python scorer.py --top 10
"""

import argparse
import json
import math
import sqlite3
from pathlib import Path

import pandas as pd
import requests
import yaml

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "fno.db"
MAP_PATH = BASE_DIR / "sector_map.yaml"
RATE_SERIES = {"US10Y", "FRED_US10Y", "FRED_US2Y", "FED_FUNDS", "US_HY_SPREAD"}
SIGN = {"Long Buildup": 1, "Short Buildup": -1, "Short Covering": 0.5,
        "Long Unwinding": -0.5, "Neutral": 0}
WEIGHTS = {"pos_today": 1.0, "pos_5d": 1.0, "macro": 1.0, "momentum": 0.5, "rel_str": 0.75}


def clip(x, lo=-3.0, hi=3.0):
    return max(lo, min(hi, x))


# ---------------------------------------------------------------- loading
def load():
    with sqlite3.connect(DB_PATH) as con:
        fno = pd.read_sql("SELECT * FROM fno_daily", con)
        try:
            prices = pd.read_sql("SELECT * FROM macro_prices", con)
            snap = pd.read_sql("SELECT * FROM macro_snapshot WHERE run_date = "
                               "(SELECT MAX(run_date) FROM macro_snapshot)", con)
        except Exception:
            prices, snap = pd.DataFrame(), pd.DataFrame()
        try:
            poi = pd.read_sql("SELECT * FROM participant_oi ORDER BY date", con)
        except Exception:
            poi = pd.DataFrame()
    return fno, prices, snap, poi


def load_map():
    cfg = yaml.safe_load(MAP_PATH.read_text())
    stock_sector = {str(s): sec for sec, syms in cfg["stocks"].items() for s in syms}
    return cfg["sectors"], stock_sector


def fetch_ban_list() -> set:
    try:
        r = requests.get("https://nsearchives.nseindia.com/content/fo/fo_secban.csv",
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        if r.status_code != 200:
            return set()
        lines = r.text.strip().splitlines()[1:]
        return {l.split(",")[-1].strip() for l in lines if l.strip()}
    except requests.RequestException:
        return set()


# ---------------------------------------------------------------- macro
def driver_z(prices: pd.DataFrame) -> dict:
    """5-day move of each macro series, divided by its typical 5-day move (1 year)."""
    out = {}
    for name, g in prices.groupby("series"):
        s = g.sort_values("date")["value"].astype(float).reset_index(drop=True)
        if len(s) < 60:
            continue
        ch = s.diff(5) if name in RATE_SERIES else s.pct_change(5)
        sd = ch.tail(252).std()
        if sd and not math.isnan(sd) and not math.isnan(ch.iloc[-1]):
            raw = ch.iloc[-1] * (100 if name in RATE_SERIES else 100)  # bp or %
            out[name] = {"z": round(ch.iloc[-1] / sd, 2), "chg_5d": round(raw, 2),
                         "unit": "bp" if name in RATE_SERIES else "%"}
    return out


def sector_scores(sectors: dict, z: dict, snap: pd.DataFrame) -> dict:
    chg20 = dict(zip(snap["series"], snap["chg_20d"])) if not snap.empty else {}
    nifty20 = chg20.get("NIFTY")
    res = {}
    for sec, cfg in sectors.items():
        contribs = []
        for drv, w in (cfg.get("drivers") or {}).items():
            if drv in z:
                contribs.append((drv, w * z[drv]["z"], z[drv]))
        macro = clip(sum(c[1] for c in contribs))
        idx = cfg.get("index")
        mom, rel = 0.0, None
        if idx and idx in chg20 and nifty20 is not None and chg20[idx] is not None:
            rel = chg20[idx] - nifty20
            mom = clip(rel / 3)
        top = sorted(contribs, key=lambda c: -abs(c[1]))[:2]
        res[sec] = {"macro": round(macro, 2), "momentum": round(mom, 2), "index": idx,
                    "index_vs_nifty_20d": None if rel is None else round(rel, 2),
                    "drivers": [{"series": d, "contribution": round(c, 2),
                                 "chg_5d": info["chg_5d"], "unit": info["unit"]}
                                for d, c, info in top]}
    return res


# ---------------------------------------------------------------- stocks
def stock_scores(fno, sectors_sc, stock_sector, banned):
    last = fno["date"].max()
    dates = sorted(fno["date"].unique())
    d5 = dates[-6] if len(dates) >= 6 else None
    today = fno[fno["date"] == last].set_index("symbol")
    past = fno[fno["date"] == d5].set_index("symbol") if d5 else None

    def ret5(sym):
        if past is None or sym not in past.index or sym not in today.index:
            return None
        return (today.at[sym, "fut_close"] / past.at[sym, "fut_close"] - 1) * 100

    nifty5 = ret5("NIFTY")
    nifty1 = today.at["NIFTY", "price_chg_pct"] if "NIFTY" in today.index else 0.0

    rows, unmapped = [], []
    for sym, r in today[today["type"] == "STOCK"].iterrows():
        sec = stock_sector.get(sym)
        if sec is None:
            unmapped.append(sym)
        ssc = sectors_sc.get(sec, {"macro": 0, "momentum": 0, "drivers": []})

        pos_today = SIGN.get(r["buildup"], 0) * min(math.sqrt(max(r["strength"], 0)) / 2, 3)

        p5, oi5, pos_5d = None, None, 0.0
        if past is not None and sym in past.index and past.at[sym, "fut_oi"] > 0:
            p5 = ret5(sym)
            oi5 = (r["fut_oi"] / past.at[sym, "fut_oi"] - 1) * 100
            if abs(p5) >= 0.5 and abs(oi5) >= 2:
                kind = ("Long Buildup" if p5 > 0 and oi5 > 0 else
                        "Short Buildup" if p5 < 0 and oi5 > 0 else
                        "Short Covering" if p5 > 0 else "Long Unwinding")
                pos_5d = SIGN[kind] * min(math.sqrt(abs(p5 * oi5)) / 3, 3)

        if p5 is not None and nifty5 is not None:
            rel = p5 - nifty5
        else:
            rel = r["price_chg_pct"] - nifty1
        rel_str = clip(rel / 2)

        comp = {"pos_today": pos_today, "pos_5d": pos_5d, "macro": ssc["macro"],
                "momentum": ssc["momentum"], "rel_str": rel_str}
        total = sum(WEIGHTS[k] * v for k, v in comp.items())
        sign = 1 if total > 0 else -1
        agree = sum(1 for v in comp.values() if abs(v) >= 0.25 and (v > 0) == (sign > 0))
        active = sum(1 for v in comp.values() if abs(v) >= 0.25)

        rows.append({
            "date": last, "symbol": sym, "sector": sec or "UNMAPPED",
            "score": round(total, 2), "agree": agree, "active": active,
            **{k: round(v, 2) for k, v in comp.items()},
            "fut_close": r["fut_close"], "price_chg_pct": r["price_chg_pct"],
            "oi_chg_pct": r["oi_chg_pct"], "buildup": r["buildup"], "pcr": r.get("pcr"),
            "price_5d_pct": None if p5 is None else round(p5, 2),
            "oi_5d_pct": None if oi5 is None else round(oi5, 2),
            "in_ban": sym in banned,
            "reasons": reasons(r, p5, oi5, sec, ssc, rel),
        })
    return pd.DataFrame(rows), unmapped, len(dates)


def reasons(r, p5, oi5, sec, ssc, rel):
    out = []
    if r["buildup"] != "Neutral":
        out.append(f"{r['buildup']} today (price {r['price_chg_pct']:+.1f}%, OI {r['oi_chg_pct']:+.1f}%)")
    if p5 is not None:
        out.append(f"5 sessions: price {p5:+.1f}%, OI {oi5:+.1f}%")
    for d in ssc.get("drivers", []):
        if abs(d["contribution"]) >= 0.3:
            word = "tailwind" if d["contribution"] > 0 else "headwind"
            out.append(f"{sec} {word}: {d['series']} {d['chg_5d']:+.1f}{d['unit']} in 5d")
    if ssc.get("index_vs_nifty_20d") is not None and abs(ssc["index_vs_nifty_20d"]) >= 1:
        v = ssc["index_vs_nifty_20d"]
        out.append(f"{ssc['index']} {'beating' if v > 0 else 'lagging'} Nifty by {abs(v):.1f}% (20d)")
    if abs(rel) >= 1:
        out.append(f"{'Outperforming' if rel > 0 else 'Underperforming'} Nifty by {abs(rel):.1f}%")
    if r.get("pcr") is not None and not pd.isna(r.get("pcr")):
        out.append(f"PCR {r['pcr']:.2f}")
    return "; ".join(out)


# ---------------------------------------------------------------- regime
def market_regime(snap, poi):
    s = snap.set_index("series") if not snap.empty else pd.DataFrame()
    reg = {}
    for k in ["NIFTY", "BANKNIFTY", "INDIA_VIX", "USDINR", "BRENT", "US10Y", "DXY"]:
        if k in s.index:
            reg[k] = {c: s.at[k, c] for c in ["value", "chg_1d", "chg_5d", "chg_20d",
                                               "above_50dma", "pctile_1y"]}
    if not poi.empty:
        fii = poi[poi["participant"] == "FII"].sort_values("date")
        if len(fii):
            lastf = fii.iloc[-1]
            reg["FII_index_futures"] = {
                "date": lastf["date"], "net": int(lastf["idx_fut_net"]),
                "long_pct": float(lastf["idx_fut_long_pct"]),
                "net_chg_1d": int(lastf["idx_fut_net"] - fii.iloc[-2]["idx_fut_net"]) if len(fii) > 1 else None,
                "net_chg_5d": int(lastf["idx_fut_net"] - fii.iloc[-6]["idx_fut_net"]) if len(fii) > 5 else None,
            }
    return reg


# ---------------------------------------------------------------- shortlist
def build_shortlist(df, top):
    ok = df[~df["in_ban"]]
    bull = ok[(ok["score"] > 0) & (ok["agree"] >= 3)].nlargest(top, "score")
    bear = ok[(ok["score"] < 0) & (ok["agree"] >= 3)].nsmallest(top, "score")
    pos = df["pos_today"] + df["pos_5d"]
    listed = set(bull["symbol"]) | set(bear["symbol"])
    div = df[(pos.abs() >= 2) & (df["macro"].abs() >= 1) & ((pos > 0) != (df["macro"] > 0))
             & ~df["symbol"].isin(listed)]
    div = div.reindex((div["pos_today"] + div["pos_5d"]).abs().sort_values(ascending=False).index).head(5)
    return (bull.assign(list="BULLISH"), bear.assign(list="BEARISH"), div.assign(list="DIVERGENCE"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=7)
    a = ap.parse_args()

    fno, prices, snap, poi = load()
    sectors, stock_sector = load_map()
    z = driver_z(prices) if not prices.empty else {}
    sec_sc = sector_scores(sectors, z, snap)
    banned = fetch_ban_list()
    df, unmapped, n_days = stock_scores(fno, sec_sc, stock_sector, banned)
    bull, bear, div = build_shortlist(df, a.top)
    regime = market_regime(snap, poi)
    run_date = df["date"].iloc[0]

    # save
    short = pd.concat([bull, bear, div])
    with sqlite3.connect(DB_PATH) as con:
        con.execute("CREATE TABLE IF NOT EXISTS shortlist (date TEXT, list TEXT, symbol TEXT, "
                    "sector TEXT, score REAL, agree INTEGER, reasons TEXT)")
        con.execute("DELETE FROM shortlist WHERE date = ?", (run_date,))
        short[["date", "list", "symbol", "sector", "score", "agree", "reasons"]].to_sql(
            "shortlist", con, if_exists="append", index=False)
    DATA_DIR.mkdir(exist_ok=True)
    df.sort_values("score", ascending=False).to_csv(DATA_DIR / f"scores_{run_date}.csv", index=False)
    short.to_csv(DATA_DIR / f"shortlist_{run_date}.csv", index=False)
    packet = {
        "date": run_date, "history_days": n_days, "market_regime": regime,
        "macro_drivers_5d": z,
        "sectors": dict(sorted(sec_sc.items(), key=lambda kv: -abs(kv[1]["macro"]))),
        "shortlist": json.loads(short.drop(columns=["date"]).to_json(orient="records")),
        "ban_list": sorted(banned),
    }
    (DATA_DIR / f"packet_{run_date}.json").write_text(json.dumps(packet, indent=2, default=str))

    # print
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 120)
    print(f"\n===== SHORTLIST - {run_date}  (history: {n_days} day(s)) =====")
    if n_days < 6:
        print("  Note: less than 6 days of history, so 5-day signals are off. "
              "Run fno_screener.py --date for past days, or wait a week.")
    if "FII_index_futures" in regime:
        f = regime["FII_index_futures"]
        print(f"  FII index futures: net {f['net']:+,} contracts, {f['long_pct']}% long"
              + (f", 1d change {f['net_chg_1d']:+,}" if f["net_chg_1d"] is not None else ""))
    top_secs = sorted(sec_sc.items(), key=lambda kv: -abs(kv[1]["macro"]))[:5]
    print("  Strongest sector macro signals: " +
          ", ".join(f"{k} {v['macro']:+.1f}" for k, v in top_secs if v["macro"]))
    cols = ["symbol", "sector", "score", "agree", "pos_today", "pos_5d", "macro",
            "momentum", "rel_str", "reasons"]
    for name, part in [("BULLISH setups", bull), ("BEARISH setups", bear),
                       ("DIVERGENCES (positioning vs macro disagree)", div)]:
        print(f"\n--- {name} ---")
        print(part[cols].to_string(index=False) if not part.empty else "  none today")
    if banned:
        print(f"\nIn F&O ban (excluded): {', '.join(sorted(banned))}")
    if unmapped:
        print(f"\nNot in sector_map.yaml (add them): {', '.join(sorted(unmapped))}")
    print(f"\nSaved data/shortlist_{run_date}.csv and data/packet_{run_date}.json")


if __name__ == "__main__":
    main()
