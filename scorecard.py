"""
STEP 7 - Scorecard: does the system actually work?
--------------------------------------------------
For every past shortlist pick (and every Claude thesis, if you use them) it checks
what the stock did over the next 5 and 10 trading sessions, using the SPOT price
(so futures expiry rollovers don't distort results).

  signed return = move in the direction of the call (bullish: up is good, bearish: down is good)
  alpha         = signed return minus Nifty's move over the same period
  hit           = signed return > 0

It compares the shortlist against a deliberately dumb BASELINE: each day, the
7 strongest Long Buildups (called bullish) and 7 strongest Short Buildups (bearish)
straight from the screener. If the shortlist can't beat that, the extra layers
(macro, sector, scoring) are not adding value yet.

Outputs: data/scorecard.md (full report), data/scorecard_summary.txt (for Telegram),
table `signal_outcomes` in fno.db.

Usage:  python scorecard.py
"""

import json
import math
import sqlite3
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "fno.db"
HORIZONS = [5, 10]
MIN_RELIABLE = 50  # below this many signals, results are mostly noise


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join("" if v is None or (isinstance(v, float) and math.isnan(v))
                                     else str(v) for v in row) + " |")
    return "\n".join(out)


def load():
    with sqlite3.connect(DB_PATH) as con:
        fno = pd.read_sql("SELECT date, symbol, type, spot, fut_close, buildup, strength FROM fno_daily", con)
        try:
            sl = pd.read_sql("SELECT date, list, symbol, sector, score, agree FROM shortlist", con)
        except Exception:
            sl = pd.DataFrame()
        try:
            th = pd.read_sql("SELECT date, symbol, view, confidence, horizon_sessions, "
                             "reference_price, invalidation_level FROM theses", con)
        except Exception:
            th = pd.DataFrame()
    return fno, sl, th


# ---------------------------------------------------------------- outcome engine
class Prices:
    def __init__(self, fno):
        px = fno.copy()
        px["px"] = px["spot"].where(px["spot"] > 0, px["fut_close"])
        self.spot = px.pivot_table(index="date", columns="symbol", values="px", aggfunc="last").sort_index()
        self.fut = px.pivot_table(index="date", columns="symbol", values="fut_close", aggfunc="last").sort_index()
        self.dates = list(self.spot.index)

    def fwd(self, date, symbol, n):
        """Return (% move over n sessions, list of closes along the way) or (None, None)."""
        if date not in self.dates or symbol not in self.spot.columns:
            return None, None
        i = self.dates.index(date)
        if i + n >= len(self.dates):
            return None, None  # not enough future data yet
        path = self.spot[symbol].iloc[i:i + n + 1]
        if path.isna().iloc[0] or path.isna().iloc[-1]:
            return None, None
        return (path.iloc[-1] / path.iloc[0] - 1) * 100, path


def evaluate(rows, prices, direction_of):
    out = []
    for r in rows.itertuples(index=False):
        d = direction_of(r)
        if d == 0:
            continue
        rec = {"date": r.date, "symbol": r.symbol, "direction": d}
        for n in HORIZONS:
            ret, _ = prices.fwd(r.date, r.symbol, n)
            nret, _ = prices.fwd(r.date, "NIFTY", n)
            if ret is None:
                rec[f"ret_{n}"] = rec[f"alpha_{n}"] = rec[f"hit_{n}"] = None
                continue
            signed = d * ret
            rec[f"ret_{n}"] = round(signed, 2)
            rec[f"alpha_{n}"] = round(signed - d * nret, 2) if nret is not None else None
            rec[f"hit_{n}"] = int(signed > 0)
        out.append(rec)
    return pd.DataFrame(out)


def summarize(df, n, label):
    col = f"ret_{n}"
    if df.empty or col not in df or df[col].notna().sum() == 0:
        return {"group": label, "n": 0}
    d = df[df[col].notna()]
    ret = d[col]
    se = ret.std(ddof=1) / math.sqrt(len(ret)) if len(ret) > 1 else float("nan")
    return {"group": label, "n": len(d),
            "hit_rate_%": round(d[f"hit_{n}"].mean() * 100, 1),
            "avg_ret_%": round(ret.mean(), 2),
            "±_stderr": round(se, 2) if not math.isnan(se) else None,
            "avg_alpha_%": round(d[f"alpha_{n}"].mean(), 2) if d[f"alpha_{n}"].notna().any() else None}


# ---------------------------------------------------------------- main
def main():
    fno, sl, th = load()
    prices = Prices(fno)
    sections, summary_lines = [], []

    # --- shortlist
    if not sl.empty:
        so = evaluate(sl, prices, lambda r: 1 if r.score > 0 else -1)
        so = so.merge(sl[["date", "symbol", "list", "sector", "score", "agree"]], on=["date", "symbol"])
        so["abs_score"] = so["score"].abs()
        try:
            so["score_bucket"] = pd.qcut(so["abs_score"], 3, labels=["low score", "mid score", "high score"])
        except ValueError:
            so["score_bucket"] = "all"
    else:
        so = pd.DataFrame()

    # --- baseline: strongest raw buildups each day
    stocks = fno[fno["type"] == "STOCK"]
    base_rows = pd.concat([
        stocks[stocks["buildup"] == b].sort_values("strength", ascending=False).groupby("date").head(7)
        for b in ["Long Buildup", "Short Buildup"]])
    base = evaluate(base_rows, prices, lambda r: 1 if r.buildup == "Long Buildup" else -1)

    for n in HORIZONS:
        rows = [summarize(so, n, "SHORTLIST (all)"), summarize(base, n, "BASELINE (raw buildups)")]
        if not so.empty:
            for lst in ["BULLISH", "BEARISH", "DIVERGENCE"]:
                rows.append(summarize(so[so["list"] == lst], n, f"  {lst}"))
            for b in ["high score", "mid score", "low score"]:
                if "score_bucket" in so and (so["score_bucket"] == b).any():
                    rows.append(summarize(so[so["score_bucket"] == b], n, f"  {b}"))
        sections.append((f"{n}-session outcomes", pd.DataFrame(rows)))

    # by sector (10 sessions, shortlist)
    if not so.empty and so["ret_10"].notna().any():
        sec = pd.DataFrame([summarize(g, 10, s) for s, g in so.groupby("sector")])
        sec = sec[sec["n"] > 0].sort_values("n", ascending=False)
        sections.append(("Shortlist by sector (10 sessions)", sec))

    # --- theses
    if not th.empty:
        tv = th[th["view"].isin(["Bullish", "Bearish"])]
        to = evaluate(tv, prices, lambda r: 1 if r.view == "Bullish" else -1)
        if not to.empty:
            to = to.merge(tv, on=["date", "symbol"])
            # did price hit the invalidation level within the thesis horizon?
            hits = []
            for r in to.itertuples(index=False):
                hz = int(r.horizon_sessions or 10)
                _, path = prices.fwd(r.date, r.symbol, hz)
                if path is None:
                    hits.append(None)
                    continue
                fut0 = prices.fut.at[r.date, r.symbol] if r.symbol in prices.fut.columns else None
                inv = r.invalidation_level * (path.iloc[0] / fut0) if fut0 else r.invalidation_level
                hit = (path.min() <= inv) if r.direction > 0 else (path.max() >= inv)
                hits.append(int(hit))
            to["invalidated"] = hits
            rows = [summarize(to, 10, "THESES (all)")]
            for c in ["High", "Medium", "Low"]:
                rows.append(summarize(to[to["confidence"] == c], 10, f"  {c} confidence"))
            t_df = pd.DataFrame(rows)
            inv_rate = to["invalidated"].dropna()
            sections.append(("Claude theses (10 sessions)", t_df))
            if len(inv_rate):
                sections.append(("Theses stopped out (hit invalidation)",
                                 pd.DataFrame([{"n": len(inv_rate),
                                                "invalidated_%": round(inv_rate.mean() * 100, 1)}])))
        no_trade = (th["view"] == "No trade").sum()
        if no_trade:
            sections.append(("Theses marked 'No trade'", pd.DataFrame([{"count": int(no_trade)}])))

    # --- save outcomes
    if not so.empty:
        with sqlite3.connect(DB_PATH) as con:
            so.drop(columns=["score_bucket"], errors="ignore").to_sql(
                "signal_outcomes", con, if_exists="replace", index=False)

    # --- report
    n_eval = int(so["ret_5"].notna().sum()) if not so.empty else 0
    last = max(prices.dates) if prices.dates else "n/a"
    md = [f"# Scorecard — data up to {last}", ""]
    if n_eval < MIN_RELIABLE:
        md += [f"> ⚠️ Only {n_eval} shortlist signals have 5 sessions of results so far. "
               f"Below ~{MIN_RELIABLE}, these numbers are mostly noise — keep collecting.", ""]
    md += ["How to read: **hit rate** = % of calls that moved the right way. **avg_ret** = average move "
           "in the call's direction. **alpha** = that move minus Nifty's. A real edge shows up as the "
           "SHORTLIST beating the BASELINE, and high-score calls beating low-score ones, "
           "consistently over months.", "",
           "Caution: the same stock often appears on several days in a row, so its outcomes overlap. "
           "That makes the ± stderr look smaller than the real uncertainty.", ""]
    for title, df in sections:
        md += [f"## {title}", "", md_table(df) if not df.empty else "_no data yet_", ""]
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / "scorecard.md").write_text("\n".join(md))

    # short summary for Telegram
    s10 = summarize(so, 10, "") if not so.empty else {"n": 0}
    b10 = summarize(base, 10, "")
    if s10["n"]:
        summary_lines.append(f"Shortlist (10 sessions): {s10['n']} calls, hit {s10['hit_rate_%']}%, "
                             f"avg {s10['avg_ret_%']:+.2f}%, alpha {s10['avg_alpha_%']}")
    if b10["n"]:
        summary_lines.append(f"Baseline (10 sessions): {b10['n']} calls, hit {b10['hit_rate_%']}%, "
                             f"avg {b10['avg_ret_%']:+.2f}%")
    if not summary_lines:
        summary_lines.append("Not enough history yet — first results appear ~10 trading days after "
                             "the first shortlist.")
    elif s10["n"] < MIN_RELIABLE:
        summary_lines.append(f"(only {s10['n']} calls so far — too few to trust)")
    (DATA_DIR / "scorecard_summary.txt").write_text("\n".join(summary_lines))

    print("\n".join(md))


if __name__ == "__main__":
    main()
