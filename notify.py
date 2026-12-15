"""
STEP 6 - Telegram digest
------------------------
Sends tonight's summary to your Telegram: market regime, biggest macro moves,
the shortlist (bullish / bearish / divergences), any theses, and warnings if a
pipeline step failed. Attaches the full theses report when there is one.

Needs two environment variables (GitHub secrets):
  TELEGRAM_BOT_TOKEN   from @BotFather
  TELEGRAM_CHAT_ID     your chat id (find it with --get-chat-id)

Usage:
  python notify.py                 # send tonight's digest
  python notify.py --get-chat-id   # after messaging your bot once, prints your chat id
  python notify.py --test          # sends a test message
  python notify.py --force         # send even if this date was already sent
"""

import argparse
import glob
import json
import os
import sqlite3
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "fno.db"
SENT_FILE = DATA_DIR / "last_notified.txt"
API = "https://api.telegram.org/bot{token}/{method}"
LIMIT = 3900  # Telegram max is 4096 characters per message


def tg(method, token, **kw):
    r = requests.post(API.format(token=token, method=method), timeout=30, **kw)
    if not r.ok:
        print(f"Telegram {method} failed: {r.status_code} {r.text[:200]}")
    return r


def send_text(token, chat_id, text):
    chunks, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > LIMIT:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    chunks.append(cur)
    for c in chunks:
        tg("sendMessage", token, data={"chat_id": chat_id, "text": c,
                                       "disable_web_page_preview": "true"})


def send_file(token, chat_id, path, caption=""):
    with open(path, "rb") as f:
        tg("sendDocument", token, data={"chat_id": chat_id, "caption": caption},
           files={"document": (path.name, f)})


# ---------------------------------------------------------------- building the digest
def fmt_num(v, pct=False):
    if v is None:
        return "n/a"
    return f"{v:+.1f}%" if pct else f"{v:,.2f}"


def short_reasons(text, n=2):
    parts = [p.strip() for p in (text or "").split(";") if p.strip()]
    return "; ".join(parts[:n])


def load_theses(date):
    try:
        with sqlite3.connect(DB_PATH) as con:
            return con.execute("SELECT symbol, view, confidence, headline, invalidation_level "
                               "FROM theses WHERE date = ?", (date,)).fetchall()
    except sqlite3.Error:
        return []


def build_digest(packet, statuses):
    d = packet["date"]
    reg = packet.get("market_regime", {})
    L = [f"📊 F&O Daily — {d}", ""]

    # failures first, so you see them
    failed = [k for k, v in statuses.items() if v == "failure"]
    if failed:
        L += [f"⚠️ Steps that failed tonight: {', '.join(failed)} (check GitHub Actions log)", ""]
    if packet.get("history_days", 0) < 6:
        L += [f"ℹ️ Only {packet.get('history_days')} day(s) of history — 5-day signals not active yet.", ""]

    # market regime
    L.append("🌐 Market")
    for k, label in [("NIFTY", "Nifty"), ("BANKNIFTY", "Bank Nifty"), ("INDIA_VIX", "India VIX"),
                     ("USDINR", "USD/INR"), ("BRENT", "Brent")]:
        if k in reg:
            r = reg[k]
            L.append(f"• {label}: {fmt_num(r.get('value'))}  1d {fmt_num(r.get('chg_1d'), True)}, "
                     f"5d {fmt_num(r.get('chg_5d'), True)}")
    f = reg.get("FII_index_futures")
    if f:
        chg = f" (1d {f['net_chg_1d']:+,})" if f.get("net_chg_1d") is not None else ""
        L.append(f"• FII index futures: {f['long_pct']}% long, net {f['net']:+,}{chg}")
    L.append("")

    # biggest macro moves vs their normal size
    z = packet.get("macro_drivers_5d", {})
    movers = sorted(z.items(), key=lambda kv: -abs(kv[1]["z"]))[:4]
    if movers:
        L.append("📈 Biggest macro moves (5d, vs normal)")
        for name, v in movers:
            L.append(f"• {name}: {v['chg_5d']:+.1f}{v['unit']} (z {v['z']:+.1f})")
        L.append("")

    # sectors
    secs = [(k, v["macro"]) for k, v in packet.get("sectors", {}).items() if abs(v["macro"]) >= 1][:5]
    if secs:
        L.append("🏭 Sector macro signal: " + ", ".join(f"{k} {m:+.1f}" for k, m in secs))
        L.append("")

    # shortlist
    sl = packet.get("shortlist", [])
    for key, icon, title in [("BULLISH", "🟢", "Bullish setups"), ("BEARISH", "🔴", "Bearish setups"),
                             ("DIVERGENCE", "🟡", "Divergences")]:
        items = [s for s in sl if s["list"] == key]
        if items:
            L.append(f"{icon} {title}")
            for s in items:
                L.append(f"• {s['symbol']} ({s['sector']}) {s['score']:+.1f} — {short_reasons(s['reasons'])}")
            L.append("")
    if not sl:
        L += ["No setups passed the filters today.", ""]

    # theses
    th = load_theses(d)
    if th:
        L.append("🧠 Claude's theses")
        for sym, view, conf, head, inv in th:
            L.append(f"• {sym}: {view} ({conf}) — {head} [invalid: {inv}]")
        L.append("")

    # weekly scorecard every Friday
    import datetime as _dt
    sc = DATA_DIR / "scorecard_summary.txt"
    if sc.exists() and _dt.date.fromisoformat(d).weekday() == 4:
        L += ["📋 Weekly scorecard"] + [f"• {x}" for x in sc.read_text().splitlines()] + [""]

    if packet.get("ban_list"):
        L += [f"🚫 F&O ban: {', '.join(packet['ban_list'])}", ""]
    L.append("Research notes from your own system — not investment advice.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--get-chat-id", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token:
        print("TELEGRAM_BOT_TOKEN not set - skipping Telegram.")
        return

    if a.get_chat_id:
        r = tg("getUpdates", token).json()
        chats = {(u.get("message") or {}).get("chat", {}).get("id"):
                 (u.get("message") or {}).get("chat", {}).get("first_name")
                 for u in r.get("result", [])}
        chats.pop(None, None)
        if not chats:
            print("No messages found. Open your bot in Telegram, press Start / send 'hi', then rerun.")
        for cid, name in chats.items():
            print(f"Chat id: {cid}   ({name})")
        return
    if not chat:
        print("TELEGRAM_CHAT_ID not set - skipping Telegram.")
        return
    if a.test:
        send_text(token, chat, "✅ Test message from your F&O tracker. Telegram is working!")
        print("Test message sent.")
        return

    statuses = dict(p.split("=", 1) for p in os.environ.get("STEP_STATUS", "").split(",") if "=" in p)
    files = sorted(glob.glob(str(DATA_DIR / "packet_*.json")))
    if not files:
        send_text(token, chat, "⚠️ F&O tracker: no data packet was produced tonight. "
                               "Check the GitHub Actions log.")
        return
    packet = json.loads(Path(files[-1]).read_text())

    already = SENT_FILE.exists() and SENT_FILE.read_text().strip() == packet["date"]
    if already and not a.force and "failure" not in statuses.values():
        print(f"Digest for {packet['date']} already sent - skipping (holiday or backup run).")
        return

    send_text(token, chat, build_digest(packet, statuses))
    report = DATA_DIR / f"theses_{packet['date']}.md"
    if report.exists():
        send_file(token, chat, report, caption="Full theses report")
    import datetime as _dt
    sc_full = DATA_DIR / "scorecard.md"
    if sc_full.exists() and _dt.date.fromisoformat(packet["date"]).weekday() == 4:
        send_file(token, chat, sc_full, caption="Weekly scorecard")
    SENT_FILE.write_text(packet["date"])
    print(f"Digest for {packet['date']} sent.")


if __name__ == "__main__":
    main()
