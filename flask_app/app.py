import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
WATCHLIST_FILE = DATA_DIR / "watchlist.json"
SETTINGS_FILE = DATA_DIR / "settings.json"

_storage_lock = threading.Lock()
# In-memory tracking of last signal per symbol so we only fire alerts on change
LAST_SIGNALS: dict[str, str] = {}


# --- Symbol normalization ---------------------------------------------------

COMMON_INDIAN_STOCKS = {
    "RELIANCE": "RELIANCE.NS", "TATASTEEL": "TATASTEEL.NS", "TATAMOTORS": "TATAMOTORS.NS",
    "TATAPOWER": "TATAPOWER.NS", "TCS": "TCS.NS", "INFY": "INFY.NS", "INFOSYS": "INFY.NS",
    "WIPRO": "WIPRO.NS", "HDFC": "HDFCBANK.NS", "HDFCBANK": "HDFCBANK.NS",
    "ICICI": "ICICIBANK.NS", "ICICIBANK": "ICICIBANK.NS", "SBI": "SBIN.NS", "SBIN": "SBIN.NS",
    "AXIS": "AXISBANK.NS", "AXISBANK": "AXISBANK.NS", "KOTAK": "KOTAKBANK.NS",
    "KOTAKBANK": "KOTAKBANK.NS", "ITC": "ITC.NS", "LT": "LT.NS", "LARSEN": "LT.NS",
    "MARUTI": "MARUTI.NS", "BAJAJ": "BAJFINANCE.NS", "BAJFINANCE": "BAJFINANCE.NS",
    "BAJAJFINANCE": "BAJFINANCE.NS", "ADANI": "ADANIENT.NS", "ADANIENT": "ADANIENT.NS",
    "ADANIPORTS": "ADANIPORTS.NS", "HINDUNILVR": "HINDUNILVR.NS", "HUL": "HINDUNILVR.NS",
    "ASIANPAINT": "ASIANPAINT.NS", "ASIAN": "ASIANPAINT.NS", "BHARTI": "BHARTIARTL.NS",
    "BHARTIARTL": "BHARTIARTL.NS", "AIRTEL": "BHARTIARTL.NS", "ONGC": "ONGC.NS",
    "NTPC": "NTPC.NS", "POWERGRID": "POWERGRID.NS", "COALINDIA": "COALINDIA.NS",
    "JSW": "JSWSTEEL.NS", "JSWSTEEL": "JSWSTEEL.NS", "HINDALCO": "HINDALCO.NS",
    "VEDANTA": "VEDL.NS", "VEDL": "VEDL.NS", "ZOMATO": "ZOMATO.NS", "PAYTM": "PAYTM.NS",
    "TITAN": "TITAN.NS", "NESTLE": "NESTLEIND.NS", "NESTLEIND": "NESTLEIND.NS",
    "SUN": "SUNPHARMA.NS", "SUNPHARMA": "SUNPHARMA.NS", "CIPLA": "CIPLA.NS",
    "ULTRACEMCO": "ULTRACEMCO.NS", "ULTRATECH": "ULTRACEMCO.NS", "M&M": "M&M.NS",
    "MAHINDRA": "M&M.NS", "EICHER": "EICHERMOT.NS", "HCL": "HCLTECH.NS",
    "HCLTECH": "HCLTECH.NS", "TECHM": "TECHM.NS", "INDUSIND": "INDUSINDBK.NS",
    "INDUSINDBK": "INDUSINDBK.NS",
}

NIFTY_SCAN_LIST = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "SBIN.NS", "ITC.NS", "LT.NS", "AXISBANK.NS", "KOTAKBANK.NS",
    "BHARTIARTL.NS", "HINDUNILVR.NS", "MARUTI.NS", "ASIANPAINT.NS", "BAJFINANCE.NS",
]

INVALID_MSG = "Invalid stock symbol. Try RELIANCE.NS or TCS.NS"


def normalize_symbol(raw: str) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"\s+", "", raw).upper()
    if "." in cleaned:
        return cleaned
    if cleaned in COMMON_INDIAN_STOCKS:
        return COMMON_INDIAN_STOCKS[cleaned]
    return cleaned


# --- Storage helpers --------------------------------------------------------

def _read_json(path: Path, default):
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return default


def _write_json(path: Path, value):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
    tmp.replace(path)


def load_watchlist() -> list[str]:
    with _storage_lock:
        return _read_json(WATCHLIST_FILE, [])


def save_watchlist(symbols: list[str]) -> None:
    with _storage_lock:
        _write_json(WATCHLIST_FILE, symbols)


def load_settings() -> dict:
    with _storage_lock:
        return _read_json(SETTINGS_FILE, {
            "telegram_bot_token": "",
            "telegram_chat_id": "",
            "alerts_enabled": False,
        })


def save_settings(settings: dict) -> None:
    with _storage_lock:
        _write_json(SETTINGS_FILE, settings)


def public_settings() -> dict:
    """Settings shape returned to the client (token kept secret)."""
    s = load_settings()
    return {
        "has_token": bool(s.get("telegram_bot_token")),
        "telegram_chat_id": s.get("telegram_chat_id", ""),
        "alerts_enabled": bool(s.get("alerts_enabled", False)),
    }


# --- Indicator math ---------------------------------------------------------

def compute_rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1])


def compute_ema(close: pd.Series, period: int = 100) -> float:
    return float(close.ewm(span=period, adjust=False).mean().iloc[-1])


def make_signal(price: float, rsi: float, ema100: float) -> str:
    if np.isnan(rsi) or np.isnan(ema100):
        return "HOLD"
    if rsi < 30 and price > ema100: return "BUY"
    if rsi > 70 and price < ema100: return "SELL"
    if price > ema100 and rsi < 60: return "BUY"
    if price < ema100 and rsi > 40: return "SELL"
    return "HOLD"


def analyze_close(close: pd.Series):
    close = close.dropna()
    if len(close) < 20:
        return None
    price = float(close.iloc[-1])
    rsi = compute_rsi(close, 14)
    ema100 = compute_ema(close, 100)
    signal = make_signal(price, rsi, ema100)
    return {
        "price": round(price, 2),
        "rsi": round(rsi, 2) if not np.isnan(rsi) else None,
        "ema100": round(ema100, 2) if not np.isnan(ema100) else None,
        "signal": signal,
    }


# --- Telegram ---------------------------------------------------------------

def send_telegram(message: str) -> tuple[bool, str]:
    s = load_settings()
    token = s.get("telegram_bot_token")
    chat_id = s.get("telegram_chat_id")
    if not token or not chat_id:
        return False, "Telegram not configured."
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        r = requests.post(url, json={"chat_id": chat_id, "text": message}, timeout=8)
        if r.status_code == 200 and r.json().get("ok"):
            return True, "ok"
        return False, f"Telegram error: {r.text[:200]}"
    except Exception as e:
        return False, f"Telegram exception: {str(e)}"


def maybe_alert_for_results(results: list[dict]) -> list[dict]:
    """For each BUY/SELL result that's a NEW signal, send Telegram message.
    Returns list of {symbol, type, price, sent, error?} dicts for alerts emitted."""
    s = load_settings()
    alerts_enabled = bool(s.get("alerts_enabled"))
    has_telegram = bool(s.get("telegram_bot_token")) and bool(s.get("telegram_chat_id"))

    emitted = []
    for r in results:
        sig = r["signal"]
        sym = r["symbol"]
        prev = LAST_SIGNALS.get(sym)
        is_new = prev != sig
        LAST_SIGNALS[sym] = sig

        if sig in ("BUY", "SELL"):
            entry = {"symbol": sym, "type": sig, "price": r["price"], "is_new": is_new}
            if is_new and alerts_enabled and has_telegram:
                msg = f"{sig} signal: {sym} at price {r['price']}"
                ok, err = send_telegram(msg)
                entry["sent"] = ok
                if not ok:
                    entry["error"] = err
            emitted.append(entry)
    return emitted


# --- Scanning core ----------------------------------------------------------

def scan_symbols(symbols: list[str]) -> list[dict]:
    if not symbols:
        return []
    symbols = symbols[:15]
    try:
        if len(symbols) == 1:
            data = yf.download(
                tickers=symbols[0], period="1y", interval="1d",
                auto_adjust=True, progress=False, threads=False,
            )
        else:
            data = yf.download(
                tickers=" ".join(symbols), period="1y", interval="1d",
                group_by="ticker", auto_adjust=True, progress=False, threads=True,
            )
    except Exception:
        return []

    results = []
    for sym in symbols:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                if sym not in data.columns.get_level_values(0):
                    continue
                close = data[sym]["Close"]
            else:
                close = data["Close"]
            analysis = analyze_close(close)
            if analysis is None:
                continue
            results.append({"symbol": sym, **analysis})
        except Exception:
            continue
    return results


# --- Routes -----------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stock")
def get_stock():
    raw = request.args.get("symbol", "")
    symbol = normalize_symbol(raw)
    if not symbol:
        return jsonify({"error": INVALID_MSG}), 400
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y", interval="1d")
        if hist is None or hist.empty or "Close" not in hist:
            return jsonify({"error": INVALID_MSG, "symbol": symbol}), 404
        analysis = analyze_close(hist["Close"])
        if analysis is None:
            return jsonify({"error": INVALID_MSG, "symbol": symbol}), 404
        last_30 = hist["Close"].dropna().tail(30)
        return jsonify({
            "symbol": symbol, "input": raw, **analysis,
            "updated_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
            "chart": {
                "labels": [d.strftime("%Y-%m-%d") for d in last_30.index],
                "prices": [round(float(p), 2) for p in last_30.values],
            },
        })
    except Exception:
        return jsonify({"error": INVALID_MSG, "symbol": symbol}), 500


@app.route("/api/scan")
def scan_stocks():
    source = request.args.get("source", "nifty").lower()
    if source == "watchlist":
        symbols = load_watchlist()
        if not symbols:
            return jsonify({
                "results": [], "alerts": [], "count": 0, "source": "watchlist",
                "scanned_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
                "empty_reason": "Your watchlist is empty. Add stocks from the sidebar.",
            })
    else:
        symbols = NIFTY_SCAN_LIST

    results = scan_symbols(symbols)
    emitted = maybe_alert_for_results(results)

    alerts = [
        {"symbol": e["symbol"], "type": e["type"], "price": e["price"],
         "sent": e.get("sent", False), "is_new": e["is_new"]}
        for e in emitted
    ]
    return jsonify({
        "results": results, "alerts": alerts, "count": len(results),
        "source": source,
        "scanned_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
    })


# --- Watchlist API ----------------------------------------------------------

@app.route("/api/watchlist", methods=["GET"])
def get_watchlist():
    return jsonify({"symbols": load_watchlist()})


@app.route("/api/watchlist", methods=["POST"])
def add_watchlist():
    body = request.get_json(silent=True) or {}
    raw = (body.get("symbol") or "").strip()
    sym = normalize_symbol(raw)
    if not sym:
        return jsonify({"error": INVALID_MSG}), 400
    items = load_watchlist()
    if sym not in items:
        if len(items) >= 15:
            return jsonify({"error": "Watchlist limit is 15 stocks."}), 400
        items.append(sym)
        save_watchlist(items)
    return jsonify({"symbols": items})


@app.route("/api/watchlist/<symbol>", methods=["DELETE"])
def remove_watchlist(symbol):
    sym = normalize_symbol(symbol)
    items = [s for s in load_watchlist() if s != sym]
    save_watchlist(items)
    return jsonify({"symbols": items})


# --- Settings + Telegram API ------------------------------------------------

@app.route("/api/settings", methods=["GET"])
def get_settings():
    return jsonify(public_settings())


@app.route("/api/settings", methods=["POST"])
def update_settings():
    body = request.get_json(silent=True) or {}
    s = load_settings()

    if "telegram_bot_token" in body:
        token = (body.get("telegram_bot_token") or "").strip()
        # Empty string with explicit "clear" flag clears it; otherwise ignore empties
        if token:
            s["telegram_bot_token"] = token
        elif body.get("clear_token"):
            s["telegram_bot_token"] = ""

    if "telegram_chat_id" in body:
        s["telegram_chat_id"] = (body.get("telegram_chat_id") or "").strip()

    if "alerts_enabled" in body:
        s["alerts_enabled"] = bool(body.get("alerts_enabled"))

    save_settings(s)
    return jsonify(public_settings())


@app.route("/api/telegram/test", methods=["POST"])
def test_telegram():
    ok, err = send_telegram("✅ AI Trading Scanner — test alert. Your Telegram is connected.")
    if ok:
        return jsonify({"ok": True, "message": "Test message sent."})
    return jsonify({"ok": False, "error": err}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
