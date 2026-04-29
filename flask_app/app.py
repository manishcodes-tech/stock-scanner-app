import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
WATCHLIST_FILE = DATA_DIR / "watchlist.json"
_lock = threading.Lock()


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
    "HINDUNILVR": "HINDUNILVR.NS", "HUL": "HINDUNILVR.NS", "ASIANPAINT": "ASIANPAINT.NS",
    "BHARTI": "BHARTIARTL.NS", "BHARTIARTL": "BHARTIARTL.NS", "AIRTEL": "BHARTIARTL.NS",
    "ONGC": "ONGC.NS", "NTPC": "NTPC.NS", "POWERGRID": "POWERGRID.NS",
    "ZOMATO": "ZOMATO.NS", "TITAN": "TITAN.NS", "NESTLE": "NESTLEIND.NS",
    "SUN": "SUNPHARMA.NS", "SUNPHARMA": "SUNPHARMA.NS", "CIPLA": "CIPLA.NS",
    "M&M": "M&M.NS", "MAHINDRA": "M&M.NS", "HCL": "HCLTECH.NS", "HCLTECH": "HCLTECH.NS",
    "TECHM": "TECHM.NS",
}

NIFTY_SCAN_LIST = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "SBIN.NS", "ITC.NS", "LT.NS", "AXISBANK.NS", "BHARTIARTL.NS",
]

INVALID_MSG = "Invalid stock symbol. Try RELIANCE.NS or TCS.NS"
MAX_SCAN = 10


def normalize_symbol(raw: str) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"\s+", "", raw).upper()
    if "." in cleaned:
        return cleaned
    if cleaned in COMMON_INDIAN_STOCKS:
        return COMMON_INDIAN_STOCKS[cleaned]
    return cleaned + ".NS"


# --- Watchlist storage ------------------------------------------------------

def load_watchlist() -> list:
    with _lock:
        try:
            if WATCHLIST_FILE.exists():
                with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
        except Exception:
            pass
        return []


def save_watchlist(symbols: list) -> None:
    with _lock:
        tmp = WATCHLIST_FILE.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(symbols, f, indent=2)
        tmp.replace(WATCHLIST_FILE)


# --- Indicators -------------------------------------------------------------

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


def scan_symbols(symbols: list) -> list:
    if not symbols:
        return []
    symbols = symbols[:MAX_SCAN]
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
                "empty_reason": "Your watchlist is empty. Add stocks below.",
            })
    else:
        symbols = NIFTY_SCAN_LIST

    results = scan_symbols(symbols)
    alerts = [
        {"symbol": r["symbol"], "type": r["signal"], "price": r["price"]}
        for r in results if r["signal"] in ("BUY", "SELL")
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
    if sym in items:
        return jsonify({"symbols": items, "message": f"{sym} is already in your watchlist."})
    if len(items) >= MAX_SCAN:
        return jsonify({"error": f"Watchlist limit is {MAX_SCAN} stocks."}), 400
    items.append(sym)
    save_watchlist(items)
    return jsonify({"symbols": items})


@app.route("/api/watchlist/<symbol>", methods=["DELETE"])
def remove_watchlist(symbol):
    sym = normalize_symbol(symbol)
    items = [s for s in load_watchlist() if s != sym]
    save_watchlist(items)
    return jsonify({"symbols": items})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
