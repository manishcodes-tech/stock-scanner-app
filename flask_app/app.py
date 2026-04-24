import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)


COMMON_INDIAN_STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "TATASTEEL": "TATASTEEL.NS",
    "TATAMOTORS": "TATAMOTORS.NS",
    "TATAPOWER": "TATAPOWER.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "INFOSYS": "INFY.NS",
    "WIPRO": "WIPRO.NS",
    "HDFC": "HDFCBANK.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICI": "ICICIBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBI": "SBIN.NS",
    "SBIN": "SBIN.NS",
    "AXIS": "AXISBANK.NS",
    "AXISBANK": "AXISBANK.NS",
    "KOTAK": "KOTAKBANK.NS",
    "KOTAKBANK": "KOTAKBANK.NS",
    "ITC": "ITC.NS",
    "LT": "LT.NS",
    "LARSEN": "LT.NS",
    "MARUTI": "MARUTI.NS",
    "BAJAJ": "BAJFINANCE.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
    "BAJAJFINANCE": "BAJFINANCE.NS",
    "ADANI": "ADANIENT.NS",
    "ADANIENT": "ADANIENT.NS",
    "ADANIPORTS": "ADANIPORTS.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
    "HUL": "HINDUNILVR.NS",
    "ASIANPAINT": "ASIANPAINT.NS",
    "ASIAN": "ASIANPAINT.NS",
    "BHARTI": "BHARTIARTL.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "AIRTEL": "BHARTIARTL.NS",
    "ONGC": "ONGC.NS",
    "NTPC": "NTPC.NS",
    "POWERGRID": "POWERGRID.NS",
    "COALINDIA": "COALINDIA.NS",
    "JSW": "JSWSTEEL.NS",
    "JSWSTEEL": "JSWSTEEL.NS",
    "HINDALCO": "HINDALCO.NS",
    "VEDANTA": "VEDL.NS",
    "VEDL": "VEDL.NS",
    "ZOMATO": "ZOMATO.NS",
    "PAYTM": "PAYTM.NS",
    "NYKAA": "NYKAA.NS",
    "DMART": "DMART.NS",
    "TITAN": "TITAN.NS",
    "NESTLE": "NESTLEIND.NS",
    "NESTLEIND": "NESTLEIND.NS",
    "BRITANNIA": "BRITANNIA.NS",
    "DRREDDY": "DRREDDY.NS",
    "SUN": "SUNPHARMA.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
    "CIPLA": "CIPLA.NS",
    "DIVIS": "DIVISLAB.NS",
    "DIVISLAB": "DIVISLAB.NS",
    "ULTRACEMCO": "ULTRACEMCO.NS",
    "ULTRATECH": "ULTRACEMCO.NS",
    "GRASIM": "GRASIM.NS",
    "M&M": "M&M.NS",
    "MAHINDRA": "M&M.NS",
    "EICHER": "EICHERMOT.NS",
    "HEROMOTOCO": "HEROMOTOCO.NS",
    "HERO": "HEROMOTOCO.NS",
    "BAJAJAUTO": "BAJAJ-AUTO.NS",
    "INDUSIND": "INDUSINDBK.NS",
    "INDUSINDBK": "INDUSINDBK.NS",
    "TECHM": "TECHM.NS",
    "HCL": "HCLTECH.NS",
    "HCLTECH": "HCLTECH.NS",
    "IRCTC": "IRCTC.NS",
    "IRFC": "IRFC.NS",
    "LIC": "LICI.NS",
    "LICI": "LICI.NS",
}


def normalize_symbol(raw: str) -> str:
    """Convert user input to a Yahoo Finance ticker.

    - Strip spaces, uppercase
    - If already contains a dot suffix (e.g. .NS, .BO, .L), keep as-is
    - Look up known Indian stock aliases
    - Otherwise return the cleaned input as-is
    """
    if not raw:
        return ""
    cleaned = re.sub(r"\s+", "", raw).upper()
    if "." in cleaned:
        return cleaned
    if cleaned in COMMON_INDIAN_STOCKS:
        return COMMON_INDIAN_STOCKS[cleaned]
    return cleaned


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
    ema = close.ewm(span=period, adjust=False).mean()
    return float(ema.iloc[-1])


def make_signal(price: float, rsi: float, ema100: float) -> str:
    if np.isnan(rsi) or np.isnan(ema100):
        return "HOLD"
    if rsi < 30 and price > ema100:
        return "BUY"
    if rsi > 70 and price < ema100:
        return "SELL"
    if price > ema100 and rsi < 60:
        return "BUY"
    if price < ema100 and rsi > 40:
        return "SELL"
    return "HOLD"


INVALID_MSG = "Invalid stock symbol. Try RELIANCE.NS or TCS.NS"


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

        close = hist["Close"].dropna()
        if len(close) < 20:
            return jsonify({"error": INVALID_MSG, "symbol": symbol}), 404

        price = float(close.iloc[-1])
        rsi = compute_rsi(close, 14)
        ema100 = compute_ema(close, 100)
        signal = make_signal(price, rsi, ema100)

        last_30 = close.tail(30)
        labels = [d.strftime("%Y-%m-%d") for d in last_30.index]
        prices = [round(float(p), 2) for p in last_30.values]

        return jsonify({
            "symbol": symbol,
            "input": raw,
            "price": round(price, 2),
            "rsi": round(rsi, 2),
            "ema100": round(ema100, 2),
            "signal": signal,
            "updated_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
            "chart": {
                "labels": labels,
                "prices": prices,
            },
        })
    except Exception:
        return jsonify({"error": INVALID_MSG, "symbol": symbol}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
