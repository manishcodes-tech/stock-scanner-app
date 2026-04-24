import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)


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


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stock")
def get_stock():
    symbol = request.args.get("symbol", "").strip().upper()
    if not symbol:
        return jsonify({"error": "Please provide a stock symbol."}), 400

    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y", interval="1d")

        if hist is None or hist.empty or "Close" not in hist:
            return jsonify({"error": f"No data found for '{symbol}'."}), 404

        close = hist["Close"].dropna()
        if len(close) < 20:
            return jsonify({"error": f"Not enough data for '{symbol}'."}), 404

        price = float(close.iloc[-1])
        rsi = compute_rsi(close, 14)
        ema100 = compute_ema(close, 100)
        signal = make_signal(price, rsi, ema100)

        last_30 = close.tail(30)
        labels = [d.strftime("%Y-%m-%d") for d in last_30.index]
        prices = [round(float(p), 2) for p in last_30.values]

        return jsonify({
            "symbol": symbol,
            "price": round(price, 2),
            "rsi": round(rsi, 2),
            "ema100": round(ema100, 2),
            "signal": signal,
            "chart": {
                "labels": labels,
                "prices": prices,
            },
        })
    except Exception as e:
        return jsonify({"error": f"Failed to fetch data: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
