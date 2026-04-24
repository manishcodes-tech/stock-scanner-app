# Workspace

## Overview

A simple Flask stock scanner web app. Search any ticker (e.g. `RELIANCE.NS`, `AAPL`) and see the latest price, RSI(14), EMA100, a BUY/SELL/HOLD signal, and a 30-day price chart.

## Stack

- **Language**: Python 3.11
- **Framework**: Flask
- **Data**: yfinance (Yahoo Finance), pandas, numpy
- **Charting**: Chart.js (CDN)

## Structure

```
flask_app/
├── app.py                # Flask app + indicator math + API
└── templates/
    └── index.html        # Dark, centered UI with search, table, and chart
```

## Run

The "Start application" workflow runs `cd flask_app && python app.py` and serves on `0.0.0.0:$PORT` (defaults to 5000).

## Endpoints

- `GET /` — UI
- `GET /api/stock?symbol=<TICKER>` — JSON: `{ symbol, price, rsi, ema100, signal, chart: { labels, prices } }`
