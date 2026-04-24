# AI Trading Scanner

## Overview

A Flask-based trading dashboard that scans up to 10 stocks at a time, computes RSI(14) and EMA100, and shows BUY/SELL/HOLD signals with a 30-day price chart and a personal watchlist.

## Stack

- **Language**: Python 3.11
- **Framework**: Flask
- **Data**: yfinance (Yahoo Finance), pandas, numpy
- **Charting**: Chart.js (CDN)
- **Storage**: JSON file in `flask_app/data/watchlist.json`

## Structure

```
flask_app/
├── app.py                      # Flask app, indicators, scanner, watchlist API
├── requirements.txt
├── templates/
│   └── index.html              # Dashboard UI
├── static/
│   └── style.css               # Dark theme
└── data/
    └── watchlist.json          # Auto-created
```

## Run

The "Start application" workflow runs `cd flask_app && python app.py` and serves on `0.0.0.0:$PORT` (defaults to 5000).

Install deps locally: `pip install -r flask_app/requirements.txt`

## Sections

1. **Search Stock** — symbol input with smart normalization (e.g. "tata steel" → TATASTEEL.NS)
2. **Stock Details + Chart** — table of price/RSI/EMA/signal alongside a 30-day chart
3. **Market Scanner** — tabs for NIFTY 10 or Watchlist; max 10 stocks per scan
4. **Alerts Panel** — shows BUY/SELL signals from the most recent scan
5. **Watchlist** — add/remove your own stocks (max 10), persists to disk

## Endpoints

- `GET  /` — Dashboard
- `GET  /api/stock?symbol=<TICKER>` — Single stock + chart
- `GET  /api/scan?source=nifty|watchlist` — Multi-stock scan (max 10)
- `GET  /api/watchlist` · `POST /api/watchlist` · `DELETE /api/watchlist/<symbol>`

## Notes

- Scanner is capped at 10 symbols. Watchlist is also capped at 10.
- Auto-refresh runs every 60 seconds when toggled on.
- Telegram integration was removed in this version to keep the app simple and stable.
