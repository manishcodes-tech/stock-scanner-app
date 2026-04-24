# AI Trading Scanner

## Overview

A Flask-based trading dashboard that scans stocks, computes technical indicators (RSI, EMA100), and generates BUY/SELL/HOLD signals. Supports a personal watchlist and Telegram alerts when signals change.

## Stack

- **Language**: Python 3.11
- **Framework**: Flask
- **Data**: yfinance (Yahoo Finance), pandas, numpy
- **Alerts**: Telegram Bot API (via `requests`)
- **Charting**: Chart.js (CDN)
- **Storage**: JSON files in `flask_app/data/` (watchlist + settings)

## Structure

```
flask_app/
├── app.py                      # Flask app + indicators + scanner + Telegram
├── requirements.txt
├── templates/
│   └── index.html              # Dashboard UI (sidebar + main)
├── static/
│   └── style.css               # Dark professional theme
└── data/                       # Auto-created
    ├── watchlist.json
    └── settings.json
```

## Run

The "Start application" workflow runs `cd flask_app && python app.py` and serves on `0.0.0.0:$PORT` (defaults to 5000).

To install deps locally: `pip install -r flask_app/requirements.txt`

## Endpoints

- `GET  /` — Dashboard UI
- `GET  /api/stock?symbol=<TICKER>` — Single stock data + 30-day chart
- `GET  /api/scan?source=nifty|watchlist` — Multi-stock scan
- `GET  /api/watchlist` · `POST /api/watchlist` · `DELETE /api/watchlist/<symbol>`
- `GET  /api/settings` · `POST /api/settings`
- `POST /api/telegram/test` — Send a test alert

## Telegram Setup

1. Open `@BotFather` on Telegram → `/newbot` → copy the bot token.
2. Send any message to your new bot.
3. Open `@userinfobot` on Telegram to get your numeric Chat ID.
4. In the dashboard sidebar paste both, click **Save**, then click **Send Test**.
5. Toggle **Telegram Alerts: ON**. Alerts fire automatically when a stock's signal changes to BUY or SELL during a scan.

## Notes

- Scanner is limited to 15 symbols per scan for performance.
- Auto-refresh runs every 60 seconds when toggled on (refreshes both the searched stock and the scanner).
- Telegram alerts only fire on **signal change** (e.g. HOLD → BUY) to prevent spam.
- Bot token is stored locally in `data/settings.json` and never sent back to the browser.
