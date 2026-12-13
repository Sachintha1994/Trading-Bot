# 🤖 Binance AI-Enhanced Trading Bot (v2.0)

An advanced, production-ready trading bot for **Binance Spot** markets featuring **Multi-Coin Scanning**, **Multi-Timeframe (MTF) Trend Filtering**, **Gemini AI Trade Validation with Market Sentiment**, **ATR Dynamic Stop Loss**, a **Dynamic Moon Ladder**, **Real-Time Alerts**, and an **Interactive Streamlit Dashboard**.

![Dashboard Preview](assets/dashboard_preview.png)

## 🌟 Key Features

- **🔍 Multi-Coin Scanner**: Continuously scans multiple trading pairs (`ETHUSDT`, `BTCUSDT`, `SOLUSDT`, configurable in `config.py`) and automatically selects the highest-conviction signal.
- **⚡ Real-Time Fast SL/TP & Moon Ladder Monitoring**: Monitors open positions every **10 seconds** via live ticker prices (no waiting for candle close) and trails Stop Loss across multi-stage profit targets (3% → 100%).
- **📈 Multi-Timeframe (MTF) Trend Filter**: Confirms lower-timeframe (`1h`) entries against higher-timeframe (`4h`) **EMA 200** trend direction to filter out counter-trend false signals.
- **🧠 Upgraded AI Trade Analyst (Google Gemini)**: Validates technical signals using **recent 10-candle price action**, **MTF trend**, **ATR volatility**, and the live **Crypto Fear & Greed Index**. All verdicts are persisted for dashboard review.
- **🛡️ ATR Dynamic Stop Loss & Crash-Safe State Persistence**:
  - Volatility-adjusted Stop Loss using **ATR(14)** (clamped between 1% and 5%).
  - Active positions, Moon Ladder stages, and risk states are automatically persisted to `data/bot_state.json` so restarts never lose track of open trades.
  - Daily drawdown protection (3% max daily loss) and loss-streak cooldowns.
- **📨 Real-Time Telegram & Discord Alerts**: Instant notifications for trade entries, exits, Moon Ladder stage-ups, and critical errors.
- **💎 Interactive Streamlit Dashboard**:
  - Glassmorphism dark UI with real-time Plotly candlestick charts & indicators.
  - **AI Verdict History** tab with live Crypto Fear & Greed Index.
  - **Interactive Backtester** tab to simulate strategies directly from the UI.
- **🧪 Safe Dry-Run & Testnet Modes**: Simulate trading in real-time with zero financial risk.

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.10+
- Binance API Key & Secret ([Binance Testnet](https://testnet.binance.vision/) recommended for initial setup)
- Google AI (Gemini) API Key
- *(Optional)* Telegram Bot Token & Chat ID, or Discord Webhook URL for alerts

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/Sachintha1994/Trading-Bot.git
cd Trading-Bot

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # On Linux/macOS: source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration
Create a `.env` file in the root directory:
```env
BINANCE_API_KEY=your_api_key_here
BINANCE_API_SECRET=your_api_secret_here
GEMINI_API_KEY=your_gemini_key_here

# Optional: Real-time Alerts
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
DISCORD_WEBHOOK_URL=
```

Adjust trading parameters in `config.py`:
- `TRADING_PAIRS`: List of coin pairs to scan (e.g., `["ETHUSDT", "BTCUSDT", "SOLUSDT"]`).
- `MTF_ENABLED` / `MTF_TIMEFRAME`: Higher-timeframe EMA 200 trend filter settings.
- `ATR_SL_ENABLED` / `TAKE_PROFIT_LADDER`: Dynamic ATR Stop Loss & Moon Ladder targets.
- `DRY_RUN`: Set to `True` for paper simulation, `False` for live/testnet execution.

### 4. Running the Bot
```bash
# Start the Trading Engine
python main.py

# Launch the Visual Dashboard (New Terminal)
streamlit run dashboard/app.py

# Run CLI Backtester
python -m backtesting.backtester --symbol ETHUSDT --days 90
```

## 📊 Strategy Architecture
1. **Multi-Coin Technical Confluence**: Evaluates RSI, MACD, Bollinger Bands, EMA Crossover (9/21), Volume Spike, and VWAP across all configured pairs.
2. **MTF Trend Filter**: Blocks counter-trend trades using the higher-timeframe EMA 200.
3. **ATR Risk Sizing**: Calculates volatility-adjusted Stop Loss and position size.
4. **AI Jury Validation**: Sends indicators, recent price action, MTF trend, and Fear & Greed Index to Google Gemini for final confirmation.
5. **Fast Moon Ladder Exit**: Monitors live price every 10 seconds, bumping Stop Loss upward as profit milestones are reached.

## ⚠️ Disclaimer
This software is for educational purposes only. Use it at your own risk. The authors are not responsible for any financial losses incurred. Cryptocurrency trading involves high risk.

---
Built with ❤️ for the crypto community.
