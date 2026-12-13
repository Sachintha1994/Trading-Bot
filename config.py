"""
Binance Trading Bot — Configuration
====================================
All tunable parameters in one place.
Adjust these values to change the bot's behavior.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────
# API CREDENTIALS & ALERTS
# ──────────────────────────────────────────────
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Notifications (Optional — leave blank to disable)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")

# ──────────────────────────────────────────────
# AI ANALYST (LLM) SETTINGS
# ──────────────────────────────────────────────
LLM_ANALYST_ENABLED = True
LLM_MODEL_NAME = "gemini-2.0-flash"
LLM_ANALYST_THRESHOLD = 0.55  # Only trade if AI confidence is >= 55%
FEAR_GREED_ENABLED = True     # Include Crypto Fear & Greed Index in AI context

# ──────────────────────────────────────────────
# TRADING MODE
# ──────────────────────────────────────────────
USE_TESTNET = True  # True = Testnet, False = LIVE
DRY_RUN = True      # True = DEMO MODE (Local simulation, zero risk)
TESTNET_BASE_URL = "https://testnet.binance.vision"
LIVE_BASE_URL = "https://api.binance.com"

# ──────────────────────────────────────────────
# MARKET SETTINGS
# ──────────────────────────────────────────────
# Multi-coin scanner list: bot scans all pairs and trades the strongest signal
TRADING_PAIRS = ["ETHUSDT", "BTCUSDT", "SOLUSDT"]
TRADING_PAIR = TRADING_PAIRS[0]  # Default primary pair

# Automatically parse BASE_ASSET and QUOTE_ASSET from TRADING_PAIR
def _parse_pair(pair):
    common_quotes = ["USDT", "USDC", "BUSD", "TUSD", "FDUSD", "BTC", "ETH", "BNB"]
    for quote in common_quotes:
        if pair.endswith(quote) and len(pair) > len(quote):
            return pair[:-len(quote)], quote
    return pair[:-4], pair[-4:]

BASE_ASSET, QUOTE_ASSET = _parse_pair(TRADING_PAIR)
TIMEFRAME = "1h"         # Candle interval: 1m, 5m, 15m, 1h, 4h, 1d
KLINE_LIMIT = 220        # Enough candles for EMA 200 and all indicators
SL_TP_CHECK_INTERVAL_SECONDS = 10  # Fast real-time SL/TP monitoring interval

# Multi-Timeframe (MTF) Trend Filter
MTF_ENABLED = True
MTF_TIMEFRAME = "4h"     # Higher timeframe for trend confirmation
MTF_EMA_PERIOD = 200     # Trend filter EMA period on higher timeframe

# ──────────────────────────────────────────────
# RISK MANAGEMENT (LOW-RISK PROFILE)
# ──────────────────────────────────────────────
RISK_PER_TRADE = 0.01          # 1% of portfolio per trade
MAX_DAILY_DRAWDOWN = 0.03      # 3% max daily loss — bot halts after this
STOP_LOSS_PCT = 0.02           # Fallback fixed 2% SL
ATR_SL_ENABLED = True          # Use ATR-based dynamic Stop Loss when available
ATR_PERIOD = 14                # ATR lookback period
ATR_SL_MULTIPLIER = 2.0        # SL distance = ATR * multiplier
ATR_SL_MIN_PCT = 0.01          # Minimum 1% SL clamp
ATR_SL_MAX_PCT = 0.05          # Maximum 5% SL clamp
TAKE_PROFIT_LADDER = [0.03, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00] # 3% to 100%
TAKE_PROFIT_PCT = TAKE_PROFIT_LADDER[0]  # Compatibility alias for simple TP
MAX_OPEN_POSITIONS = 1         # Max 1 position at a time
COOLDOWN_CANDLES = 2           # Skip N candles after a losing trade
MIN_ORDER_VALUE_USDT = 10.0    # Binance minimum order value

# ──────────────────────────────────────────────
# CONFLUENCE STRATEGY SETTINGS
# ──────────────────────────────────────────────
CONFLUENCE_BUY_THRESHOLD = 0.65   # Score ≥ 0.65 → BUY signal
CONFLUENCE_SELL_THRESHOLD = 0.35  # Score ≤ 0.35 → SELL signal

# Indicator weights (must sum to 1.0)
INDICATOR_WEIGHTS = {
    "rsi": 0.17,
    "macd": 0.22,
    "bollinger": 0.17,
    "ema_cross": 0.13,
    "volume": 0.08,
    "vwap": 0.08,
    "patterns": 0.15,
}

# ──────────────────────────────────────────────
# TECHNICAL INDICATOR PARAMETERS
# ──────────────────────────────────────────────
# RSI
RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70

# MACD
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

# Bollinger Bands
BB_PERIOD = 20
BB_STD = 2.0

# EMA Crossover
EMA_SHORT = 9
EMA_LONG = 21

# Volume
VOLUME_SPIKE_MULTIPLIER = 1.5  # Volume must be 1.5x average to confirm

# VWAP
VWAP_ENABLED = True

# ──────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────
LOG_DIR = "logs"
TRADE_JOURNAL_FILE = os.path.join(LOG_DIR, "trade_journal.csv")
BOT_LOG_FILE = os.path.join(LOG_DIR, "bot.log")
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR

# ──────────────────────────────────────────────
# DATA CACHE & STATE PERSISTENCE
# ──────────────────────────────────────────────
DATA_DIR = "data"
STATE_FILE = os.path.join(DATA_DIR, "bot_state.json")
AI_HISTORY_FILE = os.path.join(LOG_DIR, "ai_verdicts.json")

# ──────────────────────────────────────────────
# DASHBOARD
# ──────────────────────────────────────────────
DASHBOARD_REFRESH_SECONDS = 10
