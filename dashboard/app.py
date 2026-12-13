"""
Binance Trading Bot — Real-Time Dashboard
===========================================
A Streamlit-powered monitoring dashboard with live charts,
indicator panels, trade history, and performance metrics.

Run with:
    streamlit run dashboard/app.py
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

import config
import importlib
importlib.reload(config) # Force reload to pick up changes in config.py
import json
from core.data_engine import BinanceDataEngine
from core.indicators import calculate_all_indicators
from core.strategy import ConfluenceStrategy, SignalType
from core.llm_analyst import get_analyst
from core.patterns import detect_all_patterns
from core.sentiment import get_fear_and_greed
from core.utils import load_trade_journal, calculate_performance, format_price, format_pct
from backtesting.backtester import Backtester

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="🤖 Binance Trading Bot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for dark premium look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;700&display=swap');

    .stApp {
        background-color: #050510;
        color: #f0f2f6;
        font-family: 'Inter', sans-serif;
    }

    .block-container {
        max-width: 98% !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-top: 1.5rem !important;
    }

    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label,
    div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] {
        color: #f0f2f6 !important;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.4rem !important;
    }

    /* Glassmorphism containers */
    div[data-testid="stMetric"], .metric-card {
        background: rgba(255, 255, 255, 0.03) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 16px !important;
        padding: 20px !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
        transition: all 0.3s ease;
    }

    div[data-testid="stMetric"]:hover {
        border: 1px solid rgba(0, 230, 118, 0.3) !important;
        transform: translateY(-2px);
    }

    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 32px;
        font-weight: 700;
        background: linear-gradient(to right, #fff, #aaa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .metric-label {
        font-size: 11px;
        color: #707090;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-weight: 600;
    }

    /* Signal Animations */
    .signal-buy {
        color: #00ffa3;
        text-shadow: 0 0 15px rgba(0, 255, 163, 0.4);
        animation: pulse 2s infinite;
    }

    .signal-sell {
        color: #ff3d71;
        text-shadow: 0 0 15px rgba(255, 61, 113, 0.4);
    }

    @keyframes pulse {
        0% { opacity: 0.8; }
        50% { opacity: 1; }
        100% { opacity: 0.8; }
    }

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #050510;
    }
    ::-webkit-scrollbar-thumb {
        background: #2a2a4a;
        border-radius: 10px;
    }

    .stTabs [data-baseweb="tab-list"] {
        background-color: transparent;
        gap: 20px;
    }

    .stTabs [data-baseweb="tab"] {
        color: #707090;
        background-color: transparent !important;
        border: none !important;
        font-weight: 500;
    }

    .stTabs [aria-selected="true"] {
        color: #00ffa3 !important;
        border-bottom: 2px solid #00ffa3 !important;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# CACHED RESOURCES
# ──────────────────────────────────────────────
@st.cache_resource
def get_data_engine():
    """Create a cached Binance data engine."""
    return BinanceDataEngine()


@st.cache_resource
def get_strategy():
    """Create a cached strategy instance."""
    return ConfluenceStrategy()


# ──────────────────────────────────────────────
# DATA FETCHING
# ──────────────────────────────────────────────
@st.cache_data(ttl=config.DASHBOARD_REFRESH_SECONDS)
def fetch_market_data(symbol: str, interval: str, limit: int):
    """Fetch and cache market data."""
    engine = get_data_engine()
    df = engine.get_klines(symbol=symbol, interval=interval, limit=limit)
    if not df.empty:
        df = calculate_all_indicators(df)
    return df


@st.cache_data(ttl=config.DASHBOARD_REFRESH_SECONDS)
def fetch_price(symbol: str):
    """Fetch current price."""
    engine = get_data_engine()
    return engine.get_current_price(symbol)


# ──────────────────────────────────────────────
# CHART BUILDERS & NEXT-MOVE FORECAST
# ──────────────────────────────────────────────
def compute_price_forecast(df: pd.DataFrame, signal, p_info: dict, steps: int = 12) -> dict:
    """
    Combine Confluence Score, Pattern Score, EMA momentum, and ATR volatility
    to project the likely next-move price path and confidence cone.
    """
    last_time = df.index[-1]
    last_close = float(df["close"].iloc[-1])
    atr = float(df["ATR"].iloc[-1]) if "ATR" in df.columns and pd.notna(df["ATR"].iloc[-1]) else last_close * 0.01

    # Infer candle step duration
    if len(df) >= 2:
        step_delta = df.index[-1] - df.index[-2]
    else:
        step_delta = pd.Timedelta(hours=1)

    # Directional bias (-1.0 bearish to +1.0 bullish)
    conf_bias = ((signal.score if signal else 0.5) - 0.5) * 2.0
    pat_bias = (p_info.get("score", 0.5) - 0.5) * 2.0
    ema_bias = 0.0
    if "EMA_short" in df.columns and "EMA_long" in df.columns:
        ema_diff = float(df["EMA_short"].iloc[-1] - df["EMA_long"].iloc[-1])
        ema_bias = max(-1.0, min(1.0, ema_diff / max(atr, 1e-9)))

    combined_bias = (0.50 * conf_bias) + (0.30 * pat_bias) + (0.20 * ema_bias)
    combined_bias = max(-1.0, min(1.0, combined_bias))

    # Build projected timestamps and price path
    future_times = [last_time + step_delta * i for i in range(0, steps + 1)]
    projected = [last_close]
    upper_band = [last_close]
    lower_band = [last_close]

    drift_per_step = combined_bias * atr * 0.35
    for i in range(1, steps + 1):
        mid = last_close + drift_per_step * i
        spread = atr * (i ** 0.5) * 0.65
        projected.append(round(mid, 2))
        upper_band.append(round(mid + spread, 2))
        lower_band.append(round(mid - spread, 2))

    target_price = projected[-1]
    expected_pct = ((target_price - last_close) / max(last_close, 1e-9)) * 100.0
    if combined_bias >= 0.15:
        direction = "BULLISH 📈"
    elif combined_bias <= -0.15:
        direction = "BEARISH 📉"
    else:
        direction = "SIDEWAYS / NEUTRAL ⚖️"

    return {
        "times": future_times,
        "projected": projected,
        "upper": upper_band,
        "lower": lower_band,
        "target_price": target_price,
        "expected_pct": expected_pct,
        "direction": direction,
        "bias": combined_bias,
    }


def compute_trade_setup(df: pd.DataFrame, signal, p_info: dict, forecast: dict) -> dict:
    """
    Calculate concrete Entry, Stop Loss (ATR-adjusted), and TP1/TP2/TP3 levels
    plus Risk:Reward ratio so the user knows exact trade levels at a glance.
    """
    entry = float(df["close"].iloc[-1])
    atr = float(df["ATR"].iloc[-1]) if "ATR" in df.columns and pd.notna(df["ATR"].iloc[-1]) else entry * config.STOP_LOSS_PCT

    # Determine direction
    if signal and signal.type == SignalType.BUY:
        side = "BUY"
        status_label = "🟢 ENTER LONG (BUY NOW)"
    elif signal and signal.type == SignalType.SELL:
        side = "SELL"
        status_label = "🔴 ENTER SHORT (SELL NOW)"
    else:
        side = "BUY" if forecast["bias"] >= 0 else "SELL"
        status_label = f"🟡 WAIT / WATCH ({'LONG' if side == 'BUY' else 'SHORT'} BIAS)"

    # ATR-based Stop Loss distance (clamped between 1% and 5%)
    raw_sl_pct = (atr * getattr(config, "ATR_SL_MULTIPLIER", 2.0)) / max(entry, 1e-9)
    sl_pct = max(getattr(config, "ATR_SL_MIN_PCT", 0.01), min(getattr(config, "ATR_SL_MAX_PCT", 0.05), raw_sl_pct))

    if side == "BUY":
        stop_loss = round(entry * (1 - sl_pct), 2)
        tp1 = round(entry * (1 + config.TAKE_PROFIT_LADDER[0]), 2)
        tp2 = round(entry * (1 + config.TAKE_PROFIT_LADDER[1]), 2)
        tp3 = round(entry * (1 + config.TAKE_PROFIT_LADDER[2]), 2)
    else:
        stop_loss = round(entry * (1 + sl_pct), 2)
        tp1 = round(entry * (1 - config.TAKE_PROFIT_LADDER[0]), 2)
        tp2 = round(entry * (1 - config.TAKE_PROFIT_LADDER[1]), 2)
        tp3 = round(entry * (1 - config.TAKE_PROFIT_LADDER[2]), 2)

    risk = abs(entry - stop_loss)
    reward_tp1 = abs(tp1 - entry)
    reward_tp2 = abs(tp2 - entry)
    rr_tp1 = round(reward_tp1 / max(risk, 1e-9), 2)
    rr_tp2 = round(reward_tp2 / max(risk, 1e-9), 2)

    return {
        "side": side,
        "status_label": status_label,
        "entry": round(entry, 2),
        "stop_loss": stop_loss,
        "sl_pct": sl_pct * 100.0,
        "tp1": tp1,
        "tp1_pct": config.TAKE_PROFIT_LADDER[0] * 100.0,
        "tp2": tp2,
        "tp2_pct": config.TAKE_PROFIT_LADDER[1] * 100.0,
        "tp3": tp3,
        "tp3_pct": config.TAKE_PROFIT_LADDER[2] * 100.0,
        "rr_tp1": rr_tp1,
        "rr_tp2": rr_tp2,
    }


def create_main_chart(df: pd.DataFrame, signal=None):
    """Create an all-in-one interactive candlestick chart with indicators, patterns & forecast."""

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        row_heights=[0.72, 0.14, 0.14],
        subplot_titles=("", "RSI", "Volume"),
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price",
            increasing_line_color="#00e676",
            decreasing_line_color="#ff5252",
            increasing_fillcolor="#00e676",
            decreasing_fillcolor="#ff5252",
        ),
        row=1, col=1,
    )

    # Bollinger Bands
    if "BB_upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_upper"], name="BB Upper",
            line=dict(color="rgba(120, 120, 200, 0.4)", width=1, dash="dot"),
            showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_lower"], name="BB Lower",
            line=dict(color="rgba(120, 120, 200, 0.4)", width=1, dash="dot"),
            fill="tonexty", fillcolor="rgba(120, 120, 200, 0.05)",
            showlegend=False,
        ), row=1, col=1)

    # EMAs
    if "EMA_short" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["EMA_short"], name=f"EMA {config.EMA_SHORT}",
            line=dict(color="#ffd740", width=1.5),
        ), row=1, col=1)
    if "EMA_long" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["EMA_long"], name=f"EMA {config.EMA_LONG}",
            line=dict(color="#40c4ff", width=1.5),
        ), row=1, col=1)

    # Support & Resistance levels
    p_info = detect_all_patterns(df)
    if p_info["resistance"] > 0:
        fig.add_hline(
            y=p_info["resistance"], line_dash="dash", line_color="rgba(255, 82, 82, 0.7)",
            annotation_text=f"Resistance ${p_info['resistance']:,.2f}",
            annotation_position="top right", row=1, col=1,
        )
    if p_info["support"] > 0:
        fig.add_hline(
            y=p_info["support"], line_dash="dash", line_color="rgba(0, 230, 118, 0.7)",
            annotation_text=f"Support ${p_info['support']:,.2f}",
            annotation_position="bottom right", row=1, col=1,
        )

    # VWAP
    if "VWAP" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["VWAP"], name="VWAP",
            line=dict(color="#e040fb", width=1, dash="dash"),
        ), row=1, col=1)

    # Next-Move Price Prediction Cone & Projected Path
    forecast = compute_price_forecast(df, signal, p_info, steps=12)
    cone_color = "rgba(0, 255, 163, 0.12)" if forecast["bias"] >= 0 else "rgba(255, 82, 82, 0.12)"
    line_color = "#00ffa3" if forecast["bias"] >= 0 else "#ff5252"

    fig.add_trace(go.Scatter(
        x=forecast["times"], y=forecast["upper"], name="Forecast Upper",
        line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=forecast["times"], y=forecast["lower"], name="Forecast Cone",
        line=dict(color="rgba(0,0,0,0)"), fill="tonexty", fillcolor=cone_color,
        showlegend=True, hoverinfo="skip",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=forecast["times"], y=forecast["projected"], name="🔮 Projected Path",
        line=dict(color=line_color, width=2.5, dash="dashdot"),
    ), row=1, col=1)

    # Draw Trade Setup Levels (Entry, Stop Loss, TP1, TP2) directly on chart
    setup = compute_trade_setup(df, signal, p_info, forecast)
    fig.add_hline(
        y=setup["entry"], line_dash="dot", line_color="rgba(255, 255, 255, 0.7)",
        annotation_text=f"Entry ${setup['entry']:,.2f}",
        annotation_position="top left", row=1, col=1,
    )
    fig.add_hline(
        y=setup["stop_loss"], line_dash="solid", line_color="#ff3d71", line_width=1.5,
        annotation_text=f"🛑 SL ${setup['stop_loss']:,.2f} (-{setup['sl_pct']:.1f}%)",
        annotation_position="bottom left", row=1, col=1,
    )
    fig.add_hline(
        y=setup["tp1"], line_dash="dash", line_color="#00ffa3", line_width=1.5,
        annotation_text=f"🎯 TP1 ${setup['tp1']:,.2f} (+{setup['tp1_pct']:.0f}%)",
        annotation_position="top left", row=1, col=1,
    )
    fig.add_hline(
        y=setup["tp2"], line_dash="dash", line_color="#00e5ff", line_width=1.2,
        annotation_text=f"🚀 TP2 ${setup['tp2']:,.2f} (+{setup['tp2_pct']:.0f}%)",
        annotation_position="top left", row=1, col=1,
    )

    # Annotate predicted target at the end of the forecast
    fig.add_annotation(
        x=forecast["times"][-1],
        y=forecast["target_price"],
        text=f"🔮 Target: ${forecast['target_price']:,.2f} ({forecast['expected_pct']:+.2f}%)",
        showarrow=True,
        arrowhead=2,
        arrowcolor=line_color,
        bgcolor="rgba(10, 10, 26, 0.9)",
        bordercolor=line_color,
        font=dict(color=line_color, size=12),
        row=1, col=1,
    )

    # Annotate active pattern directly on the latest candle
    if p_info["patterns"]:
        top_pat = p_info["patterns"][0]
        pat_color = "#00ffa3" if top_pat["type"] == "BULLISH" else "#ff5252" if top_pat["type"] == "BEARISH" else "#ffd740"
        fig.add_annotation(
            x=df.index[-1],
            y=float(df["high"].iloc[-1]),
            text=f"📐 {top_pat['name']}",
            showarrow=True,
            arrowhead=2,
            ay=-35,
            arrowcolor=pat_color,
            bgcolor="rgba(10, 10, 26, 0.9)",
            bordercolor=pat_color,
            font=dict(color=pat_color, size=11),
            row=1, col=1,
        )

    # RSI
    if "rsi" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["rsi"], name="RSI",
            line=dict(color="#7c4dff", width=2),
        ), row=2, col=1)
        # Overbought/Oversold lines
        fig.add_hline(y=config.RSI_OVERBOUGHT, line_dash="dash",
                     line_color="rgba(255, 82, 82, 0.5)", row=2, col=1)
        fig.add_hline(y=config.RSI_OVERSOLD, line_dash="dash",
                     line_color="rgba(0, 230, 118, 0.5)", row=2, col=1)
        fig.add_hrect(y0=config.RSI_OVERSOLD, y1=config.RSI_OVERBOUGHT,
                     fillcolor="rgba(124, 77, 255, 0.05)", line_width=0, row=2, col=1)

    # Volume
    colors = ["#00e676" if c >= o else "#ff5252"
              for c, o in zip(df["close"], df["open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["volume"], name="Volume",
        marker_color=colors, opacity=0.6,
    ), row=3, col=1)

    if "vol_sma" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["vol_sma"], name="Vol SMA",
            line=dict(color="#ffd740", width=1),
        ), row=3, col=1)

    # Layout
    fig.update_layout(
        template="plotly_dark",
        height=950,
        margin=dict(l=0, r=0, t=30, b=0),
        paper_bgcolor="#0a0a1a",
        plot_bgcolor="#0a0a1a",
        font=dict(family="Inter", color="#e0e0e0"),
        xaxis_rangeslider_visible=False,
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis3=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
    )

    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")

    return fig


def create_equity_chart(trades: list[dict]):
    """Create an equity curve chart from trade history."""
    if not trades:
        return None

    equity = 10000.0
    points = [{"trade": 0, "equity": equity}]

    for i, t in enumerate(trades):
        try:
            pnl = float(t.get("pnl_usdt", 0))
            equity += pnl
            points.append({"trade": i + 1, "equity": equity})
        except (ValueError, TypeError):
            pass

    df = pd.DataFrame(points)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["trade"], y=df["equity"],
        fill="tozeroy",
        fillcolor="rgba(0, 230, 118, 0.1)",
        line=dict(color="#00e676", width=2),
        name="Portfolio Value",
    ))

    fig.update_layout(
        template="plotly_dark",
        height=300,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="#0a0a1a",
        plot_bgcolor="#0a0a1a",
        font=dict(family="Inter", color="#e0e0e0"),
        xaxis_title="Trade #",
        yaxis_title="Portfolio Value ($)",
    )

    return fig


def update_config_settings(new_pair: str, new_interval: str):
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        import re
        # Update TRADING_PAIR
        pattern_pair = r'(TRADING_PAIR\s*=\s*["\'])[A-Z0-9]+(["\'])'
        content = re.sub(pattern_pair, r'\g<1>' + new_pair + r'\g<2>', content)
        
        # Update TIMEFRAME
        pattern_interval = r'(TIMEFRAME\s*=\s*["\'])\w+(["\'])'
        content = re.sub(pattern_interval, r'\g<1>' + new_interval + r'\g<2>', content)
        
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(content)
        return True
    except Exception as e:
        st.error(f"Failed to update config.py: {e}")
        return False


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    # Interactive Coin Pair Selector
    st.markdown("### 💱 Active Pair")
    popular_pairs = ["BNBUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "XRPUSDT", "Custom"]
    
    default_index = 0
    if config.TRADING_PAIR in popular_pairs:
        default_index = popular_pairs.index(config.TRADING_PAIR)
    else:
        default_index = popular_pairs.index("Custom")
        
    selected_pair = st.selectbox("Select Coin Pair", popular_pairs, index=default_index)
    
    if selected_pair == "Custom":
        symbol = st.text_input("Enter Custom Pair", value=config.TRADING_PAIR).upper().strip()
    else:
        symbol = selected_pair

    # Interactive Timeframe Selector
    st.markdown("### ⏱️ Timeframe")
    popular_intervals = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d"]
    
    default_interval_index = 0
    if config.TIMEFRAME in popular_intervals:
        default_interval_index = popular_intervals.index(config.TIMEFRAME)
        
    interval = st.selectbox("Select Timeframe", popular_intervals, index=default_interval_index)

    # Save to config.py if desired
    settings_changed = (symbol != config.TRADING_PAIR) or (interval != config.TIMEFRAME)
    if settings_changed:
        st.warning(
            f"Viewing: **{symbol}** ({interval})\n"
            f"Bot default: **{config.TRADING_PAIR}** ({config.TIMEFRAME})"
        )
        if st.button("💾 Set as Bot Default (updates config.py)"):
            if update_config_settings(symbol, interval):
                st.success(f"Updated config.py to {symbol} ({interval})!")
                st.rerun()
    else:
        st.success(f"Active: **{symbol}** | **{interval}** (Bot Default)")

    candles = st.slider("Candles to display", 50, 500, config.KLINE_LIMIT)

    st.markdown("---")

    mode = "🟡 TESTNET" if config.USE_TESTNET else "🔴 LIVE"
    st.markdown(f"**Mode:** {mode}")
    st.markdown(f"**Risk/Trade:** {config.RISK_PER_TRADE * 100:.1f}%")
    st.markdown(f"**Max Drawdown:** {config.MAX_DAILY_DRAWDOWN * 100:.1f}%")
    st.markdown(f"**Buy Threshold:** {config.CONFLUENCE_BUY_THRESHOLD}")

    st.markdown("---")
    auto_refresh = st.toggle("Auto Refresh", value=True)
    if auto_refresh:
        st.markdown(f"_Refreshing every {config.DASHBOARD_REFRESH_SECONDS}s_")


# ──────────────────────────────────────────────
# MAIN CONTENT
# ──────────────────────────────────────────────
from datetime import datetime, timezone
st.markdown("# 🤖 Binance Trading Bot Dashboard")
st.caption(
    f"🟢 LIVE • Last updated: **{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}** "
    f"• Auto-refresh: {'Every ' + str(config.DASHBOARD_REFRESH_SECONDS) + 's' if auto_refresh else 'OFF'}"
)

# Fetch data
df = fetch_market_data(symbol, interval, candles)

if df.empty:
    st.error("❌ Could not fetch market data. Check your connection and API configuration.")
    st.stop()

# Get current signal
strategy = get_strategy()
signal = strategy.evaluate(df)
latest = df.iloc[-1]
current_price = float(latest["close"])

# ── Top Metrics Row ──────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("💲 Price", format_price(current_price))

with col2:
    price_change = (float(df["close"].iloc[-1]) - float(df["close"].iloc[-2])) / float(df["close"].iloc[-2]) * 100
    st.metric("📊 Change", format_pct(price_change), delta=f"{price_change:.2f}%")

with col3:
    signal_map = {
        SignalType.BUY: ("🟢 BUY", "signal-buy"),
        SignalType.SELL: ("🔴 SELL", "signal-sell"),
        SignalType.HOLD: ("🟡 HOLD", "signal-hold"),
    }
    sig_text, sig_class = signal_map.get(signal.type, ("⚪ N/A", "signal-hold"))
    st.metric("🎯 Signal", sig_text)

with col4:
    score_pct = signal.score * 100
    st.metric("📈 Confidence", f"{score_pct:.1f}%")

with col5:
    rsi_val = latest.get("rsi", 0)
    rsi_display = f"{rsi_val:.1f}" if not pd.isna(rsi_val) else "N/A"
    st.metric("⚡ RSI", rsi_display)

st.markdown("---")

# ── All-in-One Analysis, Trade Setup & Next-Move Prediction Chart ───────
p_info_summary = detect_all_patterns(df)
fc_summary = compute_price_forecast(df, signal, p_info_summary, steps=12)
trade_setup = compute_trade_setup(df, signal, p_info_summary, fc_summary)

st.markdown("### 🎯 Recommended Trade Setup (Entry • Stop Loss • Take Profit)")
st.markdown(f"**Status:** {trade_setup['status_label']} &nbsp;|&nbsp; **R:R (TP1 / TP2):** `1:{trade_setup['rr_tp1']}` / `1:{trade_setup['rr_tp2']}`")
ts1, ts2, ts3, ts4, ts5 = st.columns(5)
ts1.metric("📍 Entry Price", format_price(trade_setup["entry"]))
ts2.metric("🛑 Stop Loss", format_price(trade_setup["stop_loss"]), delta=f"-{trade_setup['sl_pct']:.2f}%", delta_color="inverse")
ts3.metric("🎯 TP 1", format_price(trade_setup["tp1"]), delta=f"+{trade_setup['tp1_pct']:.0f}%")
ts4.metric("🚀 TP 2", format_price(trade_setup["tp2"]), delta=f"+{trade_setup['tp2_pct']:.0f}%")
ts5.metric("🌕 TP 3", format_price(trade_setup["tp3"]), delta=f"+{trade_setup['tp3_pct']:.0f}%")

st.markdown("### 🔮 All-in-One Technical Analysis & Next-Move Prediction (12-Candle Forecast)")
fc1, fc2, fc3, fc4 = st.columns(4)
fc1.metric("Predicted Bias", fc_summary["direction"])
fc2.metric("Projected Target", format_price(fc_summary["target_price"]), delta=f"{fc_summary['expected_pct']:+.2f}%")
fc3.metric("Expected Range", f"{format_price(fc_summary['lower'][-1])} – {format_price(fc_summary['upper'][-1])}")
fc4.metric("Key S / R", f"{format_price(p_info_summary['support'])} / {format_price(p_info_summary['resistance'])}")

fig = create_main_chart(df, signal)
st.plotly_chart(fig, use_container_width=True)

# ── AI Analyst Reasoning ──────────────────────
if config.LLM_ANALYST_ENABLED and config.GEMINI_API_KEY:
    st.markdown("### 🧠 AI Analyst Reasoning")
    with st.status("AI Analyst is reviewing technicals...", expanded=True) as status:
        analyst = get_analyst()
        ai_verdict = analyst.analyze_trade(
            symbol=symbol,
            side=signal.type.value,
            current_price=current_price,
            df=df,
            technical_reasons=signal.reasons,
            confluence_score=signal.score
        )
        status.update(label="Analysis Complete", state="complete", expanded=True)
        
        c1, c2 = st.columns([1, 4])
        with c1:
            conf = ai_verdict.get("confidence", 0) * 100
            st.metric("AI Confidence", f"{conf:.0f}%")
            
            action = ai_verdict.get("action", "HOLD")
            if action == "BUY":
                st.markdown('<div class="signal-buy">🟢 BUY</div>', unsafe_allow_html=True)
            elif action == "SELL":
                st.markdown('<div class="signal-sell">🔴 SELL</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="signal-hold">🟡 HOLD</div>', unsafe_allow_html=True)
        
        with c2:
            st.info(ai_verdict.get("reasoning", "No reasoning provided."))

# ── Chart & Candlestick Patterns ─────────────
pattern_data = detect_all_patterns(df)
st.markdown("### 📐 Chart & Candlestick Patterns")
p_col1, p_col2, p_col3 = st.columns(3)
p_col1.metric("Support Level", format_price(pattern_data["support"]))
p_col2.metric("Resistance Level", format_price(pattern_data["resistance"]))
p_col3.metric("Pattern Score", f"{pattern_data['score']:.2f}")

if pattern_data["patterns"]:
    for p in pattern_data["patterns"]:
        badge = "🟢" if p["type"] == "BULLISH" else "🔴" if p["type"] == "BEARISH" else "🟡"
        st.info(f"{badge} **{p['name']}** ({p['category']} • {p['type']}) — {p['detail']}")
else:
    st.caption("No active reversal or breakout patterns on the current candle.")

# ── Indicator Details ────────────────────────
st.markdown("### 🔍 Signal Breakdown")

ind_cols = st.columns(3)

for i, reason in enumerate(signal.reasons):
    col = ind_cols[i % 3]
    with col:
        if "bullish" in reason.lower() or "oversold" in reason.lower() or "below" in reason.lower() or "↗" in reason:
            css_class = "indicator-bullish"
        elif "bearish" in reason.lower() or "overbought" in reason.lower() or "above" in reason.lower() or "↘" in reason:
            css_class = "indicator-bearish"
        else:
            css_class = "indicator-neutral"
        st.markdown(f'<div class="{css_class}">{reason}</div>', unsafe_allow_html=True)

# ── Indicator Weights & Scores ───────────────
st.markdown("### ⚖️ Indicator Scores")

score_data = []
for key, weight in config.INDICATOR_WEIGHTS.items():
    score = signal.indicator_scores.get(key, 0.5)
    weighted = score * weight
    bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
    direction = "🟢" if score > 0.55 else "🔴" if score < 0.45 else "🟡"
    score_data.append({
        "Indicator": key.upper(),
        "Signal": direction,
        "Score": f"{score:.2f}",
        "Weight": f"{weight:.0%}",
        "Weighted": f"{weighted:.4f}",
        "Strength": bar,
    })

score_df = pd.DataFrame(score_data)
st.dataframe(score_df, use_container_width=True, hide_index=True)

st.markdown(f"**Composite Score: {signal.score:.4f}** | Threshold: ≥ {config.CONFLUENCE_BUY_THRESHOLD} (BUY) / ≤ {config.CONFLUENCE_SELL_THRESHOLD} (SELL)")

# ── Trade History, Performance, AI History & Backtester ──────────────
st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Trade History",
    "📊 Performance",
    "🧠 AI Verdict History",
    "🧪 Interactive Backtester",
])

with tab1:
    trades = load_trade_journal()
    if trades:
        trade_df = pd.DataFrame(trades)
        # Display most recent first
        trade_df = trade_df.iloc[::-1].head(50)
        st.dataframe(trade_df, use_container_width=True, hide_index=True)
    else:
        st.info("No trades recorded yet. Start the bot with `python main.py` to begin trading.")

with tab2:
    trades = load_trade_journal()
    if trades:
        perf = calculate_performance(trades)

        perf_cols = st.columns(4)
        with perf_cols[0]:
            st.metric("Total Trades", perf["total_trades"])
        with perf_cols[1]:
            st.metric("Win Rate", f"{perf['win_rate']:.1f}%")
        with perf_cols[2]:
            st.metric("Total P&L", format_pct(perf["total_pnl_pct"]))
        with perf_cols[3]:
            st.metric("Max Drawdown", format_pct(perf["max_drawdown_pct"]))

        # Equity curve
        closed_trades = [t for t in trades if t.get("status") == "CLOSED"]
        if closed_trades:
            eq_chart = create_equity_chart(closed_trades)
            if eq_chart:
                st.plotly_chart(eq_chart, use_container_width=True)
    else:
        st.info("No performance data available yet.")

with tab3:
    sentiment = get_fear_and_greed()
    st.metric(
        "😨😁 Crypto Fear & Greed Index",
        f"{sentiment['value']} / 100",
        sentiment["classification"],
    )
    ai_history_file = getattr(config, "AI_HISTORY_FILE", os.path.join(config.LOG_DIR, "ai_verdicts.json"))
    if os.path.exists(ai_history_file):
        try:
            with open(ai_history_file, "r", encoding="utf-8") as f:
                ai_records = json.load(f)
            if ai_records:
                ai_df = pd.DataFrame(ai_records).iloc[::-1].head(50)
                st.dataframe(ai_df, use_container_width=True, hide_index=True)
            else:
                st.info("No AI verdicts recorded yet.")
        except Exception as e:
            st.warning(f"Could not load AI verdict history: {e}")
    else:
        st.info("No AI verdicts recorded yet. Run the bot or trigger an AI analysis.")

with tab4:
    st.markdown("Run a quick historical simulation using the current Confluence Strategy.")
    bt_col1, bt_col2, bt_col3 = st.columns(3)
    with bt_col1:
        bt_symbol = st.selectbox(
            "Pair",
            getattr(config, "TRADING_PAIRS", [config.TRADING_PAIR]),
            key="bt_symbol",
        )
    with bt_col2:
        bt_days = st.slider("Lookback Days", min_value=7, max_value=180, value=30, key="bt_days")
    with bt_col3:
        bt_balance = st.number_input("Initial Balance (USDT)", min_value=100.0, value=10000.0, step=500.0)

    if st.button("🚀 Run Backtest", key="run_bt_btn"):
        with st.spinner(f"Running backtest for {bt_symbol} ({bt_days} days)..."):
            bt = Backtester(symbol=bt_symbol, initial_balance=bt_balance)
            hist_df = bt.fetch_historical_data(days=bt_days)
            if not hist_df.empty:
                metrics = bt.run(hist_df)
                if metrics:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Final Balance", format_price(metrics.get("final_balance", bt_balance)))
                    m2.metric("Total Return", format_pct(metrics.get("total_return_pct", 0)))
                    m3.metric("Win Rate", f"{metrics.get('win_rate', 0):.1f}%")
                    m4.metric("Total Trades", metrics.get("total_trades", 0))
                    if bt.trades:
                        st.dataframe(pd.DataFrame(bt.trades), use_container_width=True, hide_index=True)
                else:
                    st.warning("Not enough data to complete backtest.")
            else:
                st.error("Failed to fetch historical data from Binance.")

# Footer
st.markdown("---")
st.markdown(
    '<div style="text-align: center; color: #555; font-size: 12px;">'
    '🤖 Binance Trading Bot Dashboard • Confluence Strategy Engine • '
    f'Mode: {"TESTNET" if config.USE_TESTNET else "LIVE"}'
    '</div>',
    unsafe_allow_html=True,
)

# ── Live Auto-Refresh Loop ───────────────────
if auto_refresh:
    import time
    time.sleep(config.DASHBOARD_REFRESH_SECONDS)
    st.cache_data.clear()
    st.rerun()
