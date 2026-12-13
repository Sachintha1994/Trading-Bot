"""
Binance Trading Bot — Technical Indicators
============================================
Calculates RSI, MACD, Bollinger Bands, EMA, VWAP, ATR, and Volume Analysis
using pure pandas & numpy for fast, dependency-free reliability across all
Python versions and cloud environments (including Streamlit Cloud).
"""

import numpy as np
import pandas as pd

import config
from core.utils import get_logger

logger = get_logger("Indicators")


def calculate_rsi(df: pd.DataFrame, period: int = None) -> pd.Series:
    """
    Calculate Relative Strength Index (RSI) using Wilder's smoothing (RMA).
    """
    period = period or config.RSI_PERIOD
    delta = df["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(100.0).where(avg_loss != 0, 100.0)
    rsi.name = "rsi"
    return rsi


def calculate_macd(
    df: pd.DataFrame,
    fast: int = None,
    slow: int = None,
    signal: int = None,
) -> pd.DataFrame:
    """
    Calculate MACD (Moving Average Convergence Divergence).
    Returns DataFrame with columns: MACD_line, MACD_histogram, MACD_signal.
    """
    fast = fast or config.MACD_FAST
    slow = slow or config.MACD_SLOW
    signal = signal or config.MACD_SIGNAL

    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(span=signal, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    return pd.DataFrame({
        "MACD_line": macd_line,
        "MACD_histogram": macd_hist,
        "MACD_signal": macd_signal,
    })


def calculate_bollinger_bands(
    df: pd.DataFrame,
    period: int = None,
    std: float = None,
) -> pd.DataFrame:
    """
    Calculate Bollinger Bands.
    Returns DataFrame with columns: BB_lower, BB_mid, BB_upper, BB_bandwidth, BB_pct.
    """
    period = period or config.BB_PERIOD
    std = std or config.BB_STD

    bb_mid = df["close"].rolling(window=period).mean()
    bb_std = df["close"].rolling(window=period).std(ddof=0)
    bb_upper = bb_mid + (std * bb_std)
    bb_lower = bb_mid - (std * bb_std)

    band_range = (bb_upper - bb_lower).replace(0, np.nan)
    bb_bandwidth = (band_range / bb_mid.replace(0, np.nan)) * 100.0
    bb_pct = (df["close"] - bb_lower) / band_range

    return pd.DataFrame({
        "BB_lower": bb_lower,
        "BB_mid": bb_mid,
        "BB_upper": bb_upper,
        "BB_bandwidth": bb_bandwidth,
        "BB_pct": bb_pct,
    })


def calculate_ema(df: pd.DataFrame, short: int = None, long: int = None) -> pd.DataFrame:
    """
    Calculate EMA crossover signals.
    Returns DataFrame with columns: EMA_short, EMA_long.
    """
    short = short or config.EMA_SHORT
    long = long or config.EMA_LONG

    ema_short = df["close"].ewm(span=short, adjust=False).mean()
    ema_long = df["close"].ewm(span=long, adjust=False).mean()

    return pd.DataFrame({"EMA_short": ema_short, "EMA_long": ema_long})


def calculate_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Calculate Volume Weighted Average Price (VWAP).
    """
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    vwap = (typical_price * df["volume"]).cumsum() / df["volume"].cumsum().replace(0, np.nan)
    vwap.name = "VWAP"
    return vwap


def calculate_volume_analysis(df: pd.DataFrame, multiplier: float = None) -> pd.DataFrame:
    """
    Analyze volume patterns.
    Returns DataFrame with columns: vol_sma, vol_ratio, vol_spike.
    """
    multiplier = multiplier or config.VOLUME_SPIKE_MULTIPLIER
    period = 20

    vol_sma = df["volume"].rolling(window=period).mean()
    vol_ratio = df["volume"] / vol_sma.replace(0, np.nan)
    vol_spike = vol_ratio > multiplier

    return pd.DataFrame({
        "vol_sma": vol_sma,
        "vol_ratio": vol_ratio,
        "vol_spike": vol_spike,
    })


def calculate_atr(df: pd.DataFrame, period: int = None) -> pd.Series:
    """
    Calculate Average True Range (ATR) for volatility-adjusted Stop Loss.
    """
    period = period or config.ATR_PERIOD
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    atr.name = "ATR"
    return atr


def calculate_trend_ema(df: pd.DataFrame, period: int = None) -> pd.Series:
    """
    Calculate long-term Trend EMA (default 200) for Multi-Timeframe trend filtering.
    """
    period = period or config.MTF_EMA_PERIOD
    trend_ema = df["close"].ewm(span=period, adjust=False).mean()
    trend_ema.name = "EMA_trend"
    return trend_ema


def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate ALL technical indicators and append them to the DataFrame.
    """
    if df.empty:
        logger.warning("⚠ Empty DataFrame — cannot calculate indicators")
        return df

    result = df.copy()

    # RSI
    result["rsi"] = calculate_rsi(result)

    # MACD
    result = pd.concat([result, calculate_macd(result)], axis=1)

    # Bollinger Bands
    result = pd.concat([result, calculate_bollinger_bands(result)], axis=1)

    # EMA Crossover
    result = pd.concat([result, calculate_ema(result)], axis=1)

    # VWAP
    if config.VWAP_ENABLED:
        result["VWAP"] = calculate_vwap(result)

    # Volume Analysis
    result = pd.concat([result, calculate_volume_analysis(result)], axis=1)

    # ATR (Volatility for Dynamic Stop Loss)
    result["ATR"] = calculate_atr(result)

    # Trend EMA (EMA 200)
    result["EMA_trend"] = calculate_trend_ema(result)

    logger.debug(
        "📐 Indicators calculated — RSI: %.1f | MACD: %.2f | BB_pct: %.2f",
        result["rsi"].iloc[-1] if "rsi" in result.columns else 0,
        result["MACD_line"].iloc[-1] if "MACD_line" in result.columns else 0,
        result["BB_pct"].iloc[-1] if "BB_pct" in result.columns else 0,
    )

    return result
