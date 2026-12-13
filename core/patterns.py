"""
Binance Trading Bot — Candlestick & Chart Pattern Recognition
==============================================================
Detects classic candlestick patterns (Engulfing, Hammer, Shooting Star,
Doji, Morning/Evening Star) and chart structure patterns (Support/Resistance
Breakouts, Double Top/Bottom, Triangle Breakouts) using pure pandas/numpy.
"""

import numpy as np
import pandas as pd


def _detect_candlestick_patterns(df: pd.DataFrame) -> list[dict]:
    """Detect candlestick patterns on the latest 1–3 candles."""
    patterns = []
    if len(df) < 3:
        return patterns

    c0 = df.iloc[-1]
    c1 = df.iloc[-2]
    c2 = df.iloc[-3]

    o0, h0, l0, cl0 = float(c0["open"]), float(c0["high"]), float(c0["low"]), float(c0["close"])
    o1, h1, l1, cl1 = float(c1["open"]), float(c1["high"]), float(c1["low"]), float(c1["close"])
    o2, h2, l2, cl2 = float(c2["open"]), float(c2["high"]), float(c2["low"]), float(c2["close"])

    body0 = abs(cl0 - o0)
    rng0 = max(h0 - l0, 1e-9)
    upper_wick0 = h0 - max(o0, cl0)
    lower_wick0 = min(o0, cl0) - l0

    body1 = abs(cl1 - o1)
    rng1 = max(h1 - l1, 1e-9)

    body2 = abs(cl2 - o2)
    rng2 = max(h2 - l2, 1e-9)

    # 1. Doji
    if body0 / rng0 < 0.1:
        patterns.append({
            "name": "Doji",
            "type": "NEUTRAL",
            "category": "CANDLESTICK",
            "detail": "Market indecision (tiny body)",
        })

    # 2. Hammer (Bullish Reversal)
    if lower_wick0 >= 2.0 * max(body0, rng0 * 0.05) and upper_wick0 <= body0 * 0.5 and body0 / rng0 < 0.4:
        patterns.append({
            "name": "Hammer",
            "type": "BULLISH",
            "category": "CANDLESTICK",
            "detail": "Long lower wick rejection (bullish reversal)",
        })

    # 3. Shooting Star (Bearish Reversal)
    if upper_wick0 >= 2.0 * max(body0, rng0 * 0.05) and lower_wick0 <= body0 * 0.5 and body0 / rng0 < 0.4:
        patterns.append({
            "name": "Shooting Star",
            "type": "BEARISH",
            "category": "CANDLESTICK",
            "detail": "Long upper wick rejection (bearish reversal)",
        })

    # 4. Bullish Engulfing
    if cl1 < o1 and cl0 > o0 and o0 <= cl1 and cl0 >= o1 and body0 > body1:
        patterns.append({
            "name": "Bullish Engulfing",
            "type": "BULLISH",
            "category": "CANDLESTICK",
            "detail": "Green candle fully engulfs prior red candle",
        })

    # 5. Bearish Engulfing
    if cl1 > o1 and cl0 < o0 and o0 >= cl1 and cl0 <= o1 and body0 > body1:
        patterns.append({
            "name": "Bearish Engulfing",
            "type": "BEARISH",
            "category": "CANDLESTICK",
            "detail": "Red candle fully engulfs prior green candle",
        })

    # 6. Morning Star (3-candle Bullish Reversal)
    if (
        cl2 < o2 and (body2 / rng2 > 0.4)
        and (body1 / rng1 < 0.3)
        and cl0 > o0 and cl0 > (o2 + cl2) / 2
    ):
        patterns.append({
            "name": "Morning Star",
            "type": "BULLISH",
            "category": "CANDLESTICK",
            "detail": "3-candle bullish reversal formation",
        })

    # 7. Evening Star (3-candle Bearish Reversal)
    if (
        cl2 > o2 and (body2 / rng2 > 0.4)
        and (body1 / rng1 < 0.3)
        and cl0 < o0 and cl0 < (o2 + cl2) / 2
    ):
        patterns.append({
            "name": "Evening Star",
            "type": "BEARISH",
            "category": "CANDLESTICK",
            "detail": "3-candle bearish reversal formation",
        })

    return patterns


def _detect_chart_patterns(df: pd.DataFrame, lookback: int = 50) -> tuple[list[dict], float, float]:
    """
    Detect chart structure patterns:
    - Support & Resistance levels + Breakouts/Breakdowns
    - Double Top (M) & Double Bottom (W)
    - Converging Triangle Breakout
    """
    patterns = []
    if len(df) < 20:
        last_close = float(df["close"].iloc[-1]) if not df.empty else 0.0
        return patterns, last_close, last_close

    window = df.tail(min(lookback, len(df)))
    highs = window["high"].values
    lows = window["low"].values
    closes = window["close"].values

    # Exclude the very last candle when computing prior S/R so breakouts can be detected
    prior_highs = highs[:-1]
    prior_lows = lows[:-1]
    resistance = float(np.percentile(prior_highs, 95))
    support = float(np.percentile(prior_lows, 5))

    current_close = float(closes[-1])
    prev_close = float(closes[-2])

    # 1. Resistance Breakout / Support Breakdown
    if prev_close <= resistance and current_close > resistance * 1.002:
        patterns.append({
            "name": "Resistance Breakout",
            "type": "BULLISH",
            "category": "CHART",
            "detail": f"Price broke above resistance ${resistance:,.2f}",
        })
    elif prev_close >= support and current_close < support * 0.998:
        patterns.append({
            "name": "Support Breakdown",
            "type": "BEARISH",
            "category": "CHART",
            "detail": f"Price broke below support ${support:,.2f}",
        })

    # 2. Double Bottom (W) & Double Top (M) via local pivots
    pivot_lows = []
    pivot_highs = []
    for i in range(2, len(window) - 2):
        if lows[i] <= lows[i - 1] and lows[i] <= lows[i - 2] and lows[i] <= lows[i + 1] and lows[i] <= lows[i + 2]:
            pivot_lows.append((i, float(lows[i])))
        if highs[i] >= highs[i - 1] and highs[i] >= highs[i - 2] and highs[i] >= highs[i + 1] and highs[i] >= highs[i + 2]:
            pivot_highs.append((i, float(highs[i])))

    if len(pivot_lows) >= 2:
        (i1, p1), (i2, p2) = pivot_lows[-2], pivot_lows[-1]
        if (i2 - i1) >= 4 and abs(p1 - p2) / max(p1, 1e-9) <= 0.015:
            neckline = float(np.max(highs[i1:i2 + 1]))
            if current_close >= neckline * 0.995:
                patterns.append({
                    "name": "Double Bottom (W)",
                    "type": "BULLISH",
                    "category": "CHART",
                    "detail": f"Twin lows near ${p2:,.2f}, neckline ${neckline:,.2f}",
                })

    if len(pivot_highs) >= 2:
        (i1, p1), (i2, p2) = pivot_highs[-2], pivot_highs[-1]
        if (i2 - i1) >= 4 and abs(p1 - p2) / max(p1, 1e-9) <= 0.015:
            neckline = float(np.min(lows[i1:i2 + 1]))
            if current_close <= neckline * 1.005:
                patterns.append({
                    "name": "Double Top (M)",
                    "type": "BEARISH",
                    "category": "CHART",
                    "detail": f"Twin highs near ${p2:,.2f}, neckline ${neckline:,.2f}",
                })

    # 3. Triangle Compression / Breakout (falling highs + rising lows)
    if len(pivot_highs) >= 2 and len(pivot_lows) >= 2:
        h_falling = pivot_highs[-1][1] < pivot_highs[-2][1]
        l_rising = pivot_lows[-1][1] > pivot_lows[-2][1]
        if h_falling and l_rising:
            if current_close > pivot_highs[-1][1]:
                patterns.append({
                    "name": "Triangle Bullish Breakout",
                    "type": "BULLISH",
                    "category": "CHART",
                    "detail": "Symmetrical triangle broke upward",
                })
            elif current_close < pivot_lows[-1][1]:
                patterns.append({
                    "name": "Triangle Bearish Breakdown",
                    "type": "BEARISH",
                    "category": "CHART",
                    "detail": "Symmetrical triangle broke downward",
                })

    return patterns, support, resistance


def detect_all_patterns(df: pd.DataFrame) -> dict:
    """
    Run all candlestick and chart pattern detectors and compute a 0.0–1.0 score.

    Returns:
        {
            "score": float (0.0 = strong bearish, 0.5 = neutral, 1.0 = strong bullish),
            "patterns": list[dict],
            "support": float,
            "resistance": float,
            "summary": str,
        }
    """
    if df.empty or len(df) < 5:
        return {"score": 0.5, "patterns": [], "support": 0.0, "resistance": 0.0, "summary": "No patterns"}

    candle_patterns = _detect_candlestick_patterns(df)
    chart_patterns, support, resistance = _detect_chart_patterns(df)
    all_patterns = chart_patterns + candle_patterns

    # Compute normalized score (0.5 neutral baseline)
    score = 0.5
    for p in all_patterns:
        weight = 0.22 if p["category"] == "CHART" else 0.14
        if p["type"] == "BULLISH":
            score += weight
        elif p["type"] == "BEARISH":
            score -= weight

    score = max(0.0, min(1.0, round(score, 4)))

    if all_patterns:
        names = [f"{p['name']} ({p['type']})" for p in all_patterns]
        summary = "Patterns: " + ", ".join(names)
    else:
        summary = f"Patterns: None (S: ${support:,.2f} / R: ${resistance:,.2f})"

    return {
        "score": score,
        "patterns": all_patterns,
        "support": round(support, 2),
        "resistance": round(resistance, 2),
        "summary": summary,
    }
