"""
Binance Trading Bot — Main Entry Point
========================================
Runs the enhanced trading loop:
  • Real-time fast SL/TP & Moon Ladder monitoring (every 10s)
  • Multi-Coin Scanner across configured TRADING_PAIRS
  • Multi-Timeframe (MTF) Trend Filter (4h EMA 200)
  • ATR-based Dynamic Stop Loss + State Persistence
  • AI Trade Analyst (Gemini + Price Action + Fear & Greed Sentiment)
  • Telegram & Discord Real-Time Alerts

Press Ctrl+C to stop gracefully.
"""

import sys
import time
from datetime import datetime, timezone

import pandas as pd
import config
from core.data_engine import BinanceDataEngine
from core.indicators import calculate_all_indicators, calculate_trend_ema
from core.strategy import ConfluenceStrategy, SignalType
from core.risk_manager import RiskManager
from core.order_executor import OrderExecutor
from core.llm_analyst import get_analyst
from core.notifier import get_notifier
from core.utils import get_logger, print_banner, format_price, format_pct

logger = get_logger("Main")

# Timeframe to seconds mapping
INTERVAL_SECONDS = {
    "1m": 60, "3m": 180, "5m": 300, "15m": 900,
    "30m": 1800, "1h": 3600, "2h": 7200, "4h": 14400,
    "6h": 21600, "8h": 28800, "12h": 43200, "1d": 86400,
}


def get_mtf_trend(data_engine: BinanceDataEngine, symbol: str) -> str:
    """Determine higher-timeframe trend direction using EMA 200."""
    if not getattr(config, "MTF_ENABLED", False):
        return "NEUTRAL"
    try:
        mtf_df = data_engine.get_klines(
            symbol=symbol,
            interval=config.MTF_TIMEFRAME,
            limit=max(config.MTF_EMA_PERIOD + 10, 210),
        )
        if mtf_df.empty or len(mtf_df) < 20:
            return "NEUTRAL"
        trend_ema = calculate_trend_ema(mtf_df, period=config.MTF_EMA_PERIOD)
        if trend_ema is None or trend_ema.isna().iloc[-1]:
            return "NEUTRAL"
        last_close = float(mtf_df["close"].iloc[-1])
        last_ema = float(trend_ema.iloc[-1])
        return "BULLISH" if last_close >= last_ema else "BEARISH"
    except Exception as e:
        logger.debug("⚠ MTF trend fetch failed for %s: %s", symbol, e)
        return "NEUTRAL"


def check_open_position_realtime(
    data_engine: BinanceDataEngine,
    risk_manager: RiskManager,
    executor: OrderExecutor,
    notifier,
    balance: float,
) -> float:
    """Check open position SL / Moon Ladder using live ticker price."""
    pos = risk_manager.state.open_position
    if not pos:
        return balance

    pos_symbol = pos.get("symbol", config.TRADING_PAIR)
    live_price = data_engine.get_current_price(pos_symbol)
    if live_price <= 0:
        return balance

    sl_tp_hit = risk_manager.check_stop_loss_take_profit(live_price)
    if sl_tp_hit == "TP_STAGE_UP":
        stage = risk_manager.state.open_position.get("current_stage", 0)
        new_sl = risk_manager.state.open_position.get("stop_loss", 0.0)
        notifier.send(
            f"Moon Ladder Stage {stage} Hit ({pos_symbol})",
            f"Price: {format_price(live_price)}\nNew Stop Loss locked at: {format_price(new_sl)}",
            level="PROFIT",
        )
    elif sl_tp_hit:
        logger.info("⚡ %s triggered on %s @ %s — closing position",
                    sl_tp_hit, pos_symbol, format_price(live_price))
        close_side = "SELL" if pos["side"] == "BUY" else "BUY"
        executor.place_close_order(close_side, pos["quantity"], symbol=pos_symbol)
        result = risk_manager.close_position(live_price)

        if result:
            logger.info(
                "📊 Trade result (%s): %s P&L | %s (%s)",
                pos_symbol,
                format_pct(result["pnl_pct"]),
                format_price(result["pnl_usdt"]),
                sl_tp_hit,
            )
            notifier.send(
                f"Position Closed ({pos_symbol} — {sl_tp_hit})",
                f"Side: {result['side']}\nEntry: {format_price(result['entry_price'])} → Exit: {format_price(result['exit_price'])}\n"
                f"P&L: {format_pct(result['pnl_pct'])} ({format_price(result['pnl_usdt'])})",
                level="PROFIT" if result["pnl_usdt"] >= 0 else "LOSS",
            )

            if data_engine.authenticated:
                balance = data_engine.get_account_balance()
            else:
                balance += result.get("pnl_usdt", 0)

    return balance


def run_bot():
    """Main trading bot loop."""

    print_banner()

    # ── Initialize components ────────────────
    logger.info("🔧 Initializing trading bot components...")

    data_engine = BinanceDataEngine()
    strategy = ConfluenceStrategy()
    risk_manager = RiskManager()
    executor = OrderExecutor(data_engine)
    notifier = get_notifier()

    pairs = getattr(config, "TRADING_PAIRS", [config.TRADING_PAIR])

    if config.DRY_RUN:
        logger.info("🛡️ DRY RUN MODE ENABLED — No real trades will be placed.")
        data_engine.authenticated = False  # Force simulation mode

    # Check API connectivity
    if not data_engine.ping():
        logger.error("❌ Cannot reach Binance API. Check your internet connection.")
        sys.exit(1)

    logger.info("✅ All systems online | Scanning pairs: %s", ", ".join(pairs))

    # Get initial balance
    try:
        if data_engine.authenticated:
            balance = data_engine.get_account_balance()
            logger.info("💰 Starting balance: %s %s", format_price(balance), config.QUOTE_ASSET)
        else:
            balance = 1000.0  # Simulated paper balance
            logger.info("💰 Simulated balance: %s (DRY RUN / no API key)", format_price(balance))
    except Exception:
        balance = 1000.0
        logger.warning("💰 Could not fetch real balance. Using simulated $1,000.00 USDT")

    notifier.send(
        "Trading Bot Started",
        f"Mode: {'DRY RUN' if config.DRY_RUN else ('TESTNET' if config.USE_TESTNET else 'LIVE')}\n"
        f"Pairs: {', '.join(pairs)}\nTimeframe: {config.TIMEFRAME} (MTF: {config.MTF_TIMEFRAME})\n"
        f"Balance: {format_price(balance)}",
        level="INFO",
    )

    interval_seconds = INTERVAL_SECONDS.get(config.TIMEFRAME, 3600)
    fast_check_seconds = getattr(config, "SL_TP_CHECK_INTERVAL_SECONDS", 10)
    logger.info("⏱ Analysis interval: %s (%ds) | Fast SL/TP check: %ds",
                config.TIMEFRAME, interval_seconds, fast_check_seconds)

    # Track last analyzed candle per symbol
    last_candle_times: dict = {}
    cycle_count = 0

    # ── Main loop ────────────────────────────
    logger.info("🚀 Bot is now running. Press Ctrl+C to stop.\n")

    try:
        while True:
            # ── Step 1: Fast Real-Time SL/TP & Moon Ladder Check ────
            if risk_manager.state.open_position:
                try:
                    balance = check_open_position_realtime(
                        data_engine, risk_manager, executor, notifier, balance
                    )
                except Exception as e:
                    logger.warning("⚠ Fast SL/TP check error: %s", e)

            # ── Step 2: Multi-Coin Candle Analysis (when ready for new trades) ────
            if not risk_manager.state.open_position:
                candidates = []

                for symbol in pairs:
                    try:
                        df = data_engine.get_klines(symbol=symbol)
                        if df.empty:
                            continue
                    except Exception as e:
                        logger.error("📡 Network Error (%s): %s", symbol, e)
                        continue

                    current_candle_time = df.index[-1]
                    if last_candle_times.get(symbol) == current_candle_time:
                        continue  # Already analyzed this candle for this pair

                    last_candle_times[symbol] = current_candle_time
                    current_price = float(df["close"].iloc[-1])

                    df = calculate_all_indicators(df)
                    mtf_trend = get_mtf_trend(data_engine, symbol)
                    signal = strategy.evaluate(df, mtf_trend=mtf_trend)

                    logger.info(
                        "🔍 [%s] Price: %s | Score: %.4f | MTF(%s): %s | Signal: %s",
                        symbol, format_price(current_price), signal.score,
                        config.MTF_TIMEFRAME, mtf_trend, signal.type.value,
                    )

                    if signal.type in (SignalType.BUY, SignalType.SELL):
                        strength = abs(signal.score - 0.5)
                        candidates.append((strength, symbol, current_price, df, mtf_trend, signal))

                # Pick the strongest signal across all scanned pairs
                if candidates:
                    cycle_count += 1
                    candidates.sort(key=lambda x: x[0], reverse=True)
                    _, best_symbol, current_price, df, mtf_trend, signal = candidates[0]
                    side = signal.type.value
                    atr_val = float(df["ATR"].iloc[-1]) if "ATR" in df.columns and pd.notna(df["ATR"].iloc[-1]) else None

                    approved, order_params, reason = risk_manager.validate_trade(
                        side=side,
                        current_price=current_price,
                        available_balance=balance,
                        signal_score=signal.score,
                        symbol=best_symbol,
                        atr=atr_val,
                    )

                    if approved and order_params:
                        analyst = get_analyst()
                        ai_verdict = analyst.analyze_trade(
                            symbol=best_symbol,
                            side=side,
                            current_price=current_price,
                            df=df,
                            technical_reasons=signal.reasons,
                            confluence_score=signal.score,
                            mtf_trend=mtf_trend,
                        )

                        if ai_verdict.get("action") == "HOLD" or ai_verdict.get("confidence", 1.0) < config.LLM_ANALYST_THRESHOLD:
                            logger.warning(
                                "🚫 Trade VETOED by AI Analyst (%s): %s (Confidence: %.2f)",
                                best_symbol, ai_verdict.get("reasoning"), ai_verdict.get("confidence", 0),
                            )
                            approved = False
                        else:
                            logger.info("🧠 AI Analyst CONFIRMED (%s): %s", best_symbol, ai_verdict.get("reasoning"))

                    if approved and order_params:
                        logger.info("🎯 Executing %s trade on %s (score: %.2f)", side, best_symbol, signal.score)
                        response = executor.place_market_order(order_params)

                        if response:
                            risk_manager.register_open_position(order_params)
                            logger.info("✅ Trade executed successfully!")
                            notifier.send(
                                f"New {side} Trade Opened ({best_symbol})",
                                f"Entry: {format_price(order_params.entry_price)}\n"
                                f"Stop Loss: {format_price(order_params.stop_loss)}\n"
                                f"TP1: {format_price(order_params.tp_ladder[0])}\n"
                                f"Score: {signal.score:.2f} | MTF: {mtf_trend}",
                                level=side,
                            )
                        else:
                            logger.error("❌ Order execution failed for %s", best_symbol)
                    elif not approved:
                        logger.info("🚫 Trade skipped (%s): %s", best_symbol, reason)

            # ── Step 3: Daily reset check ────
            now = datetime.now(timezone.utc)
            if now.hour == 0 and now.minute == 0 and now.second < fast_check_seconds * 2:
                risk_manager.reset_daily()

            # ── Step 4: Fast sleep (keeps SL/TP responsive) ────
            time.sleep(fast_check_seconds)

    except KeyboardInterrupt:
        logger.info("\n🛑 Bot stopped by user (Ctrl+C)")
        logger.info("📊 Final balance: %s", format_price(balance))
        risk_status = risk_manager.get_status()
        logger.info("📊 Today's P&L: %s over %d trades",
                    format_price(risk_status["daily_pnl"]),
                    risk_status["daily_trades"])
        logger.info("👋 Goodbye!")

    except Exception as e:
        logger.critical("💥 Unexpected error: %s", e, exc_info=True)
        notifier.send("Bot Critical Error", str(e), level="ERROR")
        raise


if __name__ == "__main__":
    run_bot()
