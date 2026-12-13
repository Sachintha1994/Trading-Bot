"""
Binance Trading Bot — AI Analyst
================================
Uses Google Gemini 1.5 Flash to provide natural language reasoning
and confidence scores for trade signals.
"""

import json
import sys
import os
from datetime import datetime, timezone
import google.generativeai as genai
import pandas as pd

# Add parent directory to path to allow direct execution
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import config
    from core.utils import get_logger
    from core.sentiment import get_fear_and_greed
    from core.patterns import detect_all_patterns
except ImportError:
    import config
    from utils import get_logger
    from sentiment import get_fear_and_greed
    from patterns import detect_all_patterns

logger = get_logger("AIAnalyst")

class AIAnalyst:
    """
    Interfaces with Gemini API to analyze technical data.
    """

    def __init__(self):
        self.enabled = config.LLM_ANALYST_ENABLED and bool(config.GEMINI_API_KEY)
        if self.enabled:
            try:
                genai.configure(api_key=config.GEMINI_API_KEY)
                
                # Auto-detect best available text-capable Gemini model
                excluded_keywords = ("tts", "audio", "image", "imagen", "veo", "embedding", "aqa", "robotics", "computer-use")
                available_models = [
                    m.name for m in genai.list_models()
                    if "generateContent" in m.supported_generation_methods
                    and not any(kw in m.name.lower() for kw in excluded_keywords)
                ]

                # Try to find a match or fallback
                target = f"models/{config.LLM_MODEL_NAME}"
                preferred = [
                    target,
                    "models/gemini-2.5-flash",
                    "models/gemini-2.5-pro",
                    "models/gemini-2.0-flash",
                    "models/gemini-1.5-flash",
                    "models/gemini-1.5-flash-latest",
                    "models/gemini-pro",
                ]
                self.model_name = next((m for m in preferred if m in available_models), None)
                if not self.model_name:
                    if available_models:
                        self.model_name = available_models[0]
                    else:
                        raise Exception("No text-capable generative models found in your account.")

                self.model = genai.GenerativeModel(self.model_name)
                logger.info("🧠 AI Analyst initialized using %s", self.model_name)
            except Exception as e:
                logger.error("❌ AI Analyst initialization failed: %s", e)
                self.enabled = False
        else:
            logger.warning("🧠 AI Analyst is DISABLED (Check config or API key)")

    def _save_verdict_history(self, symbol: str, side: str, price: float, score: float, verdict: dict):
        """Append AI verdict to JSON history file for dashboard display."""
        try:
            history_file = getattr(config, "AI_HISTORY_FILE", os.path.join(config.LOG_DIR, "ai_verdicts.json"))
            os.makedirs(os.path.dirname(history_file), exist_ok=True)
            history = []
            if os.path.exists(history_file):
                with open(history_file, "r", encoding="utf-8") as f:
                    history = json.load(f)
            history.append({
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "symbol": symbol,
                "proposed_side": side,
                "price": price,
                "confluence_score": round(score, 4),
                "ai_action": verdict.get("action", "HOLD"),
                "confidence": verdict.get("confidence", 0.0),
                "reasoning": verdict.get("reasoning", ""),
            })
            history = history[-100:]  # Keep latest 100 verdicts
            with open(history_file, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
        except Exception as e:
            logger.debug("⚠ Could not save AI verdict history: %s", e)

    def analyze_trade(
        self,
        symbol: str,
        side: str,
        current_price: float,
        df: pd.DataFrame,
        technical_reasons: list[str],
        confluence_score: float,
        mtf_trend: str = None,
    ) -> dict:
        """
        Send rich technical, price-action, MTF, and sentiment data to Gemini
        for a detailed AI assessment.
        """
        if not self.enabled:
            return {"confidence": 1.0, "reasoning": "AI Analyst disabled.", "action": side}

        latest = df.iloc[-1]

        # Build recent price action summary (last 10 candles)
        recent = df.tail(10)
        recent_closes = [round(float(c), 2) for c in recent["close"].tolist()] if "close" in recent.columns else []
        pct_change_10 = 0.0
        if len(recent_closes) >= 2 and recent_closes[0] > 0:
            pct_change_10 = ((recent_closes[-1] - recent_closes[0]) / recent_closes[0]) * 100

        # Market sentiment (Fear & Greed Index) & Chart/Candlestick Patterns
        sentiment = get_fear_and_greed()
        pattern_info = detect_all_patterns(df)

        def _fmt(val, fmt=".2f"):
            try:
                return format(float(val), fmt)
            except (TypeError, ValueError):
                return "N/A"

        # Prepare rich data for the prompt
        tech_data = {
            "Symbol": symbol,
            "Proposed Action": side,
            "Current Price": f"${current_price:,.2f}",
            "Confluence Score": f"{confluence_score:.4f}",
            "Higher Timeframe Trend": mtf_trend or "N/A",
            "Fear & Greed Index": f"{sentiment['value']} ({sentiment['classification']})",
            "Detected Patterns": [f"{p['name']} ({p['type']}): {p['detail']}" for p in pattern_info["patterns"]] or ["None"],
            "Support Level": f"${pattern_info['support']:,.2f}",
            "Resistance Level": f"${pattern_info['resistance']:,.2f}",
            "10-Candle Price Change": f"{pct_change_10:+.2f}%",
            "Recent Closes (last 10)": recent_closes,
            "RSI": _fmt(latest.get("rsi")),
            "MACD Histogram": _fmt(latest.get("MACD_histogram"), ".4f"),
            "Bollinger Band %": _fmt(latest.get("BB_pct")),
            "ATR (Volatility)": _fmt(latest.get("ATR")),
            "Technical Signals": technical_reasons,
        }

        prompt = f"""
        You are a senior institutional crypto trading analyst.
        Review the following technical indicators, recent price action, higher-timeframe trend,
        and market sentiment for {symbol}, and provide your final verdict on a {side} trade.

        MARKET & TECHNICAL DATA:
        {json.dumps(tech_data, indent=2)}

        TASKS:
        1. Evaluate the strength and risk/reward of this {side} signal.
        2. Consider whether recent price action, higher-timeframe trend, and sentiment support the trade.
        3. Provide a concise 2-3 sentence reasoning.
        4. Assign a confidence score between 0.0 and 1.0.
        5. Suggest a final 'action': BUY, SELL, or HOLD.

        Return ONLY a valid JSON object in this exact format:
        {{
            "action": "BUY/SELL/HOLD",
            "confidence": 0.85,
            "reasoning": "Your explanation here"
        }}
        """

        try:
            response = self.model.generate_content(prompt)
            # Handle possible markdown formatting in response
            text = response.text.strip().replace("```json", "").replace("```", "").strip()
            result = json.loads(text)

            logger.info("🧠 AI Verdict: %s (Confidence: %.2f)", result.get("action"), result.get("confidence", 0))
            logger.info("   Reasoning: %s", result.get("reasoning"))

            self._save_verdict_history(symbol, side, current_price, confluence_score, result)
            return result
        except Exception as e:
            logger.error("❌ AI Analyst failed: %s", e)
            return {"confidence": 0.5, "reasoning": f"AI Analysis failed: {str(e)}", "action": side}

def get_analyst():
    """Singleton pattern for the analyst."""
    if not hasattr(get_analyst, "_instance"):
        get_analyst._instance = AIAnalyst()
    return get_analyst._instance

if __name__ == "__main__":
    # Quick connectivity test
    from dotenv import load_dotenv
    load_dotenv()
    
    print("Testing AI Analyst Connectivity...")
    analyst = AIAnalyst()
    if analyst.enabled:
        # Mock data for testing
        mock_df = pd.DataFrame({"rsi": [35.0], "MACD_histogram": [0.001], "BB_pct": [0.1], "close": [65000.0]})
        mock_df.index = [pd.Timestamp.now()]
        
        result = analyst.analyze_trade(
            symbol=config.TRADING_PAIR,
            side="BUY",
            current_price=65000.0,
            df=mock_df,
            technical_reasons=["RSI is near oversold", "MACD crossing up"],
            confluence_score=0.68
        )
        print("\n--- AI RESPONSE ---")
        print(json.dumps(result, indent=2))
        print("-------------------\n")
        if "action" in result:
            print("SUCCESS: Gemini API is working correctly!")
    else:
        print("AI Analyst is disabled. Check your GEMINI_API_KEY in .env")
