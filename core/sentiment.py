"""
Binance Trading Bot — Market Sentiment
======================================
Fetches the live Crypto Fear & Greed Index from alternative.me
with in-memory caching to enrich AI Analyst decisions and the dashboard.
"""

import json
import time
import urllib.request

import config
from core.utils import get_logger

logger = get_logger("Sentiment")

_CACHE = {"data": None, "fetched_at": 0.0}
_CACHE_TTL_SECONDS = 1800  # 30 minutes


def get_fear_and_greed() -> dict:
    """
    Fetch the latest Crypto Fear & Greed Index.

    Returns:
        dict with keys: value (int), classification (str), available (bool)
    """
    if not getattr(config, "FEAR_GREED_ENABLED", True):
        return {"value": 50, "classification": "Disabled", "available": False}

    now = time.time()
    if _CACHE["data"] and (now - _CACHE["fetched_at"]) < _CACHE_TTL_SECONDS:
        return _CACHE["data"]

    url = "https://api.alternative.me/fng/?limit=1"
    req = urllib.request.Request(url, headers={"User-Agent": "Binance-AI-Trading-Bot/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            entry = payload["data"][0]
            result = {
                "value": int(entry["value"]),
                "classification": str(entry["value_classification"]),
                "available": True,
            }
            _CACHE["data"] = result
            _CACHE["fetched_at"] = now
            return result
    except Exception as e:
        logger.debug("⚠ Could not fetch Fear & Greed Index: %s", e)
        return {"value": 50, "classification": "Neutral (Unavailable)", "available": False}
