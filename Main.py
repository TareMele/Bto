"""
Telegram indicator-alert bot (crypto, Binance public candles, no API key needed).

Features:
  * RSI (14) 30/70 crossings
  * EMA (9/21) crossovers
  * MACD (12/26/9) signal-line crossovers
  * Bollinger Bands (20, 2.0) upper/lower band breakouts
  * Persistent per-(symbol, signal) cooldowns to prevent noisy repeat alerts

Setup:
    pip install "python-telegram-bot[job-queue]>=20" httpx
    export TELEGRAM_BOT_TOKEN=123:abc        # from @BotFather
    python bot.py
"""

import asyncio
import json
import logging
import math
import os
import time
from pathlib import Path

import httpx
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

KLINES_URL = "https://api.binance.com/api/v3/klines"
CANDLE_INTERVAL = os.getenv("CANDLE_INTERVAL", "5m")
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "20"))
COOLDOWN_MINUTES = int(os.getenv("COOLDOWN_MINUTES", "60"))
STATE_FILE = Path(os.getenv("STATE_FILE", "subs.json"))
COOLDOWN_FILE = Path(os.getenv("COOLDOWN_FILE", "cooldowns.json"))
MAX_CONCURRENT_REQUESTS = int(os.getenv("MAX_CONCURRENT_REQUESTS", "10"))

DISCLAIMER = (
    "ℹ️ Automated indicator alert (RSI / EMA / MACD / BB). Not a prediction, "
    "not financial advice. Past patterns don't guarantee future results."
)

log = logging.getLogger("alertbot")


# ---------- indicators ----------
def ema(values: list[float], period: int) -> list[float]:
    """Exponential Moving Average seeded with SMA of the first `period` values."""
    if not values:
        return []
    k = 2 / (period + 1)
    if len(values) < period:
        out = [values[0]]
        for v in values[1:]:
            out.append(v * k + out[-1] * (1 - k))
        return out

    seed = sum(values[:period]) / period
    out = [seed]
    for v in values[period:]:
        out.append(v * k + out[-1] * (1 - k))
    return out


def rsi(closes: list[float], period: int = 14) -> list[float]:
    """Wilder's RSI. Returns a list aligned to the END of closes (length len(closes) - period)."""
    if len(closes) <= period:
        return []
    gains, losses = [], []
    for a, b in zip(closes, closes[1:]):
        d = b - a
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))

    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period

    def to_rsi(g: float, l: float) -> float:
        if g == 0 and l == 0:
            return 50.0
        if l == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + g / l)

    out = [to_rsi(avg_g, avg_l)]
    for g, l in zip(gains[period:], losses[period:]):
        avg_g = (avg_g * (period - 1) + g) / period
        avg_l = (avg_l * (period - 1) + l) / period
        out.append(to_rsi(avg_g, avg_l))
    return out


def macd(
    closes: list[float], fast: int = 12, slow: int = 26, signal_period: int = 9
) -> tuple[list[float], list[float]]:
    """Return (macd_line, signal_line) aligned to the END of closes."""
    if len(closes) < slow + signal_period:
        return [], []
    fast_ema = ema(closes, fast)
    slow_ema = ema(closes, slow)
    # Align fast_ema (length N - fast + 1) to slow_ema (length N - slow + 1)
    offset = slow - fast
    macd_line = [f - s for f, s in zip(fast_ema[offset:], slow_ema)]
    signal_line = ema(macd_line, signal_period)
    # Align macd_line to signal_line
    macd_aligned = macd_line[signal_period - 1 :]
    return macd_aligned, signal_line


def bollinger_bands(
    closes: list[float], period: int = 20, num_std: float = 2.0
) -> tuple[float, float, float] | None:
    """Return (lower, middle, upper) for the latest candle, or None if insufficient data."""
    if len(closes) < period:
        return None
    window = closes[-period:]
    mid = sum(window) / period
    variance = sum((x - mid) ** 2 for x in window) / period
    std = math.sqrt(variance)
    return mid - num_std * std, mid, mid + num_std * std


def detect_signals(
    closes: list[float],
    rsi_period: int = 14,
    fast: int = 9,
    slow: int = 21,
    low: float = 30,
    high: float = 70,
) -> list[tuple[str, str]]:
    """
    Return list of (signal_key, human_readable_message) tuples for the latest closed candle.
    `signal_key` is used for cooldown deduplication.
    """
    found: list[tuple[str, str]] = []

    # 1. RSI 30 / 70 crossings
    r = rsi(closes, rsi_period)
    if len(r) >= 2:
        prev, now = r[-2], r[-1]
        if prev >= low > now:
            found.append(
                ("rsi_oversold", f"RSI({rsi_period}) fell below {low} (now {now:.1f})")
            )
        elif prev <= high < now:
            found.append(
                ("rsi_overbought", f"RSI({rsi_period}) rose above {high} (now {now:.1f})")
            )

    # 2. EMA 9 / 21 crossovers
    if len(closes) > slow + 1:
        f, s = ema(closes, fast), ema(closes, slow)
        if f[-2] <= s[-2] and f[-1] > s[-1]:
            found.append(("ema_bull", f"EMA{fast} crossed above EMA{slow}"))
        elif f[-2] >= s[-2] and f[-1] < s
