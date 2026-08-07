"""
telegram_notifier.py
────────────────────
Telegram notification helper for Stage 2 MCQ Generator Pipeline.
Sends progress milestones and cache miss warnings.
"""

import os
import logging
import requests
from dotenv import load_dotenv

logger = logging.getLogger("generator_pipeline")

load_dotenv(override=True)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("telegram_bot_token")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID") or os.getenv("telegram_chat_id")


def send_telegram_message(message: str) -> bool:
    """Send text message to Telegram chat."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.debug("Telegram notification skipped (bot token or chat ID not set).")
        return False

    chat_ids = [c.strip() for c in TELEGRAM_CHAT_ID.split(",") if c.strip()]
    success = True

    for chat_id in chat_ids:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "Markdown",
        }
        try:
            res = requests.post(url, json=payload, timeout=10)
            if res.status_code != 200:
                logger.warning(f"Telegram API response error for chat {chat_id}: {res.text}")
                success = False
        except Exception as e:
            logger.warning(f"Failed to send Telegram message to {chat_id}: {e}")
            success = False

    return success


def notify_progress_milestone(tier_label: str, completed_count: int, total_count: int, elapsed_sec: float):
    """Send milestone update every N questions generated."""
    pct = (completed_count / total_count * 100) if total_count > 0 else 0.0
    items_per_min = (completed_count / (elapsed_sec / 60.0)) if elapsed_sec > 0 else 0.0

    msg = (
        f"🚀 *ScaleGen Stage 2 MCQ Generator*\n"
        f"📌 *Tier*: `{tier_label}`\n"
        f"📊 *Progress*: `{completed_count:,}/{total_count:,}` ({pct:.1f}%)\n"
        f"⚡ *Speed*: `{items_per_min:.1f} MCQs/min`\n"
        f"⏱ *Elapsed Time*: `{elapsed_sec/60:.1f} min`"
    )
    send_telegram_message(msg)


def notify_cache_miss_warning(tier_label: str, cache_hit_pct: float, cache_miss_pct: float):
    """Send warning alert if prefix cache miss rate exceeds 40.0% (Hit < 60%)."""
    msg = (
        f"⚠️ *KV CACHE MISS WARNING*\n"
        f"📌 *Tier*: `{tier_label}`\n"
        f"🔴 *Cache Miss*: `{cache_miss_pct:.2f}%` (> 40.0% limit!)\n"
        f"🟢 *Cache Hit*: `{cache_hit_pct:.2f}%` (Target >= 60.0%)\n"
        f"💡 Check prompt formatting or payload serialization."
    )
    send_telegram_message(msg)
