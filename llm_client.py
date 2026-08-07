"""
llm_client.py
─────────────
Shared DeepSeek LLM client for Stage 2 MCQ Generator Pipeline.

PROVIDER
────────
We call the official DeepSeek API directly (https://api.deepseek.com).
Model: deepseek-chat (DeepSeek V3).

KV PREFIX CACHING
─────────────────
DeepSeek natively supports prefix (KV) caching on its API.
For cache hits to occur, leading prompt tokens must be byte-for-byte identical.
We ensure this by:
  1. Serialising prompt with compact separators (no whitespace drift: separators=(',', ':')).
  2. Placing static dicts [0..2] (~19,000 tokens) at top and dynamic batch dict [3] at bottom.

DeepSeek reports cache stats in the usage object:
    prompt_cache_hit_tokens  — tokens served from KV cache
    prompt_cache_miss_tokens — tokens computed fresh
"""

import json
import os
import re
import logging
import time

from openai import OpenAI
from dotenv import load_dotenv

# Load .env file
_ROOT_ENV = os.path.join(os.path.dirname(__file__), ".env")
_PIPELINE_ENV = os.path.join(os.path.dirname(__file__), "generator_pipeline", ".env")

load_dotenv(_ROOT_ENV, override=True)
if os.path.exists(_PIPELINE_ENV):
    load_dotenv(_PIPELINE_ENV, override=True)

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL    = "deepseek-chat"  # DeepSeek V3

logger = logging.getLogger("generator_pipeline")


def _get_client(api_key: str = None) -> OpenAI:
    """Build OpenAI-compatible client pointed at DeepSeek API."""
    key = api_key or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        # Fallback to key aliases
        key = (
            os.getenv("DEEPSEEK_API_KEY_one")
            or os.getenv("DEEPSEEK_API_KEY_two")
            or os.getenv("DEEPSEEK_API_KEY_thee")
            or os.getenv("DEEPSEEK_API_KEY_three")
        )
    if not key:
        raise EnvironmentError(
            "DEEPSEEK_API_KEY is missing. "
            "Add DEEPSEEK_API_KEY=<key> to .env"
        )
    return OpenAI(
        api_key=key,
        base_url=DEEPSEEK_BASE_URL,
    )


def _strip_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` markdown fences if present."""
    text = text.strip()
    match = re.match(r"^```(?:json)?\s*([\s\S]*?)```\s*$", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def _log_cache_stats(agent_name: str, usage) -> float:
    """
    Log prefix cache hit/miss stats from response usage object.
    Returns cache_hit_pct float.
    """
    if usage is None:
        return 0.0

    total_prompt = getattr(usage, "prompt_tokens", None)
    completion   = getattr(usage, "completion_tokens", None)
    cost         = getattr(usage, "cost", None)

    hit  = getattr(usage, "prompt_cache_hit_tokens", None)
    miss = getattr(usage, "prompt_cache_miss_tokens", None)

    if hit is None:
        logger.info(f"[{agent_name}] ⚠ Cache stats missing in usage object (prompt_tokens={total_prompt})")
        return 0.0

    hit  = hit or 0
    miss = miss if miss is not None else ((total_prompt or 0) - hit)
    miss = miss or 0
    total_input = hit + miss
    cache_pct = (hit / total_input * 100) if total_input > 0 else 0.0

    if cache_pct >= 90:
        grade = "🟢 EXCELLENT"
    elif cache_pct >= 70:
        grade = "🟡 GOOD"
    elif cache_pct >= 40:
        grade = "🟠 PARTIAL"
    else:
        grade = "🔴 COLD (first request)"

    cost_str = f" | COST: ${cost:.6f}" if cost is not None else ""
    logger.info(
        f"[{agent_name}] 📦 PREFIX CACHE — "
        f"HIT: {hit:,} tk | MISS: {miss:,} tk | "
        f"RATIO: {cache_pct:.1f}% | {grade}{cost_str}"
    )

    # Trigger Telegram Alert if Cache Miss exceeds 40.0% on a warm request (Hit < 60.0%)
    miss_pct = 100.0 - cache_pct
    if hit > 0 and miss_pct > 40.0:
        try:
            from generator_pipeline.telegram_notifier import notify_cache_miss_warning
            notify_cache_miss_warning(tier_label=agent_name, cache_hit_pct=cache_pct, cache_miss_pct=miss_pct)
            logger.warning(f"[{agent_name}] 📱 Telegram Warning Sent: Cache Miss is {miss_pct:.2f}% (> 40.0% limit)")
        except Exception as e:
            logger.warning(f"Failed to send Telegram cache warning: {e}")

    return cache_pct


def call_llm(prompt: list, agent_name: str, session_id: str = None, max_retries: int = 2, api_key: str = None) -> object:
    """
    Send 4-dict prompt to DeepSeek V3.
    """
    client = _get_client(api_key=api_key)

    # Compact JSON serialization: separators=(',', ':') eliminates space drift
    user_message = json.dumps(prompt, ensure_ascii=False, separators=(',', ':'))

    logger.info(
        f"[{agent_name}] → DeepSeek API ({DEEPSEEK_MODEL}) | "
        f"Prompt size: {len(user_message):,} chars"
    )

    # Debug request log
    req_log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requests_log.txt")
    try:
        from datetime import datetime
        with open(req_log_path, "a", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write(
                f"AGENT: {agent_name} | "
                f"TIMESTAMP: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
                f"PROMPT SIZE: {len(user_message):,} chars\n"
            )
            f.write("=" * 80 + "\n")
            f.write(user_message + "\n\n")
    except Exception as e:
        logger.error(f"[{agent_name}] Failed to write to requests_log.txt: {e}")

    last_error = None
    attempts = max(1, max_retries + 1)

    for attempt in range(1, attempts + 1):
        try:
            response = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict JSON-only output machine. "
                            "You MUST respond with valid JSON matching the exact schema requested. "
                            "No markdown fences, no prose, no commentary."
                        ),
                    },
                    {
                        "role": "user",
                        "content": user_message,
                    },
                ],
                temperature=0.2,
                max_tokens=8192,
            )

            _log_cache_stats(agent_name, response.usage)

            raw = response.choices[0].message.content
            cleaned = _strip_fences(raw)

            parsed = json.loads(cleaned)
            logger.info(f"[{agent_name}] ✓ JSON response parsed successfully.")
            return parsed

        except json.JSONDecodeError as e:
            last_error = ValueError(f"[{agent_name}] Could not parse LLM response as JSON: {e}")
            logger.error(f"[{agent_name}] ✗ JSON parse failed (attempt {attempt}/{attempts}): {e}")
        except Exception as e:
            last_error = e
            logger.error(f"[{agent_name}] ✗ API call failed (attempt {attempt}/{attempts}): {e}")

        if attempt < attempts:
            backoff = 1.5 * attempt
            logger.info(f"[{agent_name}] Retrying in {backoff:.1f}s...")
            time.sleep(backoff)

    raise last_error
