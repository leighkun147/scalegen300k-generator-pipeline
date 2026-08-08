"""
explanation_text_parser.py
───────────────────────────
Parse delimited LLM explanation-rewrite responses and validate quality gates
(structure, LaTeX balance, length sanity, option grounding).
"""

from __future__ import annotations

import re
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("generator_pipeline")

OPTION_LETTERS = ("A", "B", "C", "D", "E", "F")

_STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are",
    "be", "by", "with", "as", "at", "from", "that", "this", "it", "its", "all",
    "not", "no", "which", "who", "whom", "whose", "than", "then", "into", "over",
}


def parse_explanation_response(raw_text: str) -> Dict[int, str]:
    """
    Parse === EXPLANATIONS === / ---ITEM--- delimited text into {index: markdown}.
    """
    results: Dict[int, str] = {}
    clean = (raw_text or "").strip()
    if "=== EXPLANATIONS ===" in clean:
        clean = clean.split("=== EXPLANATIONS ===", 1)[1]

    blocks = clean.split("---ITEM---")
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        index: Optional[int] = None
        exp_lines: List[str] = []
        reading_exp = False

        for line in block.split("\n"):
            stripped = line.strip()
            if stripped.startswith("INDEX:"):
                reading_exp = False
                val = stripped.split(":", 1)[1].strip()
                try:
                    index = int(val)
                except ValueError:
                    index = None
            elif stripped.startswith("EXPLANATION:"):
                reading_exp = True
                first = stripped.split(":", 1)[1]
                # Preserve leading newline semantics: content may start on same line
                if first.strip():
                    exp_lines.append(first.lstrip())
                elif first.startswith(" "):
                    exp_lines.append(first[1:] if first.startswith(" ") else first)
            elif reading_exp:
                exp_lines.append(line)

        if index is None:
            continue
        explanation = "\n".join(exp_lines).strip()
        if explanation:
            results[index] = explanation

    return results


def _significant_words(text: str, limit: int = 6) -> List[str]:
    """Extract first N significant words from option text (ignore latex/punct)."""
    cleaned = re.sub(r"\$[^$]*\$", " ", text or "")
    cleaned = re.sub(r"[^\w\s]", " ", cleaned, flags=re.UNICODE)
    words = []
    for w in cleaned.split():
        wl = w.lower()
        if len(wl) < 2 or wl in _STOPWORDS:
            continue
        words.append(wl)
        if len(words) >= limit:
            break
    return words


def _count_distractor_bullets(explanation: str) -> int:
    """Count markdown bullets under the 'Why the other options are wrong' section."""
    # Slice from that heading to next ##/### Key idea or end
    m = re.search(
        r"##\s+Why the other options are wrong\s*\n([\s\S]*?)(?=\n###\s+Key idea|\n##\s+|\Z)",
        explanation,
        flags=re.IGNORECASE,
    )
    if not m:
        # Fallback: count all leading "- **" bullets in the whole explanation
        return len(re.findall(r"(?m)^\s*[-*]\s+\*\*", explanation))
    section = m.group(1)
    return len(re.findall(r"(?m)^\s*[-*]\s+", section))


def _latex_balanced(text: str) -> bool:
    """Even number of `$` overall, and even number of `$$` pairs."""
    # Count $$ first by removing them, then count remaining $
    double_count = len(re.findall(r"\$\$", text))
    if double_count % 2 != 0:
        return False
    without_doubles = re.sub(r"\$\$", "", text)
    return without_doubles.count("$") % 2 == 0


def validate_explanation(
    explanation: str,
    source_item: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """
    Validate one rewritten explanation against quality gates.
    Returns (ok, list_of_failure_reasons).
    """
    reasons: List[str] = []
    exp = explanation or ""
    options = source_item.get("options") or []
    old = str(source_item.get("explanation") or "")
    n_opts = len(options)
    expected_bullets = max(0, n_opts - 1)

    if not exp.strip():
        return False, ["empty explanation"]

    if not re.search(r"(?m)^##\s+Correct Answer\s*$", exp):
        reasons.append("missing '## Correct Answer' heading")
    if not re.search(r"(?mi)^##\s+Why the other options are wrong\s*$", exp):
        reasons.append("missing '## Why the other options are wrong' heading")
    if not re.search(r"(?mi)^###\s+Why this is correct\s*$", exp):
        reasons.append("missing '### Why this is correct' heading")
    if not re.search(r"(?mi)^###\s+Key idea\s*$", exp):
        reasons.append("missing '### Key idea' heading")

    bullets = _count_distractor_bullets(exp)
    if n_opts >= 2 and bullets != expected_bullets:
        reasons.append(f"bullet count {bullets} != expected {expected_bullets}")

    if not _latex_balanced(exp):
        reasons.append("unbalanced LaTeX $ delimiters")

    old_len = len(old.strip())
    new_len = len(exp.strip())
    if old_len > 40:
        if new_len < int(old_len * 0.8):
            reasons.append(f"too short ({new_len} < 0.8*{old_len})")
        if new_len > int(old_len * 6) and new_len > 2500:
            reasons.append(f"too long ({new_len} > 6*{old_len})")

    # Grounding: each option's significant words should appear somewhere in the explanation
    exp_lower = exp.lower()
    for i, opt in enumerate(options):
        words = _significant_words(str(opt), limit=6)
        if not words:
            continue
        # Require at least half of the significant words (min 2, or all if fewer)
        need = max(1, min(2, len(words))) if len(words) <= 2 else max(2, (len(words) + 1) // 2)
        hits = sum(1 for w in words if w in exp_lower)
        if hits < need:
            letter = OPTION_LETTERS[i] if i < len(OPTION_LETTERS) else str(i)
            reasons.append(f"option {letter} poorly grounded ({hits}/{len(words)} words)")

    return (len(reasons) == 0), reasons


def is_already_structured(explanation: str) -> bool:
    """True if explanation already has the canonical Correct Answer heading."""
    return bool(re.search(r"(?m)^##\s+Correct Answer\s*$", explanation or ""))
