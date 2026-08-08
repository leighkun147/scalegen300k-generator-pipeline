"""
explanation_orchestrator.py
────────────────────────────
Stage-3 Explanation Markdown Rewrite Pipeline.
Rewrites plain-prose MCQ explanations into beautiful structured Markdown+LaTeX.
Writes sibling *_explained.json files (sources never modified).
KV-cache optimized: fixed system prompt + stable user prefix + variable items suffix.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from llm_client import call_llm_messages
from generator_pipeline.explanation_text_parser import (
    OPTION_LETTERS,
    is_already_structured,
    parse_explanation_response,
    validate_explanation,
)
from generator_pipeline.telegram_notifier import send_telegram_message

logger = logging.getLogger("generator_pipeline")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PIPELINE_DIR, "output")
PROMPT_PATH = os.path.join(PIPELINE_DIR, "prompt_explanation_rewrite.json")

# Stable user-message prefix — NEVER mutate at runtime (KV cache boundary).
USER_PREFIX = (
    "Rewrite explanations for the following MCQs into the canonical structured "
    "Markdown + LaTeX format specified in the system prompt.\n"
    "Preserve all facts from OLD_EXPLANATION. Ground every distractor bullet in "
    "the actual option text. Output strictly in the delimited === EXPLANATIONS === format.\n"
)

BATCH_SIZE = 16
MODEL_NAME = "deepseek-v4-flash"
THINKING = {"type": "disabled"}
TEMPERATURE = 0.2
MAX_REPAIR_ROUNDS = 2
QA_FINAL_REPAIR_ROUNDS = 1

GROUP_CONFIG = {
    "1": {
        "label": "Group 1 (Junior Science, Social & Citizenship)",
        "input_file": "second_run_group1_mcqs.json",
        "output_file": "second_run_group1_mcqs_explained.json",
        "state_file": "state_explanation_group1.json",
        "api_key_env_var": "DEEPSEEK_API_KEY_GROUP1",
    },
    "2": {
        "label": "Group 2 (History Grade 9-12)",
        "input_file": "second_run_group2_mcqs.json",
        "output_file": "second_run_group2_mcqs_explained.json",
        "state_file": "state_explanation_group2.json",
        "api_key_env_var": "DEEPSEEK_API_KEY_GROUP2",
    },
    "3": {
        "label": "Group 3 (Geography Grade 9-12)",
        "input_file": "second_run_group3_mcqs.json",
        "output_file": "second_run_group3_mcqs_explained.json",
        "state_file": "state_explanation_group3.json",
        "api_key_env_var": "DEEPSEEK_API_KEY_GROUP3",
    },
    "4": {
        "label": "Group 4 (Physics Grade 9-12)",
        "input_file": "second_run_group4_mcqs.json",
        "output_file": "second_run_group4_mcqs_explained.json",
        "state_file": "state_explanation_group4.json",
        "api_key_env_var": "DEEPSEEK_API_KEY_GROUP4",
    },
    "5": {
        "label": "Group 5 (Math Grade 7)",
        "input_file": "second_run_group5_mcqs.json",
        "output_file": "second_run_group5_mcqs_explained.json",
        "state_file": "state_explanation_group5.json",
        "api_key_env_var": "DEEPSEEK_API_KEY_GROUP5",
    },
    "6": {
        "label": "Group 6 (Math Grade 9-12)",
        "input_file": "second_run_group6_mcqs.json",
        "output_file": "second_run_group6_mcqs_explained.json",
        "state_file": "state_explanation_group6.json",
        "api_key_env_var": "DEEPSEEK_API_KEY_GROUP6",
    },
}


def _load_prompt_template() -> List[Dict[str, Any]]:
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _system_content(prompt_template: List[Dict[str, Any]]) -> str:
    for msg in prompt_template:
        if msg.get("role") == "system":
            return msg["content"]
    raise ValueError("prompt_explanation_rewrite.json missing system message")


def _load_state(group_key: str) -> Dict[str, Any]:
    cfg = GROUP_CONFIG[group_key]
    state_file = os.path.join(PIPELINE_DIR, cfg["state_file"])
    if os.path.exists(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load state {cfg['state_file']}: {e}")
    return {
        "item_index": 0,
        "total": 0,
        "updated": 0,
        "cache_hit_sum": 0.0,
        "cache_calls": 0,
        "total_cost": 0.0,
        "flagged": 0,
    }


def _save_state(group_key: str, state: Dict[str, Any]) -> None:
    cfg = GROUP_CONFIG[group_key]
    state_file = os.path.join(PIPELINE_DIR, cfg["state_file"])
    tmp = state_file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp, state_file)


def _atomic_write_json(path: str, data: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def resolve_group_api_key(group_key: str) -> str:
    cfg = GROUP_CONFIG[group_key]
    env_var = cfg["api_key_env_var"]
    val = os.getenv(env_var)
    if val and "YOUR_GROUP" not in val:
        logger.info(f"🔑 Using dedicated API Key for Group {group_key} ({env_var}).")
        return val
    fallback = os.getenv("DEEPSEEK_API_KEY") or os.getenv("DEEPSEEK_API_KEY_one")
    logger.info(f"🔑 Using master fallback API key for Group {group_key}.")
    return fallback


def _format_item_block(
    local_index: int,
    item: Dict[str, Any],
    repair_note: Optional[str] = None,
) -> str:
    options = item.get("options") or []
    lines = ["---ITEM---", f"INDEX: {local_index}", f"Q: {item.get('question', '')}"]
    for i, opt in enumerate(options):
        letter = OPTION_LETTERS[i] if i < len(OPTION_LETTERS) else str(i)
        lines.append(f"{letter}: {opt}")
    lines.append(f"ANSWER: {item.get('correct_answer_index', 0)}")
    lines.append(f"OLD_EXPLANATION: {item.get('explanation', '')}")
    if repair_note:
        lines.append(f"NOTE: {repair_note}")
    return "\n".join(lines)


def build_user_message(
    items: List[Dict[str, Any]],
    repair_notes: Optional[Dict[int, str]] = None,
) -> str:
    """Stable USER_PREFIX first (cacheable), then === ITEMS === variable suffix."""
    blocks = []
    for i, item in enumerate(items):
        note = (repair_notes or {}).get(i)
        blocks.append(_format_item_block(i, item, repair_note=note))
    return USER_PREFIX + "\n=== ITEMS ===\n" + "\n".join(blocks)


def _dynamic_max_tokens(batch_size: int) -> int:
    return batch_size * 900 + 1024


def _clone_without_qa(item: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(item)
    out.pop("_qa_flag", None)
    out.pop("_qa_reasons", None)
    return out


def _apply_explanation(
    source_item: Dict[str, Any],
    new_explanation: str,
    qa_flag: Optional[str] = None,
    qa_reasons: Optional[List[str]] = None,
) -> Dict[str, Any]:
    out = _clone_without_qa(source_item)
    out["explanation"] = new_explanation
    if qa_flag:
        out["_qa_flag"] = qa_flag
        out["_qa_reasons"] = qa_reasons or []
    return out


def _call_rewrite(
    system_content: str,
    items: List[Dict[str, Any]],
    agent_name: str,
    api_key: str,
    repair_notes: Optional[Dict[int, str]] = None,
) -> Tuple[Dict[int, str], float, Dict[str, Any]]:
    user_content = build_user_message(items, repair_notes=repair_notes)
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
    raw, cache_pct, usage = call_llm_messages(
        messages=messages,
        agent_name=agent_name,
        api_key=api_key,
        model=MODEL_NAME,
        thinking=THINKING,
        reasoning_effort=None,
        temperature=TEMPERATURE,
        max_tokens=_dynamic_max_tokens(len(items)),
        max_retries=2,
    )
    parsed = parse_explanation_response(raw)
    return parsed, cache_pct, usage


def _score_candidate(explanation: str, source_item: Dict[str, Any]) -> int:
    ok, reasons = validate_explanation(explanation, source_item)
    return 0 if ok else len(reasons)


def _process_batch_with_repair(
    system_content: str,
    batch_items: List[Dict[str, Any]],
    agent_name: str,
    api_key: str,
    max_repair_rounds: int = MAX_REPAIR_ROUNDS,
) -> Tuple[List[Dict[str, Any]], float, float]:
    """
    Rewrite a batch. Returns (output_items, cache_pct_sum, cost_sum).
    cache_pct_sum is sum of per-call hit ratios (divide by call count externally if needed).
    """
    cache_sum = 0.0
    cost_sum = 0.0
    call_count = 0

    parsed, cache_pct, usage = _call_rewrite(
        system_content, batch_items, agent_name, api_key
    )
    cache_sum += cache_pct
    call_count += 1
    if usage.get("cost") is not None:
        cost_sum += float(usage["cost"])

    best: Dict[int, str] = {}
    best_score: Dict[int, int] = {}
    fail_reasons: Dict[int, List[str]] = {}

    for i, src in enumerate(batch_items):
        exp = parsed.get(i)
        if not exp:
            fail_reasons[i] = ["missing from model response"]
            best_score[i] = 999
            continue
        ok, reasons = validate_explanation(exp, src)
        best[i] = exp
        best_score[i] = 0 if ok else len(reasons)
        if not ok:
            fail_reasons[i] = reasons

    for round_idx in range(1, max_repair_rounds + 1):
        failing = sorted(
            set(
                [i for i, sc in best_score.items() if sc > 0]
                + [i for i in range(len(batch_items)) if i not in best]
            )
        )
        if not failing:
            break

        repair_items = [batch_items[i] for i in failing]
        notes = {
            local_j: (
                f"your previous explanation for this item failed validation "
                f"({'; '.join(fail_reasons.get(global_i, ['validation failed'])[:3])}); "
                f"regenerate following the exact structure above."
            )
            for local_j, global_i in enumerate(failing)
        }

        logger.info(f"[{agent_name}] Repair round {round_idx}: {len(failing)} item(s)")
        repaired, cache_pct, usage = _call_rewrite(
            system_content, repair_items, agent_name, api_key, repair_notes=notes
        )
        cache_sum += cache_pct
        call_count += 1
        if usage.get("cost") is not None:
            cost_sum += float(usage["cost"])

        for local_j, global_i in enumerate(failing):
            exp = repaired.get(local_j)
            if not exp:
                continue
            score = _score_candidate(exp, batch_items[global_i])
            prev = best_score.get(global_i, 999)
            if score < prev:
                best[global_i] = exp
                best_score[global_i] = score
                ok, reasons = validate_explanation(exp, batch_items[global_i])
                if ok:
                    fail_reasons.pop(global_i, None)
                else:
                    fail_reasons[global_i] = reasons

    outputs: List[Dict[str, Any]] = []
    for i, src in enumerate(batch_items):
        if i in best:
            if best_score.get(i, 999) == 0:
                outputs.append(_apply_explanation(src, best[i]))
            else:
                outputs.append(
                    _apply_explanation(
                        src,
                        best[i],
                        qa_flag="validation_failed",
                        qa_reasons=fail_reasons.get(i, ["unknown"]),
                    )
                )
                logger.warning(
                    f"[{agent_name}] Item still flagged after repair: {fail_reasons.get(i)}"
                )
        else:
            outputs.append(
                _apply_explanation(
                    src,
                    str(src.get("explanation") or ""),
                    qa_flag="missing_rewrite",
                    qa_reasons=["model never returned this index"],
                )
            )

    return outputs, cache_sum, cost_sum


def run_qa_gate(
    group_key: str,
    system_content: str,
    source_items: List[Dict[str, Any]],
    output_items: List[Dict[str, Any]],
    api_key: str,
    state: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Final QA sweep; repair remaining failures once more."""
    cfg = GROUP_CONFIG[group_key]
    agent_name = f"ExplainQA-G{group_key}"
    failing_indices: List[int] = []

    for i, (src, out) in enumerate(zip(source_items, output_items)):
        ok, reasons = validate_explanation(out.get("explanation", ""), src)
        if not ok or out.get("_qa_flag"):
            failing_indices.append(i)
            if not out.get("_qa_flag"):
                out["_qa_flag"] = "qa_sweep_failed"
                out["_qa_reasons"] = reasons

    logger.info(
        f"[{cfg['label']}] QA sweep: {len(failing_indices)}/{len(output_items)} "
        f"item(s) need final repair"
    )

    if failing_indices:
        for start in range(0, len(failing_indices), BATCH_SIZE):
            chunk_idxs = failing_indices[start : start + BATCH_SIZE]
            repair_sources = [copy.deepcopy(source_items[idx]) for idx in chunk_idxs]

            repaired_outs, cache_sum, cost_sum = _process_batch_with_repair(
                system_content,
                repair_sources,
                agent_name,
                api_key,
                max_repair_rounds=QA_FINAL_REPAIR_ROUNDS,
            )
            state["cache_hit_sum"] = state.get("cache_hit_sum", 0.0) + cache_sum
            state["cache_calls"] = state.get("cache_calls", 0) + 1
            state["total_cost"] = state.get("total_cost", 0.0) + cost_sum

            for j, idx in enumerate(chunk_idxs):
                output_items[idx] = repaired_outs[j]

    flagged = 0
    passed = 0
    for src, out in zip(source_items, output_items):
        ok, reasons = validate_explanation(out.get("explanation", ""), src)
        if ok:
            out.pop("_qa_flag", None)
            out.pop("_qa_reasons", None)
            passed += 1
        else:
            out["_qa_flag"] = out.get("_qa_flag") or "validation_failed"
            out["_qa_reasons"] = reasons
            flagged += 1

    state["flagged"] = flagged
    state["qa_passed"] = passed
    state["qa_total"] = len(output_items)
    return output_items, state


def run_explanation_for_group(
    group_key: str,
    limit: Optional[int] = None,
    skip_qa: bool = False,
) -> None:
    """Run explanation rewrite for group '1'..'6'."""
    if group_key not in GROUP_CONFIG:
        raise ValueError(f"Invalid group key '{group_key}'. Must be 1 through 6.")

    cfg = GROUP_CONFIG[group_key]
    group_label = cfg["label"]
    input_path = os.path.join(OUTPUT_DIR, cfg["input_file"])
    output_path = os.path.join(OUTPUT_DIR, cfg["output_file"])
    api_key = resolve_group_api_key(group_key)
    agent_name = f"Explain-G{group_key}"

    logger.info("=" * 75)
    logger.info(f"🚀 STARTING EXPLANATION REWRITE: {group_label}")
    logger.info(f"Model: {MODEL_NAME} | Thinking: disabled | Batch: {BATCH_SIZE}")
    logger.info(f"Input (read-only): {input_path}")
    logger.info(f"Output (sibling):  {output_path}")
    logger.info("=" * 75)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input MCQ file not found: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        source_items: List[Dict[str, Any]] = json.load(f)

    if limit is not None:
        source_items = source_items[:limit]
        logger.info(f"⚠ Smoke/limit mode: processing only first {len(source_items)} items")

    total = len(source_items)
    prompt_template = _load_prompt_template()
    system_content = _system_content(prompt_template)

    if os.path.exists(output_path) and limit is None:
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                output_items = json.load(f)
        except Exception as e:
            logger.warning(f"Could not load sibling output, reseeding: {e}")
            output_items = [_clone_without_qa(x) for x in source_items]
    else:
        output_items = [_clone_without_qa(x) for x in source_items]
        _atomic_write_json(output_path, output_items)
        logger.info(
            f"Seeded sibling output with {len(output_items):,} items "
            f"(explanations still original)."
        )

    reseeded = False
    if len(output_items) != total:
        logger.warning(
            f"Sibling length mismatch (sibling={len(output_items)} vs source={total}) — "
            f"reseeding output and resetting resume index."
        )
        output_items = [_clone_without_qa(x) for x in source_items]
        reseeded = True

    state = _load_state(group_key)
    start_index = int(state.get("item_index", 0) or 0)
    if limit is not None:
        # Smoke runs always start fresh for the limited slice
        start_index = 0
        state = {
            "item_index": 0,
            "total": total,
            "updated": 0,
            "cache_hit_sum": 0.0,
            "cache_calls": 0,
            "total_cost": 0.0,
            "flagged": 0,
            "smoke_limit": limit,
        }
    elif reseeded or state.get("total") not in (None, 0, total):
        # Full run after a smoke/truncated sibling must not skip early items
        logger.warning(
            f"Resetting resume index from {start_index} → 0 "
            f"(reseeded={reseeded}, prior state total={state.get('total')})"
        )
        start_index = 0
        state["item_index"] = 0
        state["total"] = total
        state["updated"] = 0
        state.pop("smoke_limit", None)
        state.pop("qa_complete", None)

    logger.info(
        f"Resuming from item index {start_index:,}/{total:,} "
        f"(previously updated: {state.get('updated', 0):,})"
    )

    send_telegram_message(
        f"🚀 *ScaleGen Explanation Rewrite*\n"
        f"📌 *Started*: `{group_label}`\n"
        f"⚙️ *Model*: `{MODEL_NAME}`\n"
        f"📊 *Resume*: `{start_index:,}/{total:,}`"
    )

    start_time = time.time()
    idx = start_index
    batch_count = 0

    while idx < total:
        end = min(idx + BATCH_SIZE, total)
        batch_sources = source_items[idx:end]

        already_done = all(
            is_already_structured(output_items[abs_i].get("explanation", ""))
            and not output_items[abs_i].get("_qa_flag")
            for abs_i in range(idx, end)
        )
        if already_done:
            logger.info(
                f"[{group_label}] Items {idx+1:,}..{end:,} already structured — skipping"
            )
            idx = end
            state["item_index"] = idx
            state["total"] = total
            _save_state(group_key, state)
            continue

        logger.info(
            f"[{group_label}] Rewriting items {idx+1:,}..{end:,} of {total:,}"
        )

        try:
            rewritten, cache_sum, cost_sum = _process_batch_with_repair(
                system_content, batch_sources, agent_name, api_key
            )
            for offset, out_item in enumerate(rewritten):
                output_items[idx + offset] = out_item

            _atomic_write_json(output_path, output_items)

            updated_now = sum(
                1
                for o in rewritten
                if is_already_structured(o.get("explanation", ""))
            )
            state["item_index"] = end
            state["total"] = total
            state["updated"] = int(state.get("updated", 0)) + updated_now
            state["cache_hit_sum"] = float(state.get("cache_hit_sum", 0.0)) + cache_sum
            state["cache_calls"] = int(state.get("cache_calls", 0)) + 1
            state["total_cost"] = float(state.get("total_cost", 0.0)) + cost_sum
            state["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _save_state(group_key, state)

            avg_cache = (
                state["cache_hit_sum"] / state["cache_calls"]
                if state["cache_calls"]
                else 0.0
            )
            logger.info(
                f"[{group_label}] ✓ Batch done. Progress {end:,}/{total:,} | "
                f"Running avg cache hit: {avg_cache:.1f}% | "
                f"Cost so far: ${state['total_cost']:.6f}"
            )

            idx = end
            batch_count += 1

            if batch_count % 5 == 0 or idx >= total:
                elapsed = time.time() - start_time
                pct = end / total * 100 if total else 0
                send_telegram_message(
                    f"📝 *Explanation Rewrite Progress*\n"
                    f"📌 `{group_label}`\n"
                    f"📊 `{end:,}/{total:,}` ({pct:.1f}%)\n"
                    f"📦 *Avg cache hit*: `{avg_cache:.1f}%`\n"
                    f"💰 *Cost*: `${state['total_cost']:.4f}`\n"
                    f"⏱ `{elapsed/60:.1f} min`"
                )

        except Exception as e:
            logger.error(f"[{group_label}] Error on batch starting at {idx}: {e}")
            logger.info("Pausing 3s before retrying...")
            time.sleep(3)

    if not skip_qa:
        logger.info(f"[{group_label}] Running final QA gate...")
        output_items, state = run_qa_gate(
            group_key, system_content, source_items, output_items, api_key, state
        )
        _atomic_write_json(output_path, output_items)
        state["item_index"] = total
        state["qa_complete"] = True
        state["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_state(group_key, state)

    avg_cache = (
        state["cache_hit_sum"] / state["cache_calls"]
        if state.get("cache_calls")
        else 0.0
    )
    flagged = int(state.get("flagged", 0) or 0)
    passed = int(state.get("qa_passed", total - flagged) or (total - flagged))
    pass_rate = (passed / total * 100) if total else 0.0

    logger.info("=" * 75)
    logger.info(f"🎉 COMPLETED explanation rewrite for {group_label}")
    logger.info(f"   Total: {total:,} | Passed: {passed:,} | Flagged: {flagged:,}")
    logger.info(
        f"   Avg cache hit: {avg_cache:.1f}% | Cost: ${state.get('total_cost', 0):.6f}"
    )
    logger.info(f"   Output: {output_path}")
    logger.info("=" * 75)

    status_emoji = "✅" if flagged == 0 else "⚠️"
    send_telegram_message(
        f"{status_emoji} *Explanation Rewrite Complete*\n"
        f"📌 `{group_label}`\n"
        f"✅ Passed: `{passed:,}/{total:,}` ({pass_rate:.1f}%)\n"
        f"🚩 Flagged: `{flagged:,}`\n"
        f"📦 Avg cache hit: `{avg_cache:.1f}%`\n"
        f"💰 Cost: `${state.get('total_cost', 0):.4f}`"
    )

    if flagged > 0:
        logger.warning(
            f"[{group_label}] {flagged} item(s) remain flagged with _qa_flag — "
            f"review sibling file before treating as fully shipped."
        )
