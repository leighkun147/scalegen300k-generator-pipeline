"""
generator_orchestrator.py
─────────────────────────
Orchestration engine for Stage 2 MCQ Generation Pipeline.
Handles tier loading, dynamic adaptive batching (10/5/2 blueprints/batch),
metadata parsing, state checkpointing, and atomic file replacements.
"""

import json
import os
import re
import time
import logging
from typing import Dict, List, Any

from generator_pipeline.generator_agent import generate_mcq_batch
from generator_pipeline.telegram_notifier import notify_progress_milestone

logger = logging.getLogger("generator_pipeline")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR = os.path.join(BASE_DIR, "input_to_the_generator")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state_generator.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Tier Configuration Mapping with Scaled Dynamic Variation Batch Sizes & Dedicated API Keys
TIER_CONFIG = {
    "1": {
        "label": "Tier 1 (Bio 1-5)",
        "file": "tier1_biology_diff_1_to_5.json",
        "batch_size": 10,  # 10 blueprints per batch (~15-20 MCQs generated)
        "output_file": "generated_questions_tier1.json",
        "api_key_env_var": "DEEPSEEK_API_KEY_one"
    },
    "2": {
        "label": "Tier 2 (Bio 6-10 + Chem/Econ 1-5)",
        "file": "tier2_biology_diff_6_to_10_chem_econ_diff_1_to_5.json",
        "batch_size": 5,   # 5 blueprints per batch (~10-15 MCQs generated)
        "output_file": "generated_questions_tier2.json",
        "api_key_env_var": "DEEPSEEK_API_KEY_two"
    },
    "3": {
        "label": "Tier 3 (Bio 11+ + Chem/Econ 6-10)",
        "file": "tier3_biology_diff_11_plus_chem_econ_diff_6_to_10.json",
        "batch_size": 2,   # 2 blueprints per batch (~4-8 MCQs generated)
        "output_file": "generated_questions_tier3.json",
        "api_key_env_var": "DEEPSEEK_API_KEY_thee"
    }
}


def format_source_string(source_str: str) -> str:
    """
    Format raw blueprint source string into combined taxonomy string.
    Example: 'Grade_10_Biology_Unit 2 Plants_2.3 Structure and function of plant parts'
    Output: 'Biology Grade 10_Unit 2 Plants_2.3 Structure and function of plant parts'
    """
    if not source_str:
        return "General"

    match = re.search(r"Grade_(\d+)_([^_]+)_(.*)", source_str, re.IGNORECASE)
    if match:
        grade_num = match.group(1).zfill(2)
        subject = match.group(2).strip()
        rest = match.group(3).strip()
        return f"{subject} Grade {grade_num}_{rest}"

    return source_str


def _get_state_file_path(tier_key: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), f"state_generator_tier{tier_key}.json")


def _load_state(tier_key: str) -> Dict[str, Any]:
    tier_state_file = _get_state_file_path(tier_key)
    if os.path.exists(tier_state_file):
        try:
            with open(tier_state_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load state_generator_tier{tier_key}.json: {e}")

    # Fallback check for legacy state_generator.json
    legacy_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state_generator.json")
    if os.path.exists(legacy_file):
        try:
            with open(legacy_file, "r", encoding="utf-8") as f:
                legacy_data = json.load(f)
                if f"tier_{tier_key}_bp_index" in legacy_data:
                    return {
                        f"tier_{tier_key}_bp_index": legacy_data[f"tier_{tier_key}_bp_index"]
                    }
        except Exception:
            pass

    return {}


def _save_state(tier_key: str, state: Dict[str, Any]):
    tier_state_file = _get_state_file_path(tier_key)
    tmp_state = tier_state_file + ".tmp"
    with open(tmp_state, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp_state, tier_state_file)


def _load_existing_output(output_path: str) -> List[Dict[str, Any]]:
    if os.path.exists(output_path):
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load existing output {output_path}: {e}")
    return []


def _atomic_write_output(output_path: str, data: List[Dict[str, Any]]):
    tmp_path = output_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, output_path)


def run_generator_for_tier(tier_key: str):
    """Run generation pipeline for a specific tier key ('1', '2', '3')."""
    if tier_key not in TIER_CONFIG:
        raise ValueError(f"Invalid tier key '{tier_key}'. Must be 1, 2, or 3.")

    cfg = TIER_CONFIG[tier_key]
    tier_label = cfg["label"]
    input_file_path = os.path.join(INPUT_DIR, cfg["file"])
    output_file_path = os.path.join(OUTPUT_DIR, cfg["output_file"])
    batch_size = cfg["batch_size"]

    # Determine dedicated API key for this tier pipeline
    api_key_var = cfg.get("api_key_env_var")
    tier_api_key = os.getenv(api_key_var) if api_key_var else None
    if not tier_api_key and tier_key == "3":
        tier_api_key = os.getenv("DEEPSEEK_API_KEY_three") or os.getenv("DEEPSEEK_API_KEY")

    logger.info(f"=== Starting MCQ Generation for {tier_label} (Dynamic Variations) ===")
    logger.info(f"Input: {input_file_path} | Blueprint Batch Size: {batch_size} | API Key Var: {api_key_var}")

    if not os.path.exists(input_file_path):
        raise FileNotFoundError(f"Input file not found: {input_file_path}")

    with open(input_file_path, "r", encoding="utf-8") as f:
        blueprints = json.load(f)

    total_blueprints = len(blueprints)
    logger.info(f"Loaded {total_blueprints:,} total blueprints for {tier_label}")

    # Load existing output & per-tier state checkpoint
    output_questions = _load_existing_output(output_file_path)
    state = _load_state(tier_key)

    start_bp_index = state.get(f"tier_{tier_key}_bp_index", 0)
    logger.info(f"Resuming generation from blueprint index {start_bp_index:,}/{total_blueprints:,} (Current MCQs in output: {len(output_questions):,})")

    start_time = time.time()
    last_notify_count = len(output_questions)

    curr_bp_index = start_bp_index

    while curr_bp_index < total_blueprints:
        end_bp_index = min(curr_bp_index + batch_size, total_blueprints)
        batch_blueprints = blueprints[curr_bp_index:end_bp_index]

        logger.info(
            f"[{tier_label}] Processing blueprint batch items {curr_bp_index+1:,}..{end_bp_index:,} of {total_blueprints:,}"
        )

        try:
            generated_variations = generate_mcq_batch(batch_blueprints, tier_label=cfg["label"], api_key=tier_api_key)

            for mcq in generated_variations:
                bp_idx = mcq.pop("blueprint_index", 0)
                parent_bp = batch_blueprints[bp_idx] if bp_idx < len(batch_blueprints) else batch_blueprints[0]
                
                mcq["source"] = parent_bp.get("source")
                mcq["difficulty_level"] = parent_bp.get("difficulty_level")
                mcq["block_id"] = str(parent_bp.get("block_id"))

                output_questions.append(mcq)

            # Atomic save output & per-tier state checkpoint
            _atomic_write_output(output_file_path, output_questions)

            curr_bp_index = end_bp_index
            state[f"tier_{tier_key}_bp_index"] = curr_bp_index
            state[f"tier_{tier_key}_total_blueprints"] = total_blueprints
            state[f"tier_{tier_key}_generated_mcqs"] = len(output_questions)
            state["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _save_state(tier_key, state)

            current_count = len(output_questions)
            elapsed_sec = time.time() - start_time

            # Notify milestone every 100 MCQs generated
            if (current_count - last_notify_count) >= 100 or curr_bp_index == total_blueprints:
                notify_progress_milestone(tier_label, current_count, total_blueprints, elapsed_sec)
                last_notify_count = current_count

        except Exception as e:
            logger.error(f"[{tier_label}] Error processing blueprint batch starting at {curr_bp_index}: {e}")
            logger.info("Retrying blueprint batch after 3s pause...")
            time.sleep(3)

    logger.info(f"🎉 Completed MCQ Generation for {tier_label}! Total MCQs saved: {len(output_questions):,}")
