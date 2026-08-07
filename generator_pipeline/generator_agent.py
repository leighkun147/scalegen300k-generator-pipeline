"""
generator_agent.py
──────────────────
Agent module for assembling 4-dict prompt payloads and programmatically
validating dynamic MCQ variation lists from DeepSeek V3.
"""

import json
import os
import logging
from typing import List, Dict, Any

from llm_client import call_llm

logger = logging.getLogger("generator_pipeline")

PROMPT_JSON_PATH = os.path.join(os.path.dirname(__file__), "prompt.json")


def _load_static_prompt() -> Dict[str, Any]:
    with open(PROMPT_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_mcq_response(question_obj: Dict[str, Any], blueprint_id: Any) -> Dict[str, Any]:
    """
    Programmatically validate a single generated MCQ object.
    Checks options length == 4, correct_answer_index in 0..3, non-empty fields.
    """
    if not isinstance(question_obj, dict):
        raise ValueError(f"Blueprint {blueprint_id}: Generated MCQ is not a JSON dict.")

    # Validate question stem
    stem = question_obj.get("question")
    if not stem or not isinstance(stem, str) or len(stem.strip()) < 5:
        raise ValueError(f"Blueprint {blueprint_id}: Question stem is missing or too short.")

    # Validate options array
    options = question_obj.get("options")
    if not isinstance(options, list) or len(options) != 4:
        raise ValueError(f"Blueprint {blueprint_id}: Options must be a list of exactly 4 strings. Got: {options}")

    for idx, opt in enumerate(options):
        if not isinstance(opt, str) or not opt.strip():
            raise ValueError(f"Blueprint {blueprint_id}: Option at index {idx} is empty or non-string.")

    # Validate correct_answer_index
    idx = question_obj.get("correct_answer_index")
    if not isinstance(idx, int) or idx not in (0, 1, 2, 3):
        raise ValueError(f"Blueprint {blueprint_id}: correct_answer_index must be integer 0, 1, 2, or 3. Got: {idx}")

    # Validate explanation
    exp = question_obj.get("explanation")
    if not exp or not isinstance(exp, str) or len(exp.strip()) < 10:
        raise ValueError(f"Blueprint {blueprint_id}: Explanation is missing or too short.")

    return question_obj


def generate_mcq_batch(blueprints_batch: List[Dict[str, Any]], tier_label: str, api_key: str = None) -> List[Dict[str, Any]]:
    """
    Assembles 4-dict prompt payload and calls DeepSeek API.
    Returns flattened list of validated MCQ objects with variation metadata.
    """
    static_prompt = _load_static_prompt()

    # Construct target payload dict for Dict 3 (minimal payload to minimize token consumption)
    targets_payload = []
    for bp in blueprints_batch:
        targets_payload.append({
            "block_id": bp.get("block_id"),
            "question_content_and_target": bp.get("question_content_and_target"),
            "visual": bp.get("visual", False)
        })

    # Assemble 4-dict prompt array to ensure static prefix KV cache hits
    prompt_array = [
        static_prompt["dict_0_system"],
        static_prompt["dict_1_formatting_rules"],
        static_prompt["dict_2_schema_and_action"],
        {"dict_3_target_blueprints_batch": targets_payload}
    ]

    agent_name = f"Generator-{tier_label}"

    # Call DeepSeek LLM
    response_data = call_llm(prompt_array, agent_name=agent_name, max_retries=2, api_key=api_key)

    # Standardize output to list of blueprint results
    if isinstance(response_data, dict):
        if "results" in response_data and isinstance(response_data["results"], list):
            bp_results = response_data["results"]
        elif "blueprints" in response_data and isinstance(response_data["blueprints"], list):
            bp_results = response_data["blueprints"]
        else:
            lists = [v for v in response_data.values() if isinstance(v, list)]
            if lists:
                bp_results = lists[0]
            else:
                raise ValueError(f"[{agent_name}] LLM response dict contained no blueprint list.")
    elif isinstance(response_data, list):
        bp_results = response_data
    else:
        raise ValueError(f"[{agent_name}] LLM response is neither list nor dict.")

    flattened_mcqs = []

    # Case A: bp_results is a list of blueprint result dicts (each having 'questions' or 'variations' array)
    is_nested_bp_results = (
        len(bp_results) > 0 and 
        isinstance(bp_results[0], dict) and 
        ("questions" in bp_results[0] or "variations" in bp_results[0])
    )

    if is_nested_bp_results:
        for i, bp in enumerate(blueprints_batch):
            bp_id = str(bp.get("block_id"))
            if i < len(bp_results):
                bp_res = bp_results[i]
                q_list = bp_res.get("questions") or bp_res.get("variations") or []
                for var_idx, raw_mcq in enumerate(q_list, 1):
                    try:
                        validated = validate_mcq_response(raw_mcq, bp_id)
                        validated.pop("variation_type", None)
                        validated.pop("variation_index", None)
                        validated["blueprint_index"] = i
                        flattened_mcqs.append(validated)
                    except Exception as ve:
                        logger.error(f"[{agent_name}] Validation failed for blueprint {bp_id} variation {var_idx}: {ve}")
    else:
        # Case B: bp_results is a direct flat list of MCQ dicts
        for idx, raw_mcq in enumerate(bp_results):
            if isinstance(raw_mcq, dict) and "question" in raw_mcq:
                # Estimate parent blueprint index if block_id or blueprint index present
                bp_idx = raw_mcq.get("blueprint_index", min(idx, len(blueprints_batch) - 1))
                parent_bp = blueprints_batch[bp_idx] if bp_idx < len(blueprints_batch) else blueprints_batch[0]
                bp_id = str(parent_bp.get("block_id"))
                try:
                    validated = validate_mcq_response(raw_mcq, bp_id)
                    validated.pop("variation_type", None)
                    validated.pop("variation_index", None)
                    validated["blueprint_index"] = bp_idx
                    flattened_mcqs.append(validated)
                except Exception as ve:
                    logger.error(f"[{agent_name}] Validation failed for item {idx}: {ve}")

    if not flattened_mcqs:
        raise ValueError(f"[{agent_name}] No valid MCQs generated for batch.")

    logger.info(f"[{agent_name}] Successfully generated {len(flattened_mcqs)} total MCQ variations across {len(blueprints_batch)} input blueprints.")
    return flattened_mcqs
