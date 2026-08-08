"""
main_explanation_group.py
─────────────────────────
CLI entry point for Stage-3 Explanation Markdown Rewrite (per group).

Usage:
  python3 generator_pipeline/main_explanation_group.py --group 1
  python3 generator_pipeline/main_explanation_group.py --group 6 --limit 8
"""

import argparse
import logging
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from generator_pipeline.explanation_orchestrator import run_explanation_for_group


def setup_logging(group_key: str):
    log_file = os.path.join(
        BASE_DIR, "generator_pipeline", f"group{group_key}_explanation.log"
    )
    log_format = "%(asctime)s [%(levelname)s] %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )


def main():
    parser = argparse.ArgumentParser(
        description="Stage-3 Explanation Markdown Rewrite Pipeline"
    )
    parser.add_argument(
        "--group",
        type=str,
        required=True,
        choices=["1", "2", "3", "4", "5", "6"],
        help="Subject group to process (1 through 6)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max items (smoke test). Writes a limited sibling file.",
    )
    parser.add_argument(
        "--skip-qa",
        action="store_true",
        help="Skip final QA gate (smoke tests only).",
    )
    args = parser.parse_args()
    setup_logging(args.group)
    run_explanation_for_group(
        args.group, limit=args.limit, skip_qa=args.skip_qa
    )


if __name__ == "__main__":
    main()
