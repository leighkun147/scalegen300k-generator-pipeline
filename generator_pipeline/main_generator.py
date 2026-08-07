"""
main_generator.py
─────────────────
CLI Entry Point for Stage 2 MCQ Generator Pipeline.

Usage:
  python3 generator_pipeline/main_generator.py --tier 1
  python3 generator_pipeline/main_generator.py --tier 2
  python3 generator_pipeline/main_generator.py --tier 3
  python3 generator_pipeline/main_generator.py --tier all
"""

import sys
import os
import argparse
import logging

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from generator_pipeline.generator_orchestrator import run_generator_for_tier

def setup_logging():
    log_format = "%(asctime)s [%(levelname)s] %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(BASE_DIR, "generator_execution.log"), encoding="utf-8")
        ]
    )

def main():
    setup_logging()
    logger = logging.getLogger("generator_pipeline")

    parser = argparse.ArgumentParser(description="ScaleGen Stage 2 MCQ Generator Pipeline CLI")
    parser.add_argument(
        "--tier",
        type=str,
        required=True,
        choices=["1", "2", "3", "all"],
        help="Specify which tier file to process (1, 2, 3, or all)"
    )

    args = parser.parse_args()

    logger.info("==================================================")
    logger.info("🚀 ScaleGen Stage 2 MCQ Generator Pipeline Starting")
    logger.info(f"Target Tier Argument: --tier {args.tier}")
    logger.info("==================================================")

    if args.tier == "all":
        import multiprocessing
        logger.info("⚡ Spawning 3 concurrent pipeline processes for Tier 1, Tier 2, and Tier 3...")
        processes = []
        for t in ["1", "2", "3"]:
            p = multiprocessing.Process(target=run_generator_for_tier, args=(t,))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
    else:
        run_generator_for_tier(args.tier)

    logger.info("✅ Generator run execution complete.")

if __name__ == "__main__":
    main()
