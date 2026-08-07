# ScaleGen Stage 2 MCQ Generator Pipeline

## Overview
The **Stage 2 MCQ Generator Pipeline** processes 17,253 generation-ready educational question blueprints (Biology, Chemistry, Economics across Grades 9–12) and generates full, polished Multiple-Choice Questions (MCQs).

Each generated MCQ contains:
- `question`: Clear, unambiguous stem text in Ethiopian High School EUEE exam style.
- `options`: Array of 4 distinct choices (`["Option A", "Option B", "Option C", "Option D"]`).
- `correct_answer_index`: Integer between `0` and `3` (0-based index of correct choice).
- `explanation`: Rich Markdown solution featuring structured headings (`### 📌 Core Concept`, `### 💡 Real-World Example`), a GFM Option Breakdown table (`| Option | Evaluation | Rationale |`), bullet callouts, and LaTeX formulas for chemistry/math equations.
- `source`: Parsed textbook grade string (e.g. `"Biology Grade 09"`).
- `chapter`: Parsed unit title (e.g. `"Unit 1"`).
- `sub_chapter`: Parsed subchapter title (e.g. `"Introduction to Biology"`).
- `difficulty_level`: Passed directly from input blueprint (`1–15`).
- `block_id`: Passed directly from input blueprint.

---

## 📂 File & Directory Structure

```
/root/scalegen-generator-pipeline/
├── README.md                           # Project documentation
├── .gitignore                          # Excludes venv, .env, __pycache__, log files, tmp files
├── llm_client.py                       # DeepSeek V3 API client with KV Prefix Caching
├── generation-ready_brainstormed_blueprint_questions.json # 17,253 master blueprints
├── high_difficulty_chem_econ_blueprints.json # 406 quarantined high-diff chem/econ blueprints
├── input_to_the_generator/              # Tier Partitioned Blueprints
│   ├── tier1_biology_diff_1_to_5.json                           # 5,377 items (Batch size: 20)
│   ├── tier2_biology_diff_6_to_10_chem_econ_diff_1_to_5.json     # 8,731 items (Batch size: 10)
│   └── tier3_biology_diff_11_plus_chem_econ_diff_6_to_10.json    # 3,145 items (Batch size: 3)
└── generator_pipeline/
    ├── main_generator.py               # CLI entry point (--tier 1|2|3|all)
    ├── generator_orchestrator.py       # Batching loop, checkpoint state & atomic writer
    ├── generator_agent.py              # Prompt builder & JSON response validator
    ├── prompt.json                     # System persona, self-verification protocol & schema
    ├── state_generator.json            # State checkpoint file
    ├── telegram_notifier.py           # Telegram milestone & cache warning alerts
    └── output/                         # Output generated question files
        ├── generated_questions_tier1.json
        ├── generated_questions_tier2.json
        ├── generated_questions_tier3.json
        └── generated_questions_master.json
```

---

## ⚡ Execution Instructions

### Run Generator by Tier
```bash
# Process Tier 1 (Biology Diff 1-5, 20 per batch)
python3 generator_pipeline/main_generator.py --tier 1

# Process Tier 2 (Biology Diff 6-10 + Chem/Econ Diff 1-5, 10 per batch)
python3 generator_pipeline/main_generator.py --tier 2

# Process Tier 3 (Biology Diff 11+ + Chem/Econ Diff 6-10, 3 per batch)
python3 generator_pipeline/main_generator.py --tier 3

# Run all tiers sequentially
python3 generator_pipeline/main_generator.py --tier all
```

---

## ⚡ KV Prefix Caching Optimization (~95%–98%+ Hit Rate)
- 4-Dict prompt structure keeps Indices 0–2 (~19,000 static tokens) frozen across every request.
- Uses compact JSON serialization (`json.dumps(prompt, separators=(',', ':'))`).
- Automatically reports `prompt_cache_hit_tokens` and alerts Telegram if cache hit drops below 98.0%.
# scalegen300k-generator-pipeline
