"""
launch_explanation_all.py
─────────────────────────
Launch / stop / status for all 6 Stage-3 Explanation Markdown Rewrite workers.
Each group uses its own DEEPSEEK_API_KEY_GROUPn key.
"""

import json
import os
import signal
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE_DIR = os.path.join(BASE_DIR, "generator_pipeline")
OUTPUT_DIR = os.path.join(PIPELINE_DIR, "output")

GROUP_NAMES = [
    ("Group 1", "Junior Science & Social"),
    ("Group 2", "History (Grade 9-12)"),
    ("Group 3", "Geography (Grade 9-12)"),
    ("Group 4", "Physics (Grade 9-12)"),
    ("Group 5", "Math (Grade 7)"),
    ("Group 6", "Math (Grade 9-12)"),
]


def _python_bin() -> str:
    venv = "/root/scalegen300k/venv/bin/python3"
    if os.path.exists(venv):
        return venv
    return sys.executable


def force_stop_all():
    print("🛑 FORCE STOPPING all active explanation rewrite workers...")
    try:
        out = (
            subprocess.check_output(["pgrep", "-f", "main_explanation_group.py"])
            .decode()
            .strip()
        )
        pids = [int(p) for p in out.split("\n") if p.strip()]
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
                print(f"   - Killed PID {pid}")
            except Exception:
                pass
    except Exception:
        print("   - No active main_explanation_group.py processes found.")


def launch_all_6():
    force_stop_all()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    py_bin = _python_bin()
    spawned = []

    print("\n🚀 LAUNCHING STAGE-3 EXPLANATION REWRITE FOR ALL 6 GROUPS...")
    print("=" * 80)

    for i, (g_title, g_subj) in enumerate(GROUP_NAMES, start=1):
        g_key = str(i)
        log_file = os.path.join(PIPELINE_DIR, f"group{g_key}_explanation.log")
        cmd = [
            py_bin,
            os.path.join(PIPELINE_DIR, "main_explanation_group.py"),
            "--group",
            g_key,
        ]
        with open(log_file, "a") as log_f:
            proc = subprocess.Popen(
                cmd,
                cwd=BASE_DIR,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
            )
            spawned.append((g_title, g_key, proc.pid))
            print(
                f"  ✅ {g_title:<10} | {g_subj:<32} | PID: {proc.pid} | "
                f"Log: group{g_key}_explanation.log"
            )

    print("=" * 80)
    print("🎉 All 6 Explanation Workers are running concurrently!")
    return spawned


def status():
    print("📊 CHECKING STAGE-3 EXPLANATION REWRITE STATUS...")
    print("=" * 80)

    try:
        out = (
            subprocess.check_output(["pgrep", "-f", "main_explanation_group.py"])
            .decode()
            .strip()
        )
        pids = [p for p in out.split("\n") if p.strip()]
        print(
            f"🔥 Active main_explanation_group.py PIDs ({len(pids)}): {', '.join(pids)}"
        )
    except Exception:
        print("⏹️ No active main_explanation_group processes running.")

    print("\n📁 SIBLING OUTPUT + STATE:")
    for i, (g_title, g_subj) in enumerate(GROUP_NAMES, start=1):
        g_key = str(i)
        out_path = os.path.join(OUTPUT_DIR, f"second_run_group{g_key}_mcqs_explained.json")
        st_path = os.path.join(PIPELINE_DIR, f"state_explanation_group{g_key}.json")
        src_path = os.path.join(OUTPUT_DIR, f"second_run_group{g_key}_mcqs.json")

        src_cnt = 0
        if os.path.exists(src_path):
            try:
                with open(src_path) as f:
                    src_cnt = len(json.load(f))
            except Exception:
                pass

        done = 0
        structured = 0
        flagged = 0
        sz_str = "missing"
        if os.path.exists(out_path):
            sz_str = f"{os.path.getsize(out_path):,} bytes"
            try:
                with open(out_path) as f:
                    data = json.load(f)
                done = len(data)
                for item in data:
                    exp = item.get("explanation") or ""
                    if "## Correct Answer" in exp:
                        structured += 1
                    if item.get("_qa_flag"):
                        flagged += 1
            except Exception:
                pass

        item_index = 0
        avg_cache = 0.0
        cost = 0.0
        if os.path.exists(st_path):
            try:
                with open(st_path) as st_f:
                    st = json.load(st_f)
                item_index = st.get("item_index", 0)
                calls = st.get("cache_calls", 0) or 0
                if calls:
                    avg_cache = float(st.get("cache_hit_sum", 0.0)) / calls
                cost = float(st.get("total_cost", 0.0) or 0.0)
            except Exception:
                pass

        print(
            f"  - Group {g_key}: {g_subj:<30} | "
            f"Progress: {item_index:,}/{src_cnt:,} | "
            f"Structured: {structured:,}/{done:,} | "
            f"Flagged: {flagged:,} | "
            f"Cache≈{avg_cache:.0f}% | "
            f"${cost:.4f} | {sz_str}"
        )

    print("=" * 80)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stop":
        force_stop_all()
    elif len(sys.argv) > 1 and sys.argv[1] == "status":
        status()
    else:
        launch_all_6()
