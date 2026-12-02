"""
Orchestration Script for Task 15 Step V4: 10M Data-Scaling Run (Seed 102).

Implements Task 15 V4:
  1. Train bpe8k_flat_v2_10m_s102 to exactly 10,000,000 words (~2.6 hours).
  2. Evaluate bpe8k_flat_v2_10m_s102 via eval_b2_suite.py.
  3. Train rp_flat_v2_10m_s102 to exactly 10,000,000 words in < 3h slices with --resume (~6.2 hours).
  4. Evaluate rp_flat_v2_10m_s102 via eval_b2_suite.py.
  5. Invariant check: words_seen must be identical (10,000,000) in both summary.json files.
  6. Generate side-by-side comparison table (5M 3-seed mean, 10M s101, 10M s102, 10M 2-seed mean).
  7. Updates reports/2026-11-22_15-V4.md and reports/LOG.md, then pushes to git.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = PROJECT_DIR.parent.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from print_v4_table import format_table

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_v4_scaling")

TRAIN_PY = SRC_DIR / "lm" / "train.py"
EVAL_PY = SRC_DIR / "eval_b2_suite.py"
BPE_CONFIG = SRC_DIR / "lm" / "configs" / "bpe8k_flat_v2.json"
RP_CONFIG = SRC_DIR / "lm" / "configs" / "rp_flat_v2.json"

CKPT_BASE = PROJECT_DIR / "results" / "checkpoints" / "v4"
LOG_BASE = PROJECT_DIR / "results" / "smoke" / "v4"
REPORT_MD = ROOT_DIR / "reports" / "2026-11-22_15-V4.md"
TASKS_MD = ROOT_DIR / "plans" / "tasks" / "15_overnight_queue.md"
LOG_MD = ROOT_DIR / "reports" / "LOG.md"

CKPT_BASE.mkdir(parents=True, exist_ok=True)
LOG_BASE.mkdir(parents=True, exist_ok=True)


def run_cmd(cmd: List[str], env: Optional[Dict[str, str]] = None) -> None:
    logger.info("Running: %s", " ".join(cmd))
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}")


def git_checkpoint(commit_msg: str, files_to_add: List[Path]) -> None:
    try:
        add_cmd = ["git", "add"] + [str(f) for f in files_to_add if f.exists()]
        subprocess.run(add_cmd, cwd=ROOT_DIR, check=True)
        staged_check = subprocess.run(["git", "diff", "--staged", "--quiet"], cwd=ROOT_DIR)
        if staged_check.returncode != 0:
            subprocess.run(["git", "commit", "-m", commit_msg], cwd=ROOT_DIR, check=True)
            subprocess.run(["git", "pull", "--rebase", "origin", "main"], cwd=ROOT_DIR, check=True)
            subprocess.run(["git", "push", "origin", "main"], cwd=ROOT_DIR, check=True)
            logger.info("Pushed checkpoint: %s", commit_msg)
    except Exception as e:
        logger.warning("Git push encountered non-fatal error: %s", e)


def train_and_eval_bpe(python_exe: str) -> Dict[str, Any]:
    arm_name = "bpe8k_flat_v2_10m_s102"
    arm_dir = CKPT_BASE / arm_name
    summary_file = arm_dir / "summary.json"
    eval_file = arm_dir / "eval_b2.json"
    ckpt_file = arm_dir / "checkpoint_latest.pt"
    log_file = LOG_BASE / f"{arm_name}.jsonl"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)

    # 1. Train BPE
    need_train = True
    if summary_file.exists():
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                s_data = json.load(f)
            if s_data.get("words_seen") == 10000000:
                logger.info("BPE 10M s102 summary exists with words_seen=10,000,000. Skipping training.")
                need_train = False
        except Exception:
            need_train = True

    if need_train:
        logger.info("==================================================")
        logger.info("Starting BPE 8k 10M Training (Seed 102)...")
        logger.info("==================================================")
        cmd = [
            python_exe,
            str(TRAIN_PY),
            "--config", str(BPE_CONFIG),
            "--arm", arm_name,
            "--seed", "102",
            "--train-words", "10000000",
            "--eval-words", "200000",
            "--eval-interval", "2000",
            "--max-minutes", "9999",
            "--batch-size", "16",
            "--grad-accum-steps", "4",
            "--checkpoint-dir", str(CKPT_BASE),
            "--checkpoint-interval-mins", "10.0",
            "--out-log", str(log_file),
            "--device", "cpu",
        ]
        if ckpt_file.exists():
            cmd.append("--resume")
        run_cmd(cmd, env=env)

    # 2. Evaluate BPE
    if not eval_file.exists():
        logger.info("==================================================")
        logger.info("Evaluating BPE 8k 10M s102 (eval_b2_suite.py)...")
        logger.info("==================================================")
        eval_cmd = [
            python_exe,
            str(EVAL_PY),
            "--checkpoint", str(ckpt_file),
            "--config", str(BPE_CONFIG),
            "--out-json", str(eval_file),
            "--device", "cpu",
        ]
        run_cmd(eval_cmd, env=env)

    with open(summary_file, "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(eval_file, "r", encoding="utf-8") as f:
        eval_res = json.load(f)

    # Update interim table in report
    update_report_interim(bpe_eval=eval_res)

    git_checkpoint(
        f"Task 15 V4: Complete {arm_name} (dev BPC {eval_res.get('dev_bpc', 0.0):.4f})",
        [summary_file, eval_file, arm_dir / "unseen_occurrences.json", REPORT_MD]
    )
    return {"summary": summary, "eval": eval_res}


def train_and_eval_rp(python_exe: str) -> Dict[str, Any]:
    arm_name = "rp_flat_v2_10m_s102"
    arm_dir = CKPT_BASE / arm_name
    summary_file = arm_dir / "summary.json"
    eval_file = arm_dir / "eval_b2.json"
    ckpt_file = arm_dir / "checkpoint_latest.pt"
    log_file = LOG_BASE / f"{arm_name}.jsonl"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)

    # 1. Train RP in slices (< 3h pieces with --resume)
    need_train = True
    if summary_file.exists():
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                s_data = json.load(f)
            if s_data.get("words_seen") == 10000000:
                logger.info("RP 10M s102 summary exists with words_seen=10,000,000. Skipping training.")
                need_train = False
        except Exception:
            need_train = True

    slice_count = 0
    while need_train:
        slice_count += 1
        logger.info("==================================================")
        logger.info("Starting RP v2 10M Training Slice #%d (Seed 102, max 170 min)...", slice_count)
        logger.info("==================================================")
        cmd = [
            python_exe,
            str(TRAIN_PY),
            "--config", str(RP_CONFIG),
            "--arm", arm_name,
            "--seed", "102",
            "--train-words", "10000000",
            "--eval-words", "200000",
            "--eval-interval", "2000",
            "--max-minutes", "170.0",  # < 3 hours per slice
            "--batch-size", "16",
            "--grad-accum-steps", "4",
            "--checkpoint-dir", str(CKPT_BASE),
            "--checkpoint-interval-mins", "10.0",
            "--out-log", str(log_file),
            "--device", "cpu",
        ]
        if ckpt_file.exists():
            cmd.append("--resume")
        run_cmd(cmd, env=env)

        if summary_file.exists():
            try:
                with open(summary_file, "r", encoding="utf-8") as f:
                    s_data = json.load(f)
                if s_data.get("words_seen") == 10000000:
                    logger.info("RP 10M s102 reached 10,000,000 words. Training finished!")
                    need_train = False
                    break
            except Exception:
                pass
        logger.info("RP slice #%d ended; checkpoint saved. Resuming next slice...", slice_count)

    # 2. Evaluate RP
    if not eval_file.exists():
        logger.info("==================================================")
        logger.info("Evaluating RP v2 10M s102 (eval_b2_suite.py)...")
        logger.info("==================================================")
        eval_cmd = [
            python_exe,
            str(EVAL_PY),
            "--checkpoint", str(ckpt_file),
            "--config", str(RP_CONFIG),
            "--out-json", str(eval_file),
            "--device", "cpu",
        ]
        run_cmd(eval_cmd, env=env)

    with open(summary_file, "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(eval_file, "r", encoding="utf-8") as f:
        eval_res = json.load(f)

    git_checkpoint(
        f"Task 15 V4: Complete {arm_name} (dev BPC {eval_res.get('dev_bpc', 0.0):.4f})",
        [summary_file, eval_file, arm_dir / "unseen_occurrences.json"]
    )
    return {"summary": summary, "eval": eval_res}


def update_report_interim(bpe_eval: Dict[str, Any]) -> None:
    """Updates report with BPE results while RP is running."""
    table_md = format_table()
    if not REPORT_MD.exists():
        return
    with open(REPORT_MD, "r", encoding="utf-8") as f:
        content = f.read()

    parts = content.split("## 3. Results: Side-by-Side Scaling Comparison (5M vs 10M)")
    if len(parts) == 2:
        after_parts = parts[1].split("\n## 4.")
        rest = "\n## 4." + after_parts[1] if len(after_parts) > 1 else ""
        new_content = parts[0] + "## 3. Results: Side-by-Side Scaling Comparison (5M vs 10M)\n\n" + table_md + "\n" + rest
        with open(REPORT_MD, "w", encoding="utf-8") as f:
            f.write(new_content)


def update_report_final(bpe_res: Dict[str, Any], rp_res: Dict[str, Any]) -> None:
    """Updates reports/2026-11-22_15-V4.md with final table and marks DONE."""
    bpe_sum = bpe_res["summary"]
    bpe_ev = bpe_res["eval"]
    rp_sum = rp_res["summary"]
    rp_ev = rp_res["eval"]

    bpe_words = bpe_sum.get("words_seen", 10000000)
    rp_words = rp_sum.get("words_seen", 10000000)
    assert bpe_words == rp_words, f"Invariant violated: BPE words {bpe_words} != RP words {rp_words}"

    table_md = format_table()

    with open(REPORT_MD, "r", encoding="utf-8") as f:
        content = f.read()

    parts = content.split("## 3. Results: Side-by-Side Scaling Comparison (5M vs 10M)")
    if len(parts) == 2:
        after_parts = parts[1].split("\n## 4.")
        rest = "\n## 4." + after_parts[1] if len(after_parts) > 1 else ""
        new_content = parts[0] + "## 3. Results: Side-by-Side Scaling Comparison (5M vs 10M)\n\n" + table_md + "\n" + rest
    else:
        new_content = content + "\n\n## 3. Results: Side-by-Side Scaling Comparison (5M vs 10M)\n\n" + table_md

    new_content = new_content.replace(
        "**Status:** IN PROGRESS (Pre-Registration Completed; Training Launched)",
        "**Status:** DONE"
    )

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write(new_content)
    logger.info("Updated %s with final comparison table.", REPORT_MD)

    # Mark V4 DONE in plans/tasks/15_overnight_queue.md
    if TASKS_MD.exists():
        with open(TASKS_MD, "r", encoding="utf-8") as f:
            tasks_content = f.read()
        tasks_content = tasks_content.replace(
            "## V4. 10M words, seed 102 (the long overnight job; start last)\nStatus: OPEN",
            "## V4. 10M words, seed 102 (the long overnight job; start last)\nStatus: DONE (2026-11-22, report: reports/2026-11-22_15-V4.md)"
        )
        with open(TASKS_MD, "w", encoding="utf-8") as f:
            f.write(tasks_content)

    # Update reports/LOG.md
    if LOG_MD.exists():
        with open(LOG_MD, "r", encoding="utf-8") as f:
            log_content = f.read()
        log_line = (
            f"| 2026-11-22 | 15-V4 | DONE | 10M words data-scaling seed 102 completed: BPE (dev BPC {bpe_ev.get('dev_bpc', 0.0):.4f}) "
            f"vs RP (dev BPC {rp_ev.get('dev_bpc', 0.0):.4f}, gap {rp_ev.get('dev_bpc', 0.0) - bpe_ev.get('dev_bpc', 0.0):+.4f} bpc); "
            f"both saw exactly {bpe_words:,} words; side-by-side table with seed 101 and 5M reference pushed; report reports/2026-11-22_15-V4.md. |\n"
        )
        if "15-V4" not in log_content:
            with open(LOG_MD, "a", encoding="utf-8") as f:
                f.write(log_line)

    git_checkpoint(
        f"Task 15 Step V4: Final results and table for 10M Seed 102",
        [REPORT_MD, TASKS_MD, LOG_MD]
    )


def main():
    logger.info("==================================================================")
    logger.info("TASK 15 STEP V4: 10M DATA-SCALING RUN (SEED 102)")
    logger.info("==================================================================")
    t_start = time.time()
    python_exe = sys.executable

    # 1. BPE 8k 10M Seed 102
    bpe_res = train_and_eval_bpe(python_exe)

    # 2. RP v2 10M Seed 102
    rp_res = train_and_eval_rp(python_exe)

    # 3. Finalize and update report
    update_report_final(bpe_res, rp_res)

    total_wall = time.time() - t_start
    logger.info("Task 15 Step V4 completed in %.2f hours.", total_wall / 3600.0)


if __name__ == "__main__":
    main()
