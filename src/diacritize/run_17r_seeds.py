"""
Orchestration Script for Task 17R Point 4: Multi-Seed Character Diacritizer Training.

Executes:
  1. Multi-slice training loop (< 3h slices with --resume) for Seeds 102 and 103 up to 8h budget.
  2. Measures CPU time and RAM (< 3,500 MB ceiling via /usr/bin/time -v).
  3. Evaluates full Fadel val benchmark for each seed.
  4. Computes mean +- sd across Seeds 101, 102, 103.
  5. Updates reports/2026-11-24_17R.md, plans/tasks/17R_review.md, and reports/LOG.md.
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SRC_DIR.parent
ROOT_DIR = Path("/home/smello/ezmo")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_17r_seeds")

PYTHON_EXE = PROJECT_DIR / ".venv" / "bin" / "python"
TRAIN_PY = SRC_DIR / "diacritize" / "train_char_diacritizer.py"
BASE_CKPT_DIR = PROJECT_DIR / "results" / "checkpoints" / "d1"
REPORT_MD = ROOT_DIR / "reports" / "2026-11-24_17R.md"
TASKS_MD = ROOT_DIR / "plans" / "tasks" / "17R_review.md"
LOG_MD = ROOT_DIR / "reports" / "LOG.md"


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


def run_seed_slice(seed: int, slice_budget_hours: float = 2.6, total_budget_hours: float = 8.0) -> bool:
    """Runs a single slice (< 3h) for the given seed. Returns True if training is fully done."""
    ckpt_dir = BASE_CKPT_DIR / f"char_diacritizer_s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    summary_file = ckpt_dir / "summary.json"
    eval_file = ckpt_dir / "eval_val.json"
    curve_file = ckpt_dir / "training_curve.json"

    # Check if already completed
    if summary_file.exists():
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                s_data = json.load(f)
            if s_data.get("is_fully_done") and eval_file.exists():
                logger.info("Seed %d training already fully completed.", seed)
                return True
        except Exception:
            pass

    # Count existing slices
    existing_slice_logs = list(ckpt_dir.glob("time_slice_*.log"))
    slice_num = len(existing_slice_logs) + 1
    time_log_file = ckpt_dir / f"time_slice_{slice_num}.log"

    logger.info(f"=== Starting Seed {seed} Slice #{slice_num} (max {slice_budget_hours:.1f}h) ===")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)

    cmd = [
        "/usr/bin/time", "-v", "-o", str(time_log_file),
        str(PYTHON_EXE),
        str(TRAIN_PY),
        "--checkpoint-dir", str(ckpt_dir),
        "--seed", str(seed),
        "--batch-size", "32",
        "--lr", "1e-3",
        "--embed-dim", "128",
        "--hidden-size", "256",
        "--num-layers", "2",
        "--max-hours", str(slice_budget_hours),
        "--total-hours", str(total_budget_hours),
        "--device", "cpu",
    ]
    if (ckpt_dir / "checkpoint_latest.pt").exists():
        cmd.append("--resume")

    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Seed {seed} slice #{slice_num} failed with return code {res.returncode}")

    # Checkpoint git push
    now_date = datetime.date.today().isoformat()
    log_line = f"| {now_date} | 17R-S{seed} | IN PROGRESS | Completed slice #{slice_num} (< 3h) for Seed {seed}; checkpoint saved and pushed. |\n"
    with open(LOG_MD, "a", encoding="utf-8") as f:
        f.write(log_line)

    commit_files = [summary_file, curve_file, time_log_file, LOG_MD]
    if eval_file.exists():
        commit_files.append(eval_file)
    git_checkpoint(
        f"Task 17R: Seed {seed} slice #{slice_num} checkpoint",
        commit_files
    )

    # Check if finished
    if summary_file.exists():
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                s_data = json.load(f)
            if s_data.get("is_fully_done") and eval_file.exists():
                logger.info("Seed %d fully completed after slice #%d!", seed, slice_num)
                return True
        except Exception:
            pass

    return False


def collect_seed_results() -> Dict[int, Dict[str, Any]]:
    results = {}
    for seed in (101, 102, 103):
        ckpt_dir = BASE_CKPT_DIR / f"char_diacritizer_s{seed}"
        summary_file = ckpt_dir / "summary.json"
        eval_file = ckpt_dir / "eval_val.json"
        curve_file = ckpt_dir / "training_curve.json"

        if summary_file.exists() and eval_file.exists():
            with open(summary_file, "r", encoding="utf-8") as f:
                s_data = json.load(f)
            with open(eval_file, "r", encoding="utf-8") as f:
                e_data = json.load(f)
            results[seed] = {
                "summary": s_data,
                "eval": e_data,
            }
    return results


def update_17r_report_with_seeds(results: Dict[int, Dict[str, Any]]) -> None:
    if len(results) < 3:
        logger.info("Only %d/3 seeds completed so far. Report update pending remaining seeds.", len(results))
        return

    der_with = [results[s]["eval"]["der"]["with_case_exc_no_diac"] for s in (101, 102, 103)]
    der_no = [results[s]["eval"]["der"]["without_case_exc_no_diac"] for s in (101, 102, 103)]
    wer_with = [results[s]["eval"]["wer"]["with_case_exc_no_diac"] for s in (101, 102, 103)]
    best_loss = [results[s]["summary"]["best_val_loss"] for s in (101, 102, 103)]

    mean_der_with, sd_der_with = np.mean(der_with), np.std(der_with, ddof=1)
    mean_der_no, sd_der_no = np.mean(der_no), np.std(der_no, ddof=1)
    mean_wer_with, sd_wer_with = np.mean(wer_with), np.std(wer_with, ddof=1)
    mean_loss, sd_loss = np.mean(best_loss), np.std(best_loss, ddof=1)

    table_markdown = f"""| Seed | DER (with case, exc) | DER (no case, exc) | WER (with case, exc) | Best Val Loss | Cumulative CPU Time |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Seed 101** | **{der_with[0]:.2f}%** | **{der_no[0]:.2f}%** | **{wer_with[0]:.2f}%** | {best_loss[0]:.4f} | {results[101]['summary']['cum_elapsed_hours']:.2f} h |
| **Seed 102** | **{der_with[1]:.2f}%** | **{der_no[1]:.2f}%** | **{wer_with[1]:.2f}%** | {best_loss[1]:.4f} | {results[102]['summary']['cum_elapsed_hours']:.2f} h |
| **Seed 103** | **{der_with[2]:.2f}%** | **{der_no[2]:.2f}%** | **{wer_with[2]:.2f}%** | {best_loss[2]:.4f} | {results[103]['summary']['cum_elapsed_hours']:.2f} h |
| **Mean ± SD** | **{mean_der_with:.2f} ± {sd_der_with:.2f}%** | **{mean_der_no:.2f} ± {sd_der_no:.2f}%** | **{mean_wer_with:.2f} ± {sd_wer_with:.2f}%** | **{mean_loss:.4f} ± {sd_loss:.4f}** | - |"""

    if REPORT_MD.exists():
        with open(REPORT_MD, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Replace the pending seed table
        target_marker = "| Seed | DER (with case, exc) | DER (no case, exc) | WER (with case, exc) | Best Val Loss | Cumulative CPU Time |"
        if target_marker in content:
            pre = content.split(target_marker)[0]
            # Find the end of table
            post_marker = "---"
            post = content.split("## 5. Review Summary")[1]
            new_content = pre + table_markdown + "\n\n---\n\n## 5. Review Summary" + post
            with open(REPORT_MD, "w", encoding="utf-8") as f:
                f.write(new_content)
            logger.info("Updated %s with multi-seed mean +- sd.", REPORT_MD)

    # Update plans/tasks/17R_review.md
    if TASKS_MD.exists():
        with open(TASKS_MD, "r", encoding="utf-8") as f:
            t_content = f.read()
        t_content = t_content.replace("Status: OPEN", "Status: DONE (2026-11-24, report: reports/2026-11-24_17R.md)")
        with open(TASKS_MD, "w", encoding="utf-8") as f:
            f.write(t_content)

    # Update reports/LOG.md
    now_date = datetime.date.today().isoformat()
    log_line = f"| {now_date} | 17R | DONE | Completed multi-seed evaluation (Seeds 101-103) for character diacritizer; Mean DER {mean_der_with:.2f} ± {sd_der_with:.2f}%; report reports/2026-11-24_17R.md. |\n"
    with open(LOG_MD, "a", encoding="utf-8") as f:
        f.write(log_line)

    git_checkpoint(
        f"Task 17R: Complete multi-seed evaluation (Mean DER {mean_der_with:.2f} +- {sd_der_with:.2f}%)",
        [REPORT_MD, TASKS_MD, LOG_MD]
    )


def main():
    parser = argparse.ArgumentParser(description="Run Task 17R Multi-Seed Training")
    parser.add_argument("--seeds", type=int, nargs="+", default=[102, 103], help="Seeds to train sequentially")
    parser.add_argument("--slice-hours", type=float, default=2.6, help="Slice duration (< 3h)")
    parser.add_argument("--total-hours", type=float, default=8.0, help="Total target budget per seed")
    parser.add_argument("--single-slice", action="store_true", help="Run only one slice instead of looping until done")
    args = parser.parse_args()

    for s in args.seeds:
        logger.info("=== Commencing Orchestration for Seed %d ===", s)
        if args.single_slice:
            run_seed_slice(seed=s, slice_budget_hours=args.slice_hours, total_budget_hours=args.total_hours)
        else:
            done = False
            while not done:
                done = run_seed_slice(seed=s, slice_budget_hours=args.slice_hours, total_budget_hours=args.total_hours)

    results = collect_seed_results()
    if len(results) == 3:
        update_17r_report_with_seeds(results)


if __name__ == "__main__":
    main()
