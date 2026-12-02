"""Automated orchestration runner for Task 08 - A5 Core 3-Seed Re-runs.

Runs the 4 arms across seeds 101, 102, 103 for exactly 5,001,216 words each:
- bpe8k_flat (s101, s102, s103)
- rp_flat (s101, s102, s103)
- bpe8k_pooled (s101, s102, s103)
- rp_pooled (s101, s102, s103)

After each run completes:
- Evaluates minimal pairs v2 on the final checkpoint.
- Updates reports/2026-11-12_08-A5.md with metrics.
- Commits and pushes progress to git.
"""

import json
import logging
import subprocess
import sys
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_a5_suite")

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
PROJECT_DIR = ROOT_DIR / "projects" / "arabic-lm"
VENV_PYTHON = PROJECT_DIR / ".venv" / "bin" / "python"

ARMS = ["bpe8k_flat", "rp_flat", "bpe8k_pooled", "rp_pooled"]
SEEDS = [101, 102, 103]
TRAIN_WORDS = 5001216
EVAL_WORDS = 200000
EVAL_INTERVAL = 500
GOLD_PAIRS = PROJECT_DIR / "data" / "gold" / "rp_pairs_dev_v2.jsonl"
REPORT_PATH = ROOT_DIR / "reports" / "2026-11-12_08-A5.md"


def run_command(cmd: list) -> None:
    logger.info("Executing: %s", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT_DIR))
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with return code {res.returncode}: {' '.join(cmd)}")


def update_report_row(arm: str, seed: int, words: int, dev_bpc: float, bpw: float, pairs_acc: float, peak_ram: float, status: str) -> None:
    if not REPORT_PATH.exists():
        return
    content = REPORT_PATH.read_text(encoding="utf-8")
    row_pattern = rf"\| `{arm}` \| {seed} \| [^\|]+ \| [^\|]+ \| [^\|]+ \| [^\|]+ \| [^\|]+ \| [^\|]+ \| [^\|]+ \|"
    ckpt_path = f"`checkpoints/a5/{arm}_s{seed}/summary.json`"
    new_row = f"| `{arm}` | {seed} | {ckpt_path} | {words:,} | {dev_bpc:.4f} | {bpw:.4f} | {pairs_acc:.2f}% | {peak_ram:.1f} MB | {status} |"
    
    if re.search(row_pattern, content):
        updated = re.sub(row_pattern, new_row, content)
        REPORT_PATH.write_text(updated, encoding="utf-8")
        logger.info("Updated report row for %s_s%d", arm, seed)


def run_single_arm_seed(arm: str, seed: int) -> None:
    run_name = f"{arm}_s{seed}"
    ckpt_dir = PROJECT_DIR / "results" / "checkpoints" / "a5" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    summary_file = ckpt_dir / "summary.json"
    latest_ckpt = ckpt_dir / "checkpoint_latest.pt"
    pairs_file = ckpt_dir / "rp_pairs_v2_eval.json"
    out_log = PROJECT_DIR / "results" / "a5" / f"{run_name}.jsonl"
    out_log.parent.mkdir(parents=True, exist_ok=True)
    config_file = PROJECT_DIR / "src" / "lm" / "configs" / f"{arm}.json"

    # Step 1: Train if not already completed
    need_train = True
    if summary_file.exists():
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                sdata = json.load(f)
            if sdata.get("words_seen") == TRAIN_WORDS:
                logger.info("Run %s already finished (%d words seen).", run_name, TRAIN_WORDS)
                need_train = False
        except Exception:
            need_train = True

    if need_train:
        logger.info("=== Starting training: %s ===", run_name)
        train_cmd = [
            str(VENV_PYTHON),
            str(PROJECT_DIR / "src" / "lm" / "train.py"),
            "--config", str(config_file),
            "--arm", run_name,
            "--train-words", str(TRAIN_WORDS),
            "--eval-words", str(EVAL_WORDS),
            "--eval-interval", str(EVAL_INTERVAL),
            "--seed", str(seed),
            "--checkpoint-dir", str(PROJECT_DIR / "results" / "checkpoints" / "a5"),
            "--out-log", str(out_log),
            "--checkpoint-interval-mins", "10.0",
            "--max-minutes", "9999.0",
            "--resume",
        ]
        run_command(train_cmd)

    # Step 2: Evaluate Minimal Pairs v2 if not already evaluated
    if not pairs_file.exists() and latest_ckpt.exists():
        logger.info("=== Evaluating Minimal Pairs v2: %s ===", run_name)
        pairs_cmd = [
            str(VENV_PYTHON),
            str(PROJECT_DIR / "src" / "eval_rp_pairs.py"),
            "--checkpoint", str(latest_ckpt),
            "--config", str(config_file),
            "--pairs-jsonl", str(GOLD_PAIRS),
            "--out-json", str(pairs_file),
        ]
        run_command(pairs_cmd)

    # Step 3: Extract metrics & update report
    if summary_file.exists() and pairs_file.exists():
        with open(summary_file, "r", encoding="utf-8") as f:
            sdata = json.load(f)
        with open(pairs_file, "r", encoding="utf-8") as f:
            pdata = json.load(f)

        words_seen = sdata.get("words_seen", 0)
        dev_bpc = sdata.get("final_dev_bpc", 0.0)
        unseen_bpw = sdata.get("unseen_dev_bpw", 0.0)
        peak_ram = sdata.get("peak_ram_mb", 0.0)
        if isinstance(pdata, list):
            pairs_dict = pdata[0] if pdata else {}
        else:
            pairs_dict = pdata
        pairs_acc = pairs_dict.get("acc_overall", 0.0)

        update_report_row(
            arm=arm,
            seed=seed,
            words=words_seen,
            dev_bpc=dev_bpc,
            bpw=unseen_bpw,
            pairs_acc=pairs_acc,
            peak_ram=peak_ram,
            status="DONE",
        )

        # Commit and push progress
        logger.info("Committing and pushing progress for %s...", run_name)
        subprocess.run(["git", "add", "-A"], cwd=str(ROOT_DIR))
        subprocess.run(["git", "commit", "-m", f"A5 progress: completed {run_name}"], cwd=str(ROOT_DIR))
        subprocess.run(["git", "push", "origin", "main"], cwd=str(ROOT_DIR))


def main():
    logger.info("Starting A5 Suite Execution across 4 arms and 3 seeds...")
    for arm in ARMS:
        for seed in SEEDS:
            logger.info("Processing arm=%s seed=%d...", arm, seed)
            run_single_arm_seed(arm, seed)
    logger.info("All 12 runs completed!")


if __name__ == "__main__":
    main()
