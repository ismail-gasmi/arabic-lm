"""Execution and Orchestration Runner for Task 11 Step B2.

Runs the 5 arms across 3 seeds (15 runs total) per Task 11 specifications:
- Arms: bpe8k_flat_v2, rp_flat_v2, rp_flat_state, rp_flat_aux, rp_flat_state_aux
- Order: Seed 101 for all arms first, then 102, then 103
- Train words: Exactly 5,000,000 words across all arms
- Dev words: Exactly 200,000 words
- Evaluates: Dev BPC, In-context Unseen BPW Group (i), Minimal Pairs v2 (a+b),
  Structure Pairs (g1, g2, g3, overall), Words/sec, ms/1000 words inference.
- Commits and pushes progress after each arm and seed.
"""

import argparse
import datetime
import json
import logging
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent.parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.unseen_scoring import compare_arms

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_b2_suite")

ARMS = [
    "bpe8k_flat_v2",
    "rp_flat_v2",
    "rp_flat_state",
    "rp_flat_aux",
    "rp_flat_state_aux",
]

SEEDS = [101, 102, 103]


def run_command(cmd: List[str], env: Optional[Dict[str, str]] = None) -> None:
    logger.info("Executing: %s", " ".join(cmd))
    res = subprocess.run(cmd, env=env, check=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}")


def git_commit_and_push(commit_msg: str, files_to_add: List[Path]) -> None:
    """Commit specific files and push to remote."""
    try:
        add_cmd = ["git", "add"] + [str(f) for f in files_to_add if f.exists()]
        subprocess.run(add_cmd, cwd=REPO_ROOT, check=True)
        # Check if anything is staged
        staged_check = subprocess.run(["git", "diff", "--staged", "--quiet"], cwd=REPO_ROOT)
        if staged_check.returncode != 0:
            # Commit
            subprocess.run(["git", "commit", "-m", commit_msg], cwd=REPO_ROOT, check=True)
            # Rebase pull in case remote has new commits, then push
            subprocess.run(["git", "pull", "--rebase", "origin", "main"], cwd=REPO_ROOT, check=True)
            subprocess.run(["git", "push", "origin", "main"], cwd=REPO_ROOT, check=True)
            logger.info("Git commit and push succeeded: %s", commit_msg)
        else:
            logger.info("No staged changes to commit for: %s", commit_msg)
    except Exception as e:
        logger.warning("Git commit/push encountered non-fatal error: %s", e)


def update_report_table(report_path: Path, seed: int, arm_results: Dict[str, Dict[str, Any]]) -> None:
    """Update markdown report with completed arm results."""
    if not report_path.exists():
        return

    with open(report_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Format table for the seed
    header = f"### 2.{seed - 100} Seed {seed} Results Table\n\n"
    table = (
        "| Arm | Words Seen | Dev BPC | In-Context BPW (Unseen Grp i) | Pairs v2 (a+b) | Struct Pairs (Overall) | g1 (ال) | g2 (Gender) | g3 (جر+verb) | Words/s (Train) | ms/1k words (Inf) | Peak RAM |\n"
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n"
    )

    for arm in ARMS:
        key = f"{arm}_s{seed}"
        if key in arm_results:
            res = arm_results[key]
            summary = res.get("summary", {})
            eval_res = res.get("eval", {})

            words_seen = summary.get("words_seen", 5000000)
            dev_bpc = eval_res.get("dev_bpc", summary.get("final_dev_bpc", 0.0))
            unseen_bpw = eval_res.get("unseen_group_i", {}).get("unseen_bpw", 0.0)
            pairs_v2 = eval_res.get("rp_pairs_v2", {}).get("overall_ab", {}).get("accuracy_pct", 0.0)
            struct_pairs = eval_res.get("struct_pairs", {})
            s_overall = struct_pairs.get("overall", {}).get("accuracy_pct", 0.0)
            s_g1 = struct_pairs.get("g1_al_gate", {}).get("accuracy_pct", 0.0)
            s_g2 = struct_pairs.get("g2_gender_agreement", {}).get("accuracy_pct", 0.0)
            s_g3 = struct_pairs.get("g3_jar_verb", {}).get("accuracy_pct", 0.0)
            wps = summary.get("words_per_sec", 0.0)
            ms_1k = eval_res.get("inference_latency", {}).get("ms_per_1000_words", 0.0)
            peak_ram = summary.get("peak_ram_mb", 0.0)

            row = (
                f"| `{arm}` | {words_seen:,} | {dev_bpc:.4f} | {unseen_bpw:.4f} | "
                f"{pairs_v2:.2f}% | {s_overall:.2f}% | {s_g1:.2f}% | {s_g2:.2f}% | {s_g3:.2f}% | "
                f"{wps:.1f} | {ms_1k:.2f} ms | {peak_ram:.1f} MB |\n"
            )
            table += row

    # Replace or append table
    seed_tag = f"<!-- SEED_{seed}_TABLE -->"
    if seed_tag in content:
        parts = content.split(seed_tag)
        new_content = parts[0] + seed_tag + "\n" + header + table + "\n" + seed_tag + parts[2]
    else:
        new_content = content + f"\n\n{seed_tag}\n" + header + table + f"\n{seed_tag}\n"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(new_content)
    logger.info("Updated report table for Seed %d in %s", seed, report_path)


def run_arm(arm: str, seed: int, python_exe: str, device: str = "cpu") -> Dict[str, Any]:
    """Train and evaluate one arm for one seed."""
    arm_key = f"{arm}_s{seed}"
    logger.info("==================================================")
    logger.info("Starting Run: Arm = %s | Seed = %d", arm_key, seed)
    logger.info("==================================================")

    config_path = SRC_DIR / "lm" / "configs" / f"{arm}.json"
    ckpt_dir = REPO_ROOT / "projects" / "arabic-lm" / "results" / "checkpoints" / "b2" / arm_key
    ckpt_file = ckpt_dir / "checkpoint_latest.pt"
    summary_file = ckpt_dir / "summary.json"
    eval_file = ckpt_dir / "eval_b2.json"
    log_file = REPO_ROOT / "projects" / "arabic-lm" / "results" / "smoke" / "b2" / f"{arm_key}.jsonl"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)

    # 1. Train if not already completed to 5,000,000 words
    need_train = True
    if summary_file.exists():
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                s_data = json.load(f)
            if s_data.get("words_seen") == 5000000 and ckpt_file.exists():
                logger.info("Summary exists with 5M words seen. Skipping training.")
                need_train = False
        except Exception:
            need_train = True

    if need_train:
        train_cmd = [
            python_exe,
            str(SRC_DIR / "lm" / "train.py"),
            "--config", str(config_path),
            "--arm", arm_key,
            "--seed", str(seed),
            "--train-words", "5000000",
            "--eval-words", "200000",
            "--eval-interval", "2000",
            "--max-minutes", "9999",
            "--batch-size", "16",
            "--grad-accum-steps", "4",
            "--checkpoint-dir", str(REPO_ROOT / "projects" / "arabic-lm" / "results" / "checkpoints" / "b2"),
            "--out-log", str(log_file),
            "--device", device,
        ]
        run_command(train_cmd, env=env)

    # 2. Evaluate if not already evaluated
    if not eval_file.exists():
        eval_cmd = [
            python_exe,
            str(SRC_DIR / "eval_b2_suite.py"),
            "--checkpoint", str(ckpt_file),
            "--config", str(config_path),
            "--out-json", str(eval_file),
            "--device", device,
        ]
        run_command(eval_cmd, env=env)

    # Load results
    with open(summary_file, "r", encoding="utf-8") as f:
        summary_data = json.load(f)
    with open(eval_file, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    return {
        "arm": arm_key,
        "summary": summary_data,
        "eval": eval_data,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Task 11 Step B2 5-Arm x 3-Seed Suite.")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, help="Seeds to run (default: 101 102 103)")
    parser.add_argument("--arms", nargs="+", type=str, default=ARMS, help="Arms to run")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    args = parser.parse_args()

    python_exe = sys.executable
    report_path = REPO_ROOT / "reports" / "2026-11-13_11-B2.md"

    for seed in args.seeds:
        seed_results: Dict[str, Dict[str, Any]] = {}
        arm_bits: Dict[str, Dict[str, float]] = {}

        for arm in args.arms:
            arm_key = f"{arm}_s{seed}"
            res = run_arm(arm=arm, seed=seed, python_exe=python_exe, device=args.device)
            seed_results[arm_key] = res
            if "occurrence_bits" in res["eval"]:
                arm_bits[arm_key] = res["eval"]["occurrence_bits"]

            # Update report after each arm
            update_report_table(report_path, seed, seed_results)

            # Git commit and push checkpoint summary + report
            ckpt_dir = REPO_ROOT / "projects" / "arabic-lm" / "results" / "checkpoints" / "b2" / arm_key
            files_to_push = [
                report_path,
                ckpt_dir / "summary.json",
                ckpt_dir / "eval_b2.json",
                ckpt_dir / "unseen_occurrences.json",
            ]
            dev_bpc = res["eval"].get("dev_bpc", 0.0)
            pairs_ab = res["eval"].get("rp_pairs_v2", {}).get("overall_ab", {}).get("accuracy_pct", 0.0)
            commit_msg = f"Task 11 B2: Complete {arm_key} (dev BPC {dev_bpc:.4f}, pairs {pairs_ab:.2f}%)"
            git_commit_and_push(commit_msg, files_to_push)

        # After all arms for this seed complete, compute common intersection BPW
        if len(arm_bits) == len(args.arms):
            cmp = compare_arms(arm_bits)
            cmp_file = REPO_ROOT / "projects" / "arabic-lm" / "results" / "checkpoints" / "b2" / f"compare_arms_s{seed}.json"
            with open(cmp_file, "w", encoding="utf-8") as f:
                json.dump(cmp, f, indent=2)
            logger.info("Seed %d compare_arms (common intersection N=%d): %s", seed, cmp["n_common"], cmp["arms"])

            # Save and push compare_arms
            git_commit_and_push(
                f"Task 11 B2: Seed {seed} common intersection compare_arms (N={cmp['n_common']})",
                [cmp_file, report_path],
            )

    # Check if all runs across all seeds are complete and aggregate
    aggregate_and_finalize(report_path)


def compute_metric_stats(values: List[float]) -> Dict[str, float]:
    """Compute mean, stdev, min, and max."""
    mean_val = statistics.mean(values)
    sd_val = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "mean": mean_val,
        "sd": sd_val,
        "min": min(values),
        "max": max(values),
    }


def evaluate_decision_rule(
    x_vals: List[float],
    y_vals: List[float],
    higher_is_better: bool = False,
) -> Dict[str, Any]:
    """Evaluate Task 11 pre-registered decision rule:
    mean difference > 2 * max(sd_x, sd_y) and same sign for all 3 seeds.
    """
    mean_x = statistics.mean(x_vals)
    mean_y = statistics.mean(y_vals)
    sd_x = statistics.stdev(x_vals) if len(x_vals) > 1 else 0.0
    sd_y = statistics.stdev(y_vals) if len(y_vals) > 1 else 0.0
    diff_mean = mean_x - mean_y
    max_sd = max(sd_x, sd_y)
    threshold = 2.0 * max_sd

    diffs = [x - y for x, y in zip(x_vals, y_vals)]
    all_pos = all(d > 0 for d in diffs)
    all_neg = all(d < 0 for d in diffs)
    same_sign = all_pos or all_neg
    large_diff = abs(diff_mean) > threshold

    is_met = large_diff and same_sign

    # Direction of win
    if higher_is_better:
        beneficial = diff_mean > 0
    else:
        beneficial = diff_mean < 0

    return {
        "mean_x": mean_x,
        "sd_x": sd_x,
        "mean_y": mean_y,
        "sd_y": sd_y,
        "diff_mean": diff_mean,
        "threshold": threshold,
        "diffs": diffs,
        "large_diff": large_diff,
        "same_sign": same_sign,
        "is_met": is_met,
        "beneficial": beneficial,
    }


def aggregate_and_finalize(report_path: Path) -> None:
    """Aggregate 5x3 runs across all seeds, format summary table, evaluate decision rule, and update task/log."""
    b2_dir = REPO_ROOT / "projects" / "arabic-lm" / "results" / "checkpoints" / "b2"

    # Check that all 15 runs exist
    all_data: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        for seed in SEEDS:
            arm_key = f"{arm}_s{seed}"
            eval_file = b2_dir / arm_key / "eval_b2.json"
            summary_file = b2_dir / arm_key / "summary.json"
            if not eval_file.exists() or not summary_file.exists():
                logger.info("Not all 15 runs are complete yet (missing %s). Skipping final aggregation.", arm_key)
                return
            with open(eval_file, "r", encoding="utf-8") as f:
                ev = json.load(f)
            with open(summary_file, "r", encoding="utf-8") as f:
                sm = json.load(f)
            all_data[arm_key] = {"eval": ev, "summary": sm}

    logger.info("All 15 runs present! Computing 5 x 3 aggregate summary...")

    # Metrics dictionary per arm: arm -> metric -> list of 3 values
    metrics_per_arm: Dict[str, Dict[str, List[float]]] = {arm: {} for arm in ARMS}
    metric_keys = [
        "dev_bpc",
        "unseen_bpw",
        "pairs_v2",
        "struct_overall",
        "struct_g1",
        "struct_g2",
        "struct_g3",
        "words_per_sec",
        "ms_1k_words",
    ]
    for arm in ARMS:
        for m in metric_keys:
            metrics_per_arm[arm][m] = []

        for seed in SEEDS:
            arm_key = f"{arm}_s{seed}"
            ev = all_data[arm_key]["eval"]
            sm = all_data[arm_key]["summary"]

            metrics_per_arm[arm]["dev_bpc"].append(ev.get("dev_bpc", sm.get("final_dev_bpc", 0.0)))
            metrics_per_arm[arm]["unseen_bpw"].append(ev.get("unseen_group_i", {}).get("unseen_bpw", 0.0))
            metrics_per_arm[arm]["pairs_v2"].append(ev.get("rp_pairs_v2", {}).get("overall_ab", {}).get("accuracy_pct", 0.0))
            metrics_per_arm[arm]["struct_overall"].append(ev.get("struct_pairs", {}).get("overall", {}).get("accuracy_pct", 0.0))
            metrics_per_arm[arm]["struct_g1"].append(ev.get("struct_pairs", {}).get("g1_al_gate", {}).get("accuracy_pct", 0.0))
            metrics_per_arm[arm]["struct_g2"].append(ev.get("struct_pairs", {}).get("g2_gender_agreement", {}).get("accuracy_pct", 0.0))
            metrics_per_arm[arm]["struct_g3"].append(ev.get("struct_pairs", {}).get("g3_jar_verb", {}).get("accuracy_pct", 0.0))
            metrics_per_arm[arm]["words_per_sec"].append(sm.get("words_per_sec", 0.0))
            metrics_per_arm[arm]["ms_1k_words"].append(ev.get("inference_latency", {}).get("ms_per_1000_words", 0.0))

    # Format 5x3 Table
    table_lines = [
        "| Arm | Dev BPC | In-Context BPW (Grp i) | Pairs v2 (a+b) | Struct Pairs (Overall) | g1 (ال) | g2 (Gender) | g3 (جر+verb) | Train w/s | Inf ms/1k words |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for arm in ARMS:
        def fmt(m: str) -> str:
            st = compute_metric_stats(metrics_per_arm[arm][m])
            return f"{st['mean']:.4f} ± {st['sd']:.4f} [{st['min']:.4f}, {st['max']:.4f}]"

        def fmt_pct(m: str) -> str:
            st = compute_metric_stats(metrics_per_arm[arm][m])
            return f"{st['mean']:.2f}% ± {st['sd']:.2f}% [{st['min']:.2f}%, {st['max']:.2f}%]"

        def fmt_speed(m: str) -> str:
            st = compute_metric_stats(metrics_per_arm[arm][m])
            return f"{st['mean']:.1f} ± {st['sd']:.1f}"

        row = (
            f"| `{arm}` | {fmt('dev_bpc')} | {fmt('unseen_bpw')} | {fmt_pct('pairs_v2')} | "
            f"{fmt_pct('struct_overall')} | {fmt_pct('struct_g1')} | {fmt_pct('struct_g2')} | {fmt_pct('struct_g3')} | "
            f"{fmt_speed('words_per_sec')} | {fmt_speed('ms_1k_words')} |"
        )
        table_lines.append(row)

    table_md = "\n".join(table_lines) + "\n"

    # Evaluate Decision Rules
    comparisons = [
        ("rp_flat_v2", "bpe8k_flat_v2", "rp_flat_v2 vs bpe8k_flat_v2"),
        ("rp_flat_state", "rp_flat_v2", "rp_flat_state vs rp_flat_v2"),
        ("rp_flat_aux", "rp_flat_v2", "rp_flat_aux vs rp_flat_v2"),
        ("rp_flat_state_aux", "rp_flat_v2", "rp_flat_state_aux vs rp_flat_v2"),
    ]

    decision_lines = [
        "| Comparison | Metric | Direction | Diff of Means | Threshold (2*max SD) | Seed Diffs (101, 102, 103) | Status |",
        "|---|---|:---:|:---:|:---:|:---:|:---:|",
    ]

    metric_configs = [
        ("dev_bpc", "Dev BPC", False),
        ("unseen_bpw", "Unseen BPW (Grp i)", False),
        ("pairs_v2", "Pairs v2 (a+b)", True),
        ("struct_overall", "Struct Pairs (Overall)", True),
        ("struct_g1", "Struct g1 (ال)", True),
        ("struct_g2", "Struct g2 (Gender)", True),
        ("struct_g3", "Struct g3 (جر+verb)", True),
    ]

    for arm_x, arm_y, comp_title in comparisons:
        for m_key, m_name, higher_better in metric_configs:
            x_vals = metrics_per_arm[arm_x][m_key]
            y_vals = metrics_per_arm[arm_y][m_key]
            dec = evaluate_decision_rule(x_vals, y_vals, higher_is_better=higher_better)

            status_str = "**MET**" if dec["is_met"] else "NOT MET"
            diff_str = f"{dec['diff_mean']:+.4f}"
            thresh_str = f"{dec['threshold']:.4f}"
            seeds_str = f"[{dec['diffs'][0]:+.4f}, {dec['diffs'][1]:+.4f}, {dec['diffs'][2]:+.4f}]"
            dir_str = ("Better" if dec["beneficial"] else "Worse") if dec["is_met"] else "Tie/Inconclusive"

            decision_lines.append(
                f"| `{comp_title}` | {m_name} | {dir_str} | {diff_str} | {thresh_str} | {seeds_str} | {status_str} |"
            )

    decisions_md = "\n".join(decision_lines) + "\n"

    # Read and update report file
    with open(report_path, "r", encoding="utf-8") as f:
        rep_content = f.read()

    # Update Status: IN PROGRESS -> DONE
    rep_content = rep_content.replace("Status: IN PROGRESS", "Status: DONE")

    # Replace Section 3 and Section 3.1
    sec3_header = "## 3. Aggregate 5 × 3 Statistical Summary\n\n"
    sec3_content = (
        sec3_header
        + table_md
        + "\n### 3.1 Pre-Registered Decisions (MET / NOT MET)\n\n"
        + decisions_md
        + "\n"
    )

    if "## 3. Aggregate 5 × 3 Statistical Summary" in rep_content:
        pre_sec3 = rep_content.split("## 3. Aggregate 5 × 3 Statistical Summary")[0]
        rep_content = pre_sec3 + sec3_content
    else:
        rep_content += "\n" + sec3_content

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(rep_content)
    logger.info("Updated %s with aggregate 5x3 table and decisions.", report_path)

    # Update Task 11 file status
    task_file = REPO_ROOT / "plans" / "tasks" / "11_arabic_structure_into_model.md"
    if task_file.exists():
        with open(task_file, "r", encoding="utf-8") as f:
            t_content = f.read()
        target_b2 = "## B2. Runs: 5 arms × 3 seeds, equal words\nStatus: OPEN"
        if target_b2 in t_content:
            t_content = t_content.replace(target_b2, "## B2. Runs: 5 arms × 3 seeds, equal words\nStatus: DONE")
            with open(task_file, "w", encoding="utf-8") as f:
                f.write(t_content)
            logger.info("Updated Task 11 Step B2 status to DONE.")

    # Append to reports/LOG.md
    log_file = REPO_ROOT / "reports" / "LOG.md"
    if log_file.exists():
        today_str = datetime.date.today().isoformat()
        log_line = f"| {today_str} | 11-B2 | DONE | Completed 5 arms x 3 seeds suite (15 runs): pre-registered metrics, decision rules, and structure comparisons. |\n"
        with open(log_file, "r", encoding="utf-8") as f:
            log_content = f.read()
        if "11-B2" not in log_content:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(log_line)
            logger.info("Appended 11-B2 completion line to %s", log_file)

    # Git commit and push final results
    git_commit_and_push(
        "Task 11 B2: Complete 5 arms x 3 seeds evaluation and decision rule analysis",
        [report_path, task_file, log_file],
    )


if __name__ == "__main__":
    main()
