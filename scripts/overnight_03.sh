#!/bin/bash
# ==============================================================================
# overnight_03.sh: Chained Overnight Runs for Arabic LM (Tasks 03 - T6 through T9)
#
# Each job runs sequentially with timeout 3h, /usr/bin/time -v, and output redirected
# to logs/03_<job>.log.
# Failure or timeout of any job does NOT stop the script; the next job proceeds.
# ==============================================================================

set +e  # Continue even if a job exits with non-zero status

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="$REPO_ROOT/projects/arabic-lm/.venv/bin/python3"
LOG_DIR="$REPO_ROOT/projects/arabic-lm/logs"
mkdir -p "$LOG_DIR"
mkdir -p "$REPO_ROOT/projects/arabic-lm/results/smoke5m"
mkdir -p "$REPO_ROOT/projects/arabic-lm/results/checkpoints"

echo "=== STARTING OVERNIGHT BLOCK T6-T9 ==="
date

# ------------------------------------------------------------------------------
# T6: Noise Floor Runs (seeds 14 and 15, <= 40 min per run)
# Arms: bpe8k_flat, rp_pooled, bpe8k_pooled
# ------------------------------------------------------------------------------

echo "--- [T6] Running bpe8k_flat seed 14 ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/lm/train.py \
    --config projects/arabic-lm/src/lm/configs/bpe8k_flat.json \
    --seed 14 \
    --train-words 2000000 \
    --eval-words 200000 \
    --max-minutes 40 \
    --checkpoint-dir projects/arabic-lm/results/checkpoints/seeds/s14 \
    --out-log projects/arabic-lm/results/smoke/bpe8k_flat_s14.jsonl \
    > "$LOG_DIR/03_t6_bpe8k_flat_s14.log" 2>&1

echo "--- [T6] Running bpe8k_flat seed 15 ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/lm/train.py \
    --config projects/arabic-lm/src/lm/configs/bpe8k_flat.json \
    --seed 15 \
    --train-words 2000000 \
    --eval-words 200000 \
    --max-minutes 40 \
    --checkpoint-dir projects/arabic-lm/results/checkpoints/seeds/s15 \
    --out-log projects/arabic-lm/results/smoke/bpe8k_flat_s15.jsonl \
    > "$LOG_DIR/03_t6_bpe8k_flat_s15.log" 2>&1

echo "--- [T6] Running rp_pooled seed 14 ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/lm/train.py \
    --config projects/arabic-lm/src/lm/configs/rp_pooled.json \
    --seed 14 \
    --train-words 2000000 \
    --eval-words 200000 \
    --max-minutes 40 \
    --checkpoint-dir projects/arabic-lm/results/checkpoints/seeds/s14 \
    --out-log projects/arabic-lm/results/smoke/rp_pooled_s14.jsonl \
    > "$LOG_DIR/03_t6_rp_pooled_s14.log" 2>&1

echo "--- [T6] Running rp_pooled seed 15 ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/lm/train.py \
    --config projects/arabic-lm/src/lm/configs/rp_pooled.json \
    --seed 15 \
    --train-words 2000000 \
    --eval-words 200000 \
    --max-minutes 40 \
    --checkpoint-dir projects/arabic-lm/results/checkpoints/seeds/s15 \
    --out-log projects/arabic-lm/results/smoke/rp_pooled_s15.jsonl \
    > "$LOG_DIR/03_t6_rp_pooled_s15.log" 2>&1

echo "--- [T6] Running bpe8k_pooled seed 14 ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/lm/train.py \
    --config projects/arabic-lm/src/lm/configs/bpe8k_pooled.json \
    --seed 14 \
    --train-words 2000000 \
    --eval-words 200000 \
    --max-minutes 40 \
    --checkpoint-dir projects/arabic-lm/results/checkpoints/seeds/s14 \
    --out-log projects/arabic-lm/results/smoke/bpe8k_pooled_s14.jsonl \
    > "$LOG_DIR/03_t6_bpe8k_pooled_s14.log" 2>&1

echo "--- [T6] Running bpe8k_pooled seed 15 ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/lm/train.py \
    --config projects/arabic-lm/src/lm/configs/bpe8k_pooled.json \
    --seed 15 \
    --train-words 2000000 \
    --eval-words 200000 \
    --max-minutes 40 \
    --checkpoint-dir projects/arabic-lm/results/checkpoints/seeds/s15 \
    --out-log projects/arabic-lm/results/smoke/bpe8k_pooled_s15.jsonl \
    > "$LOG_DIR/03_t6_bpe8k_pooled_s15.log" 2>&1

# ------------------------------------------------------------------------------
# T7: Longer Smoke Runs (5M words, seed 13, <= 2h 50m per arm)
# ------------------------------------------------------------------------------

echo "--- [T7] Running bpe8k_flat 5M words ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/lm/train.py \
    --config projects/arabic-lm/src/lm/configs/bpe8k_flat.json \
    --seed 13 \
    --train-words 5000000 \
    --eval-words 200000 \
    --max-minutes 170 \
    --checkpoint-dir projects/arabic-lm/results/checkpoints/smoke5m \
    --out-log projects/arabic-lm/results/smoke5m/bpe8k_flat.jsonl \
    > "$LOG_DIR/03_t7_bpe8k_flat.log" 2>&1

echo "--- [T7] Running rp_pooled 5M words ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/lm/train.py \
    --config projects/arabic-lm/src/lm/configs/rp_pooled.json \
    --seed 13 \
    --train-words 5000000 \
    --eval-words 200000 \
    --max-minutes 170 \
    --checkpoint-dir projects/arabic-lm/results/checkpoints/smoke5m \
    --out-log projects/arabic-lm/results/smoke5m/rp_pooled.jsonl \
    > "$LOG_DIR/03_t7_rp_pooled.log" 2>&1

echo "--- [T7] Running bpe8k_pooled 5M words ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/lm/train.py \
    --config projects/arabic-lm/src/lm/configs/bpe8k_pooled.json \
    --seed 13 \
    --train-words 5000000 \
    --eval-words 200000 \
    --max-minutes 170 \
    --checkpoint-dir projects/arabic-lm/results/checkpoints/smoke5m \
    --out-log projects/arabic-lm/results/smoke5m/bpe8k_pooled.jsonl \
    > "$LOG_DIR/03_t7_bpe8k_pooled.log" 2>&1

echo "--- [T7] Generating 5M comparison chart ---"
"$PYTHON" projects/arabic-lm/src/plot_smoke5m.py

# ------------------------------------------------------------------------------
# T8: Root x Pattern Minimal-Pair Test
# ------------------------------------------------------------------------------

echo "--- [T8] Building RP minimal pairs ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/build_rp_pairs.py \
    > "$LOG_DIR/03_t8_build_rp_pairs.log" 2>&1

echo "--- [T8] Evaluating RP minimal pairs (T4 checkpoints) ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/eval_rp_pairs.py \
    --checkpoints-dir projects/arabic-lm/results/checkpoints \
    --out-json projects/arabic-lm/results/rp_pairs_eval_t4.json \
    > "$LOG_DIR/03_t8_eval_rp_pairs_t4.log" 2>&1

echo "--- [T8] Evaluating RP minimal pairs (T7 checkpoints) ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/eval_rp_pairs.py \
    --checkpoints-dir projects/arabic-lm/results/checkpoints/smoke5m \
    --out-json projects/arabic-lm/results/rp_pairs_eval_t7.json \
    > "$LOG_DIR/03_t8_eval_rp_pairs_t7.log" 2>&1

# ------------------------------------------------------------------------------
# T9: Unseen Words By Type Analysis
# ------------------------------------------------------------------------------

echo "--- [T9] Evaluating unseen words by type (T4 checkpoints) ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/eval_unseen_types.py \
    --checkpoints-dir projects/arabic-lm/results/checkpoints \
    --out-summary projects/arabic-lm/results/unseen_types_summary_t4.json \
    > "$LOG_DIR/03_t9_eval_unseen_types_t4.log" 2>&1

echo "--- [T9] Evaluating unseen words by type (T7 checkpoints) ---"
timeout 3h /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/eval_unseen_types.py \
    --checkpoints-dir projects/arabic-lm/results/checkpoints/smoke5m \
    --out-summary projects/arabic-lm/results/unseen_types_summary_t7.json \
    > "$LOG_DIR/03_t9_eval_unseen_types_t7.log" 2>&1

echo "=== OVERNIGHT BLOCK T6-T9 FINISHED ==="
date
