#!/bin/bash
# ==============================================================================
# smoke_t4.sh: Execute Task 03 - T4 Smoke Runs across 5 Arms
# ==============================================================================

set +e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="$REPO_ROOT/projects/arabic-lm/.venv/bin/python3"
LOG_DIR="$REPO_ROOT/projects/arabic-lm/logs"
SMOKE_DIR="$REPO_ROOT/projects/arabic-lm/results/smoke"
mkdir -p "$LOG_DIR"
mkdir -p "$SMOKE_DIR"

ARMS=("bpe8k_flat" "morphbpe8k_flat" "rp_flat" "rp_pooled" "bpe8k_pooled")

echo "=== STARTING T4 SMOKE RUNS (5 ARMS) ==="
date

for arm in "${ARMS[@]}"; do
    echo "--- Running $arm (seed 13, 2M words, max 40 mins) ---"
    date
    /usr/bin/time -v "$PYTHON" projects/arabic-lm/src/lm/train.py \
        --config "projects/arabic-lm/src/lm/configs/${arm}.json" \
        --seed 13 \
        --train-words 2000000 \
        --eval-words 200000 \
        --eval-interval 200 \
        --max-minutes 40 \
        --out-log "$SMOKE_DIR/${arm}.jsonl" \
        > "$LOG_DIR/03_t4_${arm}.log" 2>&1
    echo "--- Finished $arm with exit code $? ---"
done

echo "=== ALL 5 ARMS FINISHED ==="
date

echo "--- Generating dev_bpc.png chart ---"
"$PYTHON" projects/arabic-lm/src/plot_smoke.py

