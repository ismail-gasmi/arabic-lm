#!/usr/bin/env bash
# Runner for Task 04 - T3: Parameter Scaling ("Smaller Model" Test)
set -eo pipefail

VENV="projects/arabic-lm/.venv/bin/python"
CONFIGS_DIR="projects/arabic-lm/src/lm/configs"
RESULTS_DIR="projects/arabic-lm/results/scaling"
CKPT_DIR="projects/arabic-lm/results/checkpoints/scaling"
LOGS_DIR="logs/scaling"

mkdir -p "$RESULTS_DIR" "$CKPT_DIR" "$LOGS_DIR"

echo "=== STARTING TASK 04 - T3 PARAMETER SCALING RUNS ==="
echo "Date: $(date)"

# Order of runs: fastest to heaviest
# 1. bpe8k_flat_05m
# 2. bpe8k_flat_2m
# 3. bpe8k_flat_4m
# 4. rp_pooled_05m
# 5. rp_pooled_2m

ARMS=(
    "bpe8k_flat_05m"
    "bpe8k_flat_2m"
    "bpe8k_flat_4m"
    "rp_pooled_05m"
    "rp_pooled_2m"
)

# Max minutes per arm
declare -A MAX_MINS=(
    ["bpe8k_flat_05m"]=45
    ["bpe8k_flat_2m"]=90
    ["bpe8k_flat_4m"]=150
    ["rp_pooled_05m"]=90
    ["rp_pooled_2m"]=170
)

for arm in "${ARMS[@]}"; do
    cfg="$CONFIGS_DIR/${arm}.json"
    arm_ckpt_dir="$CKPT_DIR/$arm"
    out_log="$RESULTS_DIR/${arm}.jsonl"
    run_log="$LOGS_DIR/${arm}_run.log"
    max_min="${MAX_MINS[$arm]}"

    echo "--- Launching Arm: $arm (max: ${max_min}m) ---"
    date

    mkdir -p "$arm_ckpt_dir"

    /usr/bin/time -v "$VENV" projects/arabic-lm/src/lm/train.py \
        --config "$cfg" \
        --device cpu \
        --train-words 5000000 \
        --eval-words 200000 \
        --eval-interval 200 \
        --checkpoint-dir "$arm_ckpt_dir" \
        --max-minutes "$max_min" \
        --out-log "$out_log" \
        --seed 13 > "$run_log" 2>&1 || {
            echo "Arm $arm exited with code $? (check $run_log)"
        }

    echo "Finished $arm at $(date)"
done

echo "=== ALL T3 SCALING RUNS COMPLETED ==="
date
