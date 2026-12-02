#!/usr/bin/env bash
# run_t6_remaining.sh: Runs Arm C, full evaluation, and cluster plots after Arm B completes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_PYTHON="$PROJECT_ROOT/.venv/bin/python"

echo "=== Step 1: Training Arm C (Operator) on 2M words ==="
$VENV_PYTHON "$SCRIPT_DIR/lm/train.py" \
  --config "$SCRIPT_DIR/lm/configs/t6_arm_c.json" \
  --train-words 2000000 \
  --eval-words 200000 \
  --eval-interval 200 \
  --max-minutes 40 \
  --checkpoint-dir "$PROJECT_ROOT/results/checkpoints" \
  --out-log "$PROJECT_ROOT/results/t6/t6_arm_c_operator.jsonl"

echo "=== Step 2: Running Full Evaluation Suite (Dev BPC, Unseen Group (i), Minimal Pairs, Analogies) ==="
$VENV_PYTHON "$SCRIPT_DIR/eval_t6_all.py" \
  --arms \
    ArmA:"$SCRIPT_DIR/lm/configs/t6_arm_a.json":"$PROJECT_ROOT/results/checkpoints/t6_arm_a_free/checkpoint_latest.pt" \
    ArmB:"$SCRIPT_DIR/lm/configs/t6_arm_b.json":"$PROJECT_ROOT/results/checkpoints/t6_arm_b_features/checkpoint_latest.pt" \
    ArmC:"$SCRIPT_DIR/lm/configs/t6_arm_c.json":"$PROJECT_ROOT/results/checkpoints/t6_arm_c_operator/checkpoint_latest.pt" \
  --out-json "$PROJECT_ROOT/results/t6/eval_summary.json"

echo "=== Step 3: Generating 2D Pattern Cluster Plots ==="
$VENV_PYTHON "$SCRIPT_DIR/plot_pattern_clusters.py" \
  --checkpoints \
    ArmA:"$SCRIPT_DIR/lm/configs/t6_arm_a.json":"$PROJECT_ROOT/results/checkpoints/t6_arm_a_free/checkpoint_latest.pt":"$PROJECT_ROOT/data/tokenizers/rp_tokenizer" \
    ArmB:"$SCRIPT_DIR/lm/configs/t6_arm_b.json":"$PROJECT_ROOT/results/checkpoints/t6_arm_b_features/checkpoint_latest.pt":"$PROJECT_ROOT/data/tokenizers/rp_tokenizer" \
    ArmC:"$SCRIPT_DIR/lm/configs/t6_arm_c.json":"$PROJECT_ROOT/results/checkpoints/t6_arm_c_operator/checkpoint_latest.pt":"$PROJECT_ROOT/data/tokenizers/rp_tokenizer" \
  --out-plot "$PROJECT_ROOT/results/t6/pattern_clusters.png"

echo "=== All T6 Runs & Evaluations Completed Successfully ==="
