#!/usr/bin/env bash

set -euo pipefail

# =========================================================
# Configuration
# =========================================================

CHECKPOINT="logs/flow-guided-deformable-conv-recurrent-schsteps/FlexibleRecurrentVideoSR/2026-12-21/03-32-14/"

DATASET="DAVIS"
GPU=1

RUN_ID=$(date +%Y-%m-%d_%H-%M-%S)

OUTPUT_ROOT="logs/experiments/flexible_spynet/baseline/DAVIS/$RUN_ID"

# =========================================================
# Variants
# =========================================================

VARIANTS=(
    original
    full

    half
    quarter
    eighth

    compact_half_4l_coarse
    compact_half_4l_fine
    compact_half_3l_coarse
    compact_half_3l_fine
    compact_half_2l
    compact_quarter_3l

    half_4l
    half_3l
    quarter_3l
    quarter_2l

    external_half
    external_quarter
)

# Use CLI arguments as variants if provided.
if [[ $# -gt 0 ]]; then
    VARIANTS=("$@")
fi

# =========================================================
# Evaluation
# =========================================================

mkdir -p "$OUTPUT_ROOT"

run_test() {
    local variant="$1"
    local output_dir="$OUTPUT_ROOT/$variant"

    local extra_args=()

    if [[ "$variant" != "original" ]]; then
        extra_args+=("+flownet_override=$variant")
    fi

    echo "========================================"
    echo "Dataset:    $DATASET"
    echo "Variant:    $variant"
    echo "GPU:        $GPU"
    echo "Checkpoint: $CHECKPOINT"
    echo "Output:     $output_dir"
    echo "========================================"

    uv run --no-sync --locked python main.py \
        +mode=test \
        checkpoint="$CHECKPOINT" \
        checkpoint_mode=last \
        dataset.dataname="$DATASET" \
        dataset.num_folders=4 \
        dataset.sequences_per_folder=30 \
        dataset.seq_len=15 \
        "trainer.devices=[$GPU]" \
        path=jlserver \
        +test_isolated_output=true \
        "hydra.run.dir=$output_dir" \
        "${extra_args[@]}"
}

export -f run_test

export CHECKPOINT
export DATASET
export GPU
export OUTPUT_ROOT

export SHELL=/bin/bash

parallel \
    --line-buffer \
    --tag \
    --halt soon,fail=1 \
    --joblog "$OUTPUT_ROOT/parallel_joblog.tsv" \
    -j 1 \
    run_test {} \
    ::: "${VARIANTS[@]}"

echo "========================================"
echo "Evaluations completed"
echo "Results: $OUTPUT_ROOT"
echo "========================================"
