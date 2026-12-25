#!/usr/bin/env bash
set -euo pipefail

# This launcher is intentionally fixed to the all-view mean retrieval setup.
export RETRIEVAL_ORDER=mean_first
export STAGE1_METHOD=dense
export STAGE2_SCORER=mean_views_with_whole
export STAGE2_SCORERS=
export VIEW_SELECTION_MODE=all
export USE_HIERARCHICAL_VIEWS=true
export VIEW_SELECTION_SAMPLING_POLICY=legacy
export STOP_AFTER_STAGE2=false

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/view_selection_sampling_policy.sh"

# The default generated-image prior route uses the GPU generated-image entry.
# Explicit dataset_image_* modes retain compatibility with the original entry.
# Generated-prior example overrides:
# DATASETS="flickr coco llava remuq" MODEL_FAMILIES="qwen25" \
#   RERANK_PRIOR_IMAGE_MODEL_PATH=/path/to/generator \
#   bash scripts/three_stage_retrieval_pipeline_multiview_image_prior.sh
# Multiple generators can be supplied with RERANK_PRIOR_IMAGE_MODEL_PATHS.
# Legacy dataset-image example:
# RERANK_PRIOR_MODE=dataset_image_precomputed RERANK_PRIOR_SOURCE=laion \
#   RERANK_PRIOR_SOURCE_LIMIT=1000 DATASETS=flickr \
#   bash scripts/three_stage_retrieval_pipeline_multiview_image_prior.sh
export PYTHON_BIN="${PYTHON_BIN:-/opt/conda/envs/mllm_retrieval/bin/python}"
export DEEPSPEED_BIN="${DEEPSPEED_BIN:-/opt/conda/envs/mllm_retrieval/bin/deepspeed}"
export DATASETS="${DATASETS:-flickr llava remuq}"
if [[ -z "${MODEL_FAMILY:-}" && -z "${MODEL_FAMILIES:-}" ]]; then
    export MODEL_FAMILY=llava_mistral
fi
export QUERY_TYPE="${QUERY_TYPE:-image}"
export RERANK_TEMPLATE="${RERANK_TEMPLATE:-what_caption_generation}"
export MODIFY_TYPE="${MODIFY_TYPE:-modify_single}"
export RERANK_PRIOR_MODE="${RERANK_PRIOR_MODE:-generated_image_precomputed}"
export RERANK_PRIOR_MODE="${RERANK_PRIOR_MODE,,}"
export RERANK_PRIOR_EXAMPLE_MODE="${RERANK_PRIOR_EXAMPLE_MODE:-fixed}"
export RERANK_PRIOR_EXAMPLES="${RERANK_PRIOR_EXAMPLES:-2}"
export RERANK_PRIOR_AVERAGE_EXAMPLES="${RERANK_PRIOR_AVERAGE_EXAMPLES:-0}"
export RERANK_PRIOR_AVERAGE_SWEEP="${RERANK_PRIOR_AVERAGE_SWEEP:-false}"
export RERANK_PRIOR_EXAMPLE_MAX_TOKENS="${RERANK_PRIOR_EXAMPLE_MAX_TOKENS:-0}"
export RERANK_PRIOR_SEED="${RERANK_PRIOR_SEED:-42}"

case "$RERANK_PRIOR_MODE" in
    generated_image_precomputed|generated_image_online|text_only)
        target_launcher="three_stage_retrieval_pipeline_multiview_generated_image_prior.sh"
        ;;
    dataset_image_precomputed|dataset_image_online)
        # Backward compatibility for the original dataset-image prior entry.
        export RERANK_PRIOR_SOURCE="${RERANK_PRIOR_SOURCE:-auto}"
        export RERANK_PRIOR_SOURCE_ROOT="${RERANK_PRIOR_SOURCE_ROOT-}"
        export RERANK_PRIOR_SOURCE_LIMIT="${RERANK_PRIOR_SOURCE_LIMIT:-1000}"
        target_launcher="three_stage_retrieval_pipeline_multiview.sh"
        ;;
    *)
        echo "Unsupported RERANK_PRIOR_MODE for image-prior launcher: ${RERANK_PRIOR_MODE}" >&2
        exit 2
        ;;
esac

if [[ "$PYTHON_BIN" == */* ]]; then
    [[ -x "$PYTHON_BIN" ]] || { echo "Python executable not found: $PYTHON_BIN" >&2; exit 2; }
else
    command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
        echo "Python executable not found: $PYTHON_BIN" >&2
        exit 2
    }
fi
if [[ "$DEEPSPEED_BIN" == */* ]]; then
    [[ -x "$DEEPSPEED_BIN" ]] || { echo "DeepSpeed executable not found: $DEEPSPEED_BIN" >&2; exit 2; }
else
    command -v "$DEEPSPEED_BIN" >/dev/null 2>&1 || {
        echo "DeepSpeed executable not found: $DEEPSPEED_BIN" >&2
        exit 2
    }
fi

exec bash "$SCRIPT_DIR/$target_launcher" "$@"
