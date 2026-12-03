#!/usr/bin/env bash
# Compute and persist the modify_single caption-reranking prior (bias) per candidate.
# Wrapper for src/prior_statistic.py; no retrieval or reranking is performed.
#   bash scripts/prior_statistic.sh
#   MODEL_PATH=/path/to/ckpt DATASET=flickr bash scripts/prior_statistic.sh
#   MODEL_PATHS="/path/a /path/b" DATASET=coco QUERY_TYPE=image bash scripts/prior_statistic.sh
#   MODEL_PATHS="/path/a /path/b" DATASETS="flickr coco llava" bash scripts/prior_statistic.sh
# MODEL_PATH defaults to LLaVA-NeXT Mistral when neither MODEL_PATH nor MODEL_PATHS is set.
# Datasets: flickr coco (image queries) llava remuq (it2t).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

die() {
    echo "Error: $*" >&2
    exit 2
}

DATASET="${DATASET:-flickr}"
DATASETS="${DATASETS-}"
QUERY_TYPE="${QUERY_TYPE-}"
DATASET_SPLIT="${DATASET_SPLIT:-test}"
DATA_ROOT="${DATA_ROOT:-/root/gpufree-share}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE-}"
LLAVA_IMAGE_MODE="${LLAVA_IMAGE_MODE:-base}"
RERANK_BATCH_SIZE="${RERANK_BATCH_SIZE:-1}"
TEMPLATE_NAME="${TEMPLATE_NAME:-what_caption_generation}"
PRIOR_CACHE_DIR="${PRIOR_CACHE_DIR:-/root/gpufree-share/cache/rerank_prior}"
STATS_DIR="${STATS_DIR:-/root/gpufree-share/prior_bias_stats}"
LIMIT="${LIMIT-}"
MODEL_PATH="${MODEL_PATH-}"
MODEL_PATHS="${MODEL_PATHS-}"

if [[ -z "${MODEL_PATH:-}${MODEL_PATHS:-}" ]]; then
    MODEL_PATH="/root/gpufree-share/checkpoints/llava-hf-llava-v1.6-mistral-7b-hf"
fi

common_args=(
    --dataset-split "$DATASET_SPLIT" --data-root "$DATA_ROOT" --device "$DEVICE"
    --llava-image-mode "$LLAVA_IMAGE_MODE" --rerank-batch-size "$RERANK_BATCH_SIZE"
    --template-name "$TEMPLATE_NAME" --prior-cache-dir "$PRIOR_CACHE_DIR" --stats-dir "$STATS_DIR"
)
if [[ -n "${MODEL_PATH:-}" ]]; then
    common_args+=(--model "$MODEL_PATH")
fi
for model in ${MODEL_PATHS:-}; do
    common_args+=(--model "$model")
done
if [[ -n "${DTYPE:-}" ]]; then
    common_args+=(--dtype "$DTYPE")
fi
if [[ -n "${LIMIT:-}" ]]; then
    common_args+=(--limit "$LIMIT")
fi

run_one() {
    local dataset="$1"
    local -a args=(--dataset-name "$dataset")
    case "$dataset" in
        flickr|coco)
            if [[ -n "${QUERY_TYPE:-}" ]]; then
                args+=(--query-type "$QUERY_TYPE")
            fi
            ;;
        llava|remuq)
            if [[ -n "${QUERY_TYPE:-}" && "$QUERY_TYPE" != image ]]; then
                die "--query-type '$QUERY_TYPE' is unsupported for $dataset (image only)."
            fi
            ;;
        *) die "Unsupported dataset: $dataset (choose flickr coco llava remuq)." ;;
    esac
    "${PYTHON_BIN:-python}" -B src/prior_statistic.py "${args[@]}" "${common_args[@]}"
}

if [[ -n "${DATASETS:-}" ]]; then
    for dataset in $DATASETS; do
        run_one "$dataset"
    done
else
    run_one "$DATASET"
fi
