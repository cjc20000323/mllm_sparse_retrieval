#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT"

# Runtime defaults for the shared server layout.
PYTHON_BIN="${PYTHON_BIN:-/opt/conda/envs/mllm_retrieval/bin/python}"
DATA_ROOT="${DATA_ROOT:-/root/gpufree-share}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/root/gpufree-share/multiview_top_tokens}"
DATASET_SPLIT="${DATASET_SPLIT:-test}"

# A singular selector takes precedence over the whitespace-separated list.
DATASET="${DATASET-}"
DATASETS="${DATASETS:-coco}"
MODEL_PATH="${MODEL_PATH-}"
MODEL_PATHS="${MODEL_PATHS:-/root/gpufree-share/checkpoints/llava-hf-llava-v1.6-mistral-7b-hf}"

VIEW_MODE="${VIEW_MODE:-all}"              # all / selected
SAMPLE_COUNT="${SAMPLE_COUNT:-200}"        # 100..200
SAMPLE_SEED="${SAMPLE_SEED:-42}"
K1="${K1:-30}"                             # top-k for every selected view
K2="${K2:-30}"                             # top-k for ordinary EOL

DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE-}"                          # empty: float16 on CUDA, float32 on CPU
BATCH_SIZE="${BATCH_SIZE:-1}"
LLAVA_IMAGE_MODE="${LLAVA_IMAGE_MODE:-base}"
VIEW_POSITION_MODE="${VIEW_POSITION_MODE:-restart_per_view}"
TBPR_TYPE="${TBPR_TYPE:-type}"

# Used only when VIEW_MODE=selected and SELECTION_FILE is empty.
SELECTION_FILE="${SELECTION_FILE-}"
SELECTION_CACHE_ROOT="${SELECTION_CACHE_ROOT:-${DATA_ROOT}/top_token_selection_cache}"
VIEW_SELECTION_SAMPLING_POLICY="${VIEW_SELECTION_SAMPLING_POLICY:-corpus_multiround}"
USE_VIEW_PMI="${USE_VIEW_PMI:-true}"
VIEW_PMI_PRIOR_PROMPT_MODE="${VIEW_PMI_PRIOR_PROMPT_MODE:-false}"
VIEW_PROBABILITY_MASS_THRESHOLD="${VIEW_PROBABILITY_MASS_THRESHOLD:-0.9}"
VIEW_PROBABILITY_MASS_INCLUDE_CROSSING="${VIEW_PROBABILITY_MASS_INCLUDE_CROSSING:-false}"
USE_HIERARCHICAL_VIEWS="${USE_HIERARCHICAL_VIEWS:-true}"
VIEW_SELECTION_ROUNDS="${VIEW_SELECTION_ROUNDS:-20}"
VIEW_SELECTION_SEED="${VIEW_SELECTION_SEED:-42}"
VIEW_EXAMPLE_MODE="${VIEW_EXAMPLE_MODE:-auto}"
VIEW_TEXTS_PER_ROUND="${VIEW_TEXTS_PER_ROUND:-8}"
VIEW_IMAGES_PER_ROUND="${VIEW_IMAGES_PER_ROUND:-2}"
VIEW_EXAMPLE_MAX_TOKENS="${VIEW_EXAMPLE_MAX_TOKENS:-16384}"

die() {
    echo "$*" >&2
    exit 2
}

normalize_bool() {
    local name="$1"
    local value="${2,,}"
    case "$value" in
        true|1|yes) printf 'true\n' ;;
        false|0|no) printf 'false\n' ;;
        *) die "${name} must be true or false, got: $2" ;;
    esac
}

require_positive_integer() {
    local name="$1"
    local value="$2"
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || die "${name} must be a positive integer, got: ${value}"
}

require_integer() {
    local name="$1"
    local value="$2"
    [[ "$value" =~ ^-?[0-9]+$ ]] || die "${name} must be an integer, got: ${value}"
}

if [[ "$PYTHON_BIN" == */* ]]; then
    [[ -x "$PYTHON_BIN" ]] || die "Python executable not found: $PYTHON_BIN"
else
    command -v "$PYTHON_BIN" >/dev/null 2>&1 ||
        die "Python executable not found: $PYTHON_BIN"
fi

[[ -d "$DATA_ROOT" ]] || die "DATA_ROOT does not exist: $DATA_ROOT"
[[ "$SAMPLE_COUNT" =~ ^[1-9][0-9]*$ ]] ||
    die "SAMPLE_COUNT must be an integer between 100 and 200"
(( SAMPLE_COUNT >= 100 && SAMPLE_COUNT <= 200 )) ||
    die "SAMPLE_COUNT must be between 100 and 200"
require_integer SAMPLE_SEED "$SAMPLE_SEED"
require_positive_integer K1 "$K1"
require_positive_integer K2 "$K2"
require_positive_integer BATCH_SIZE "$BATCH_SIZE"

case "$VIEW_MODE" in
    all|selected) ;;
    *) die "VIEW_MODE must be all or selected, got: $VIEW_MODE" ;;
esac
case "$DEVICE" in
    cpu|cuda|cuda:[0-9]*) ;;
    *) die "DEVICE must be cpu, cuda, or cuda:N, got: $DEVICE" ;;
esac
case "$DTYPE" in
    ""|float16|bfloat16|float32) ;;
    *) die "DTYPE must be float16, bfloat16, or float32" ;;
esac
case "$LLAVA_IMAGE_MODE" in
    anyres|base) ;;
    *) die "LLAVA_IMAGE_MODE must be anyres or base" ;;
esac
case "$VIEW_POSITION_MODE" in
    default|restart_per_view) ;;
    *) die "VIEW_POSITION_MODE must be default or restart_per_view" ;;
esac
case "$TBPR_TYPE" in
    type|origin_type) ;;
    *) die "TBPR_TYPE must be type or origin_type" ;;
esac

USE_VIEW_PMI="$(normalize_bool USE_VIEW_PMI "$USE_VIEW_PMI")"
VIEW_PROBABILITY_MASS_INCLUDE_CROSSING="$(
    normalize_bool VIEW_PROBABILITY_MASS_INCLUDE_CROSSING \
        "$VIEW_PROBABILITY_MASS_INCLUDE_CROSSING"
)"
USE_HIERARCHICAL_VIEWS="$(
    normalize_bool USE_HIERARCHICAL_VIEWS "$USE_HIERARCHICAL_VIEWS"
)"

if [[ -n "$DATASET" ]]; then
    dataset_values=("$DATASET")
else
    read -r -a dataset_values <<< "$DATASETS"
fi
(( ${#dataset_values[@]} > 0 )) || die "At least one dataset is required"
for dataset in "${dataset_values[@]}"; do
    case "$dataset" in
        flickr|coco|CUHK-PEDES|ICFG-PEDES|RSTPReid|webqa|remuq|llava) ;;
        *) die "Unsupported dataset: $dataset" ;;
    esac
done

if [[ -n "$MODEL_PATH" ]]; then
    model_values=("$MODEL_PATH")
else
    read -r -a model_values <<< "$MODEL_PATHS"
fi
(( ${#model_values[@]} > 0 )) || die "At least one model path is required"
for model in "${model_values[@]}"; do
    [[ -d "$model" ]] || die "Model directory does not exist: $model"
    [[ -f "$model/config.json" ]] || die "Missing model config.json: $model"
done

if [[ "$VIEW_MODE" == all && "$USE_HIERARCHICAL_VIEWS" != true ]]; then
    die "VIEW_MODE=all requires USE_HIERARCHICAL_VIEWS=true"
fi

common_args=(
    --data-root "$DATA_ROOT"
    --output-root "$OUTPUT_ROOT"
    --dataset-split "$DATASET_SPLIT"
    --device "$DEVICE"
    --batch-size "$BATCH_SIZE"
    --sample-count "$SAMPLE_COUNT"
    --sample-seed "$SAMPLE_SEED"
    --k1 "$K1"
    --k2 "$K2"
    --tbpr-type "$TBPR_TYPE"
    --view-mode "$VIEW_MODE"
    --llava-image-mode "$LLAVA_IMAGE_MODE"
    --view-position-mode "$VIEW_POSITION_MODE"
)
if [[ -n "$DTYPE" ]]; then
    common_args+=(--dtype "$DTYPE")
fi

selection_args=()
if [[ "$VIEW_MODE" == selected ]]; then
    if [[ -n "$SELECTION_FILE" ]]; then
        [[ -f "$SELECTION_FILE" ]] ||
            die "SELECTION_FILE does not exist: $SELECTION_FILE"
        selection_args+=(--selection-file "$SELECTION_FILE")
    else
        case "$VIEW_SELECTION_SAMPLING_POLICY" in
            legacy|corpus_multiround|corpus_single_fixed|corpus_single_auto) ;;
            *) die "Unsupported VIEW_SELECTION_SAMPLING_POLICY: $VIEW_SELECTION_SAMPLING_POLICY" ;;
        esac
        case "$VIEW_PMI_PRIOR_PROMPT_MODE" in
            false|instruction_only) ;;
            *) die "VIEW_PMI_PRIOR_PROMPT_MODE must be false or instruction_only" ;;
        esac
        case "$VIEW_EXAMPLE_MODE" in
            auto|fixed) ;;
            *) die "VIEW_EXAMPLE_MODE must be auto or fixed" ;;
        esac
        require_positive_integer VIEW_SELECTION_ROUNDS "$VIEW_SELECTION_ROUNDS"
        require_integer VIEW_SELECTION_SEED "$VIEW_SELECTION_SEED"
        require_positive_integer VIEW_TEXTS_PER_ROUND "$VIEW_TEXTS_PER_ROUND"
        require_positive_integer VIEW_IMAGES_PER_ROUND "$VIEW_IMAGES_PER_ROUND"
        require_positive_integer VIEW_EXAMPLE_MAX_TOKENS "$VIEW_EXAMPLE_MAX_TOKENS"
        selection_args+=(
            --selection-cache-root "$SELECTION_CACHE_ROOT"
            --view-selection-sampling-policy "$VIEW_SELECTION_SAMPLING_POLICY"
            --view-pmi-prior-prompt-mode "$VIEW_PMI_PRIOR_PROMPT_MODE"
            --view-probability-mass-threshold "$VIEW_PROBABILITY_MASS_THRESHOLD"
            --view-selection-rounds "$VIEW_SELECTION_ROUNDS"
            --view-selection-seed "$VIEW_SELECTION_SEED"
            --view-example-mode "$VIEW_EXAMPLE_MODE"
            --view-texts-per-round "$VIEW_TEXTS_PER_ROUND"
            --view-images-per-round "$VIEW_IMAGES_PER_ROUND"
            --view-example-max-tokens "$VIEW_EXAMPLE_MAX_TOKENS"
        )
        if [[ "$USE_VIEW_PMI" == true ]]; then
            selection_args+=(--view-selection-pmi)
        else
            selection_args+=(--no-view-selection-pmi)
        fi
        if [[ "$VIEW_PROBABILITY_MASS_INCLUDE_CROSSING" == true ]]; then
            selection_args+=(--view-probability-mass-include-crossing)
        else
            selection_args+=(--no-view-probability-mass-include-crossing)
        fi
        if [[ "$USE_HIERARCHICAL_VIEWS" == true ]]; then
            selection_args+=(--use-hierarchical-views)
        else
            selection_args+=(--no-use-hierarchical-views)
        fi
    fi
fi

echo "[extract-top-tokens] models=${#model_values[@]} datasets=${#dataset_values[@]} view_mode=${VIEW_MODE} samples=${SAMPLE_COUNT} k1=${K1} k2=${K2}" >&2
for model in "${model_values[@]}"; do
    for dataset in "${dataset_values[@]}"; do
        echo "[extract-top-tokens] model=$(basename -- "$model") dataset=${dataset} output=${OUTPUT_ROOT}" >&2
        "$PYTHON_BIN" -B src/extract_multiview_top_tokens.py \
            --dataset-name "$dataset" \
            --model-name-or-path "$model" \
            "${common_args[@]}" \
            "${selection_args[@]}" \
            "$@"
    done
done
