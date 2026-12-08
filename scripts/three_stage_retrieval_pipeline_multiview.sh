#!/usr/bin/env bash
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/view_selection_sampling_policy.sh"
set -euo pipefail

PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"

# Configuration: edit the defaults below or set the same variables when running the script.
ACTION="${ACTION:-all}"                    # all / encode / index / prepare / search
# Single-job encode/prepare/all/search runs through DeepSpeed when GPUS>1.
# Batch mode runs each model/dataset task sequentially with all GPUS.
GPUS="${GPUS:-1}"
NUM_NODES="${NUM_NODES:-1}"
DEEPSPEED_BIN="${DEEPSPEED_BIN:-deepspeed}"
MASTER_PORT="${MASTER_PORT:-29501}"

[[ "${GPUS}" =~ ^[1-9][0-9]*$ ]] || { echo "GPUS must be a positive integer." >&2; exit 2; }
[[ "${NUM_NODES}" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_NODES must be a positive integer." >&2; exit 2; }
[[ "${MASTER_PORT}" =~ ^[1-9][0-9]{0,4}$ ]] && (( MASTER_PORT <= 65535 )) || {
    echo "MASTER_PORT must be an integer between 1 and 65535." >&2
    exit 2
}
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a selected_gpu_ids <<< "${CUDA_VISIBLE_DEVICES}"
    (( ${#selected_gpu_ids[@]} >= GPUS )) || {
        echo "GPUS=${GPUS} exceeds CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}." >&2
        exit 2
    }
fi

# Batch example: use these settings in place of the corresponding empty defaults.
# DATASETS="${DATASETS-flickr coco webqa}"
# MODEL_FAMILIES="${MODEL_FAMILIES-qwen25 qwen3}"
# GPUS=4 runs each batch job sequentially with four-GPU DeepSpeed inference.
# Datasets: flickr coco CUHK-PEDES ICFG-PEDES RSTPReid webqa remuq llava.
# Families: qwen2 qwen25 qwen3 llava_llama llava_mistral.
DATASETS="${DATASETS-}"
MODEL_FAMILIES="${MODEL_FAMILIES-}"
# Flickr/COCO batch directions: image, text, or both (the default with either list above set).
# Dataset-image prior modes always run Flickr image->text only; IR_QUERY_TYPES cannot re-enable text->image.
IR_QUERY_TYPES="${IR_QUERY_TYPES-}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT-}"
# An empty CHECKPOINT_ROOT uses /root/gpufree-share/checkpoints in batch mode.
# To override paths for a family, uncomment examples and use its uppercase suffix.
# export MODEL_PATH_QWEN25="${MODEL_PATH_QWEN25-/path/to/retrieval-checkpoint}"
# export RANKER_MODEL_PATH_QWEN25="${RANKER_MODEL_PATH_QWEN25-/path/to/ranker-checkpoint}"

# A singular selector takes precedence over its list. QUERY_TYPE applies to Flickr/COCO in batch mode.
DATASET="${DATASET-}"                     # Single-run default: flickr
QUERY_TYPE="${QUERY_TYPE-}"               # image / text; empty uses the dataset's default
MODEL_FAMILY="${MODEL_FAMILY-}"           # Select one family by alias
MODEL_PATH="${MODEL_PATH-}"               # Local checkpoint for one model; single-run default: LLaVA-NeXT Mistral
LLAVA_IMAGE_MODE="${LLAVA_IMAGE_MODE:-base}" # base / anyres for LLaVA-NeXT. Qwen uses native preprocessing.
batch_mode=false
if [[ -n "${DATASETS-}${MODEL_FAMILIES-}${MODEL_FAMILY}${IR_QUERY_TYPES-}" ]]; then
    batch_mode=true
fi

STOP_AFTER_STAGE2="${STOP_AFTER_STAGE2:-false}" # true: save Stage 1 and Stage 2 runs only
RANKER_FAMILY="${RANKER_FAMILY-}"           # Optional single ranker family; takes precedence over its list
RANKER_FAMILIES="${RANKER_FAMILIES-}"       # Optional whitespace-separated ranker family list
# Example: RANKER_FAMILIES="qwen25 llava_mistral"; override one with RANKER_PATH_QWEN25=/path/to/checkpoint.
RANKER_MODEL_PATH="${RANKER_MODEL_PATH-}"  # Global override; fallback is family ranker or retrieval model
# Global whitespace-separated ranker list. It takes precedence over RANKER_MODEL_PATH.
# Example: RANKER_MODEL_PATHS="/path/to/ranker-a /path/to/ranker-b"
RANKER_MODEL_PATHS="${RANKER_MODEL_PATHS-}"
RERANK_TEMPLATE="${RERANK_TEMPLATE-}"     # empty: what_caption_generation
# With the default template, empty uses modify_single for image-to-text and image-text-to-text, no otherwise.
MODIFY_TYPE="${MODIFY_TYPE-}"             # no / modify_single
RERANK_NUM="${RERANK_NUM:-20}"
RERANK_BATCH_SIZE="${RERANK_BATCH_SIZE:-1}"
# text_only (overall default) / dataset_image_precomputed / dataset_image_online
RERANK_PRIOR_MODE="${RERANK_PRIOR_MODE:-text_only}"
# auto uses one deterministic shuffle and fills RERANK_PRIOR_EXAMPLE_MAX_TOKENS;
# RERANK_PRIOR_EXAMPLES applies only to fixed mode.
RERANK_PRIOR_EXAMPLE_MODE="${RERANK_PRIOR_EXAMPLE_MODE:-fixed}"
RERANK_PRIOR_EXAMPLES="${RERANK_PRIOR_EXAMPLES:-2}"
RERANK_PRIOR_EXAMPLE_MAX_TOKENS="${RERANK_PRIOR_EXAMPLE_MAX_TOKENS:-0}"
RERANK_PRIOR_SEED="${RERANK_PRIOR_SEED:-42}"
RERANK_PRIOR_CACHE_DIR="${RERANK_PRIOR_CACHE_DIR:-${PROJECT}/cache/rerank_prior}"

ranker_family_directory() {
    case "${1,,}" in
        qwen2) printf '%s\n' "Qwen-Qwen2-VL-7B-Instruct" ;;
        qwen25) printf '%s\n' "Qwen-Qwen2.5-VL-7B-Instruct" ;;
        qwen3) printf '%s\n' "Qwen-Qwen3-VL-8B-Instruct" ;;
        llava_llama) printf '%s\n' "llava-hf-llama3-llava-next-8b-hf" ;;
        llava_mistral) printf '%s\n' "llava-hf-llava-v1.6-mistral-7b-hf" ;;
        *) return 1 ;;
    esac
}

if [[ "$ACTION" == index ]]; then
    if [[ -z "${SPARSE_ROOT:-}" ]]; then
        echo "Set SPARSE_ROOT to the Stage 1 directory printed by ACTION=encode." >&2
        exit 2
    fi
    exec "${PYTHON_BIN:-python}" -B src/three_stage_retrieval_pipeline_multiview.py index \
        --sparse-root "$SPARSE_ROOT" --threads "${SPARSE_THREADS:-16}" "$@"
fi
case "$ACTION" in
    encode|prepare|all|search) ;;
    *) echo "ACTION must be all, encode, prepare, search or index." >&2; exit 2 ;;
esac

TBPR_TYPE="${TBPR_TYPE:-}"                 # TBPR only: type (default) or origin_type
DATASET_SPLIT="${DATASET_SPLIT:-test}"
DATA_ROOT="${DATA_ROOT:-/root/gpufree-share}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-multiview_artifacts}"
SELECTION_CACHE_ROOT="${SELECTION_CACHE_ROOT:-sparse_output}"
OUTPUT_ROOT="${OUTPUT_ROOT:-three_stage_multiview_results}"

STAGE1_METHOD="${STAGE1_METHOD:-dense}"     # dense / sparse
RETRIEVAL_ORDER="${RETRIEVAL_ORDER:-three_stage}" # three_stage / mean_first
STAGE1_DEPTH="${STAGE1_DEPTH:-200}"
# aligned / maxsim / aligned_with_whole / maxsim_with_whole / mean_views / mean_views_with_whole
STAGE2_SCORER="${STAGE2_SCORER:-aligned}"
# Whitespace-separated list; when set, it takes precedence over STAGE2_SCORER.
# Example: STAGE2_SCORERS="aligned mean_views"
STAGE2_SCORERS="${STAGE2_SCORERS:-}"
STAGE2_DEPTH="${STAGE2_DEPTH:-20}" # three_stage only; mean_first reranks RERANK_NUM candidates
case "${RETRIEVAL_ORDER}" in
    three_stage|mean_first) ;;
    *) echo "RETRIEVAL_ORDER must be three_stage or mean_first." >&2; exit 2 ;;
esac
VIEW_PROBABILITY_MASS_THRESHOLD="${VIEW_PROBABILITY_MASS_THRESHOLD:-0.95}"
# probability_mass: retain the probability-ranked prefix; all: retain hierarchical A-J.
VIEW_SELECTION_MODE="${VIEW_SELECTION_MODE:-probability_mass}"
VIEW_SELECTION_MODE="${VIEW_SELECTION_MODE,,}"
VIEW_SELECTION_ROUNDS="${VIEW_SELECTION_ROUNDS:-20}"
VIEW_SELECTION_SEED="${VIEW_SELECTION_SEED:-42}"
VIEW_EXAMPLE_MODE="${VIEW_EXAMPLE_MODE:-auto}"
VIEW_TEXTS_PER_ROUND="${VIEW_TEXTS_PER_ROUND:-8}"
VIEW_IMAGES_PER_ROUND="${VIEW_IMAGES_PER_ROUND:-2}"
USE_VIEW_PMI="${USE_VIEW_PMI:-false}"
USE_HIERARCHICAL_VIEWS="${USE_HIERARCHICAL_VIEWS:-true}"  # true: A-J; false: A-T
case "${USE_HIERARCHICAL_VIEWS,,}" in
    true|1|yes) pool_flag=--use-hierarchical-views ;;
    false|0|no) pool_flag=--no-use-hierarchical-views ;;
    *) echo "USE_HIERARCHICAL_VIEWS must be true or false." >&2; exit 2 ;;
esac
case "$VIEW_SELECTION_MODE" in
    probability_mass|all) ;;
    *) echo "VIEW_SELECTION_MODE must be probability_mass or all." >&2; exit 2 ;;
esac
if [[ "$VIEW_SELECTION_MODE" == all && "${USE_HIERARCHICAL_VIEWS,,}" =~ ^(false|0|no)$ ]]; then
    echo "VIEW_SELECTION_MODE=all requires USE_HIERARCHICAL_VIEWS=true." >&2
    exit 2
fi

extra=()
rerank=false
case "${STOP_AFTER_STAGE2,,}" in
    true|1|yes) extra+=(--stop-after-stage2) ;;
    false|0|no)
        if [[ "$ACTION" == all || "$ACTION" == search ]]; then
            rerank=true
            extra+=(--rerank-num "$RERANK_NUM" --rerank-batch-size "$RERANK_BATCH_SIZE")
            if [[ -n "$RERANK_TEMPLATE" ]]; then
                extra+=(--rerank-template "$RERANK_TEMPLATE")
            fi
            if [[ -n "$MODIFY_TYPE" ]]; then
                extra+=(--modify-type "$MODIFY_TYPE")
            fi
        fi ;;
    *) echo "STOP_AFTER_STAGE2 must be true or false." >&2; exit 2 ;;
esac
case "${USE_VIEW_PMI,,}" in
    true|1|yes) extra+=(--view-selection-pmi) ;;
    false|0|no) ;;
    *) echo "USE_VIEW_PMI must be true or false." >&2; exit 2 ;;
esac
if [[ -n "${VIEW_PMI_PRIOR_PROMPT_MODE:-}" ]]; then
    extra+=(--view-pmi-prior-prompt-mode "${VIEW_PMI_PRIOR_PROMPT_MODE,,}")
fi
if [[ -n "$TBPR_TYPE" ]]; then
    extra+=(--tbpr-type "$TBPR_TYPE")
fi
if [[ -n "${VIEW_SELECTION_SPLIT:-}" ]]; then
    extra+=(--view-selection-split "$VIEW_SELECTION_SPLIT")
fi
if [[ -n "${DTYPE:-}" ]]; then
    extra+=(--dtype "$DTYPE")
fi
explicit_stage2_scorers=false
for argument in "$@"; do
    case "$argument" in
        --stage2-scorer|--stage2-scorer=*|--stage2-scorers|--stage2-scorers=*)
            explicit_stage2_scorers=true
            break
            ;;
    esac
done
stage2_args=()
if [[ "$explicit_stage2_scorers" == false ]]; then
    if [[ -n "$STAGE2_SCORERS" ]]; then
        read -r -a stage2_values <<< "$STAGE2_SCORERS"
        (( ${#stage2_values[@]} > 0 )) || {
            echo "STAGE2_SCORERS must contain at least one scorer." >&2
            exit 2
        }
        stage2_args=(--stage2-scorers "${stage2_values[@]}")
    else
        stage2_args=(--stage2-scorer "$STAGE2_SCORER")
    fi
fi
common_args=(
    --dataset-split "$DATASET_SPLIT" --data-root "$DATA_ROOT"
    --artifact-root "$ARTIFACT_ROOT" --selection-cache-root "$SELECTION_CACHE_ROOT" --output-root "$OUTPUT_ROOT"
    --view-position-mode "${VIEW_POSITION_MODE:-default}"
    --retrieval-order "$RETRIEVAL_ORDER"
    --stage1-method "$STAGE1_METHOD" --stage1-depth "$STAGE1_DEPTH"
    "${stage2_args[@]}" --stage2-depth "$STAGE2_DEPTH"
    --view-selection-mode "$VIEW_SELECTION_MODE"
    --view-selection-rounds "$VIEW_SELECTION_ROUNDS" --view-selection-seed "$VIEW_SELECTION_SEED"
    --view-example-mode "$VIEW_EXAMPLE_MODE"
    --view-texts-per-round "$VIEW_TEXTS_PER_ROUND" --view-images-per-round "$VIEW_IMAGES_PER_ROUND"
    --view-probability-mass-threshold "$VIEW_PROBABILITY_MASS_THRESHOLD" "$pool_flag"
    --view-example-max-tokens "${VIEW_EXAMPLE_MAX_TOKENS:-16384}"
    --rerank-prior-mode "$RERANK_PRIOR_MODE"
    --rerank-prior-example-mode "$RERANK_PRIOR_EXAMPLE_MODE"
    --rerank-prior-examples "$RERANK_PRIOR_EXAMPLES"
    --rerank-prior-example-max-tokens "$RERANK_PRIOR_EXAMPLE_MAX_TOKENS"
    --rerank-prior-seed "$RERANK_PRIOR_SEED"
    --rerank-prior-cache-dir "$RERANK_PRIOR_CACHE_DIR"
    --retrieval-batch-size "${RETRIEVAL_BATCH_SIZE:-1}" --device "${DEVICE:-cuda}"
    --llava-image-mode "$LLAVA_IMAGE_MODE"
    --sparse-length "${SPARSE_LENGTH:-30}" --sparse-threads "${SPARSE_THREADS:-16}"
    "${extra[@]}"
)

# Python supplies defaults for absent lists, so leave blank lists out of its environment.
for selector in DATASETS MODEL_FAMILIES IR_QUERY_TYPES; do
    if [[ ${!selector} =~ [^[:space:]] ]]; then
        export "$selector"
    else
        unset "$selector"
    fi
done
if [[ "${batch_mode}" == true ]]; then
    if (( GPUS > 1 )); then
        command -v "$DEEPSPEED_BIN" >/dev/null 2>&1 || {
            echo "DeepSpeed executable not found: ${DEEPSPEED_BIN}" >&2
            exit 2
        }
    fi
    export DATASET QUERY_TYPE MODEL_FAMILY MODEL_PATH CHECKPOINT_ROOT
    export RANKER_FAMILY RANKER_FAMILIES RANKER_MODEL_PATH RANKER_MODEL_PATHS
    export GPUS NUM_NODES DEEPSPEED_BIN MASTER_PORT
    exec "${PYTHON_BIN:-python}" -B src/three_stage_retrieval_pipeline_multiview.py batch "$ACTION" \
        "${common_args[@]}" "$@"
fi

DATASET="${DATASET:-flickr}"
MODEL_PATH="${MODEL_PATH:-/root/gpufree-share/checkpoints/llava-hf-llava-v1.6-mistral-7b-hf}"
single_args=(--dataset-name "$DATASET" --retrieval-model-name-or-path "$MODEL_PATH")
if [[ -n "$QUERY_TYPE" ]]; then
    single_args+=(--query-type "$QUERY_TYPE")
fi
explicit_ranker_models=false
for argument in "$@"; do
    case "$argument" in
        --ranker-model-name-or-path|--ranker-model-name-or-path=*|--ranker-model-name-or-paths|--ranker-model-name-or-paths=*)
            explicit_ranker_models=true
            break
            ;;
    esac
done
if [[ "$rerank" == true && "$explicit_ranker_models" == false ]]; then
    if [[ -n "$RANKER_FAMILY$RANKER_FAMILIES" ]]; then
        read -r -a ranker_family_values <<< "${RANKER_FAMILY:-$RANKER_FAMILIES}"
        (( ${#ranker_family_values[@]} > 0 )) || {
            echo "RANKER_FAMILIES must contain at least one model family." >&2
            exit 2
        }
        ranker_paths=()
        for ranker_family in "${ranker_family_values[@]}"; do
            family_directory="$(ranker_family_directory "$ranker_family")" || {
                echo "Unsupported ranker family: ${ranker_family}" >&2
                exit 2
            }
            override_name="RANKER_PATH_${ranker_family^^}"
            override_path="${!override_name-}"
            ranker_paths+=(
                "${override_path:-${CHECKPOINT_ROOT:-/root/gpufree-share/checkpoints}/${family_directory}}"
            )
        done
        single_args+=(--ranker-model-name-or-paths "${ranker_paths[@]}")
    elif [[ -n "$RANKER_MODEL_PATHS" ]]; then
        read -r -a ranker_paths <<< "$RANKER_MODEL_PATHS"
        (( ${#ranker_paths[@]} > 0 )) || {
            echo "RANKER_MODEL_PATHS must contain at least one model path." >&2
            exit 2
        }
        single_args+=(--ranker-model-name-or-paths "${ranker_paths[@]}")
    else
        single_args+=(--ranker-model-name-or-path "${RANKER_MODEL_PATH:-$MODEL_PATH}")
    fi
fi

LAUNCHER=("${PYTHON_BIN:-python}" -B)
if (( GPUS > 1 )); then
    command -v "$DEEPSPEED_BIN" >/dev/null 2>&1 || {
        echo "DeepSpeed executable not found: ${DEEPSPEED_BIN}" >&2
        exit 2
    }
    LAUNCHER=(
        "$DEEPSPEED_BIN"
        --num_gpus="$GPUS"
        --num_nodes="$NUM_NODES"
        --master_port="$MASTER_PORT"
    )
fi
export PYTHONDONTWRITEBYTECODE=1
exec "${LAUNCHER[@]}" src/three_stage_retrieval_pipeline_multiview.py "$ACTION" \
    "${single_args[@]}" "${common_args[@]}" "$@"
