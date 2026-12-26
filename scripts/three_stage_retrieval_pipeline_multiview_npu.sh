#!/usr/bin/env bash
# This launcher keeps probability-mass PMI sampling corpus-only while also
# supporting the all-view image-prior setup, which does not sample views.
# NPU copy of three_stage_retrieval_pipeline_multiview.sh: keep every option in
# sync with that launcher. Only the accelerator launcher, NPU device variable
# and server defaults differ. DeepSpeed is the default; torchrun remains an
# explicit fallback. Original GPUS and CUDA_VISIBLE_DEVICES spellings are
# accepted as compatibility aliases.
VIEW_SELECTION_SAMPLING_POLICY="${VIEW_SELECTION_SAMPLING_POLICY:-corpus_multiround}"
case "${VIEW_SELECTION_SAMPLING_POLICY}" in
    legacy|corpus_multiround|corpus_single_fixed|corpus_single_auto) ;;
    *)
        echo "VIEW_SELECTION_SAMPLING_POLICY must be legacy or corpus_*." >&2
        exit 2
        ;;
esac
export VIEW_SELECTION_SAMPLING_POLICY
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/view_selection_sampling_policy.sh"
set -euo pipefail

PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
# Server layout: checkpoints/ and data/ sit next to the project directory.
DEPLOYMENT_ROOT="$(cd -- "$PROJECT/.." && pwd)"

# Configuration: edit the defaults below or set the same variables when running the script.
ACTION="${ACTION:-all}"                    # all / encode / index / prepare / search / recover-stage2
STAGING_ROOT="${STAGING_ROOT-}"
# Server conda environment with torch_npu.
ENV_ROOT="${ENV_ROOT:-/home/chenjc/anaconda3/envs/mllm_retrieval}"
PYTHON_BIN="${PYTHON_BIN:-$ENV_ROOT/bin/python}"
# Single-job encode/prepare/all/search runs through DeepSpeed when NPUS>1.
# Batch mode runs each model/dataset task sequentially with all NPUs. Set
# LAUNCHER=torchrun to use the previously validated torchrun path instead.
# NPUS is the primary setting; GPUS is accepted for original compatibility.
if [[ -n "${NPUS:-}" && -n "${GPUS:-}" && "$NPUS" != "$GPUS" ]]; then
    echo "NPUS=${NPUS} conflicts with compatibility alias GPUS=${GPUS}." >&2
    exit 2
fi
NPUS="${NPUS:-${GPUS:-2}}"
NUM_NODES="${NUM_NODES:-1}"
LAUNCHER="${LAUNCHER:-deepspeed}"
DEEPSPEED_BIN="${DEEPSPEED_BIN:-$(dirname -- "$PYTHON_BIN")/deepspeed}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$(dirname -- "$PYTHON_BIN")/torchrun}"
MASTER_PORT="${MASTER_PORT:-29501}"

[[ "${NPUS}" =~ ^[1-9][0-9]*$ ]] || { echo "NPUS must be a positive integer." >&2; exit 2; }
[[ "${NUM_NODES}" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_NODES must be a positive integer." >&2; exit 2; }
case "$LAUNCHER" in
    deepspeed|torchrun) ;;
    *) echo "LAUNCHER must be deepspeed or torchrun." >&2; exit 2 ;;
esac
[[ "${MASTER_PORT}" =~ ^[1-9][0-9]{0,4}$ ]] && (( MASTER_PORT <= 65535 )) || {
    echo "MASTER_PORT must be an integer between 1 and 65535." >&2
    exit 2
}
# Corpus halves are unbalanced, so one rank can reach the next collective
# minutes before the other. HCCL's link-setup timeout is 120s by default and
# aborts the earlier rank; the process-group timeout does not cover link setup.
HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-3600}"
[[ "${HCCL_CONNECT_TIMEOUT}" =~ ^[1-9][0-9]*$ ]] || {
    echo "HCCL_CONNECT_TIMEOUT must be a positive integer." >&2
    exit 2
}
export HCCL_CONNECT_TIMEOUT
# ASCEND_RT_VISIBLE_DEVICES is authoritative on Ascend. When it is absent, map
# the original launcher's CUDA_VISIBLE_DEVICES value to the Ascend variable so
# existing single- and batch-run commands select the same logical devices.
visible_devices_name=""
visible_devices_value=""
if [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
    visible_devices_name="ASCEND_RT_VISIBLE_DEVICES"
    visible_devices_value="$ASCEND_RT_VISIBLE_DEVICES"
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    visible_devices_name="CUDA_VISIBLE_DEVICES"
    visible_devices_value="$CUDA_VISIBLE_DEVICES"
    export ASCEND_RT_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
if [[ -n "$visible_devices_value" ]]; then
    IFS=',' read -r -a selected_npu_ids <<< "$visible_devices_value"
    selected_npu_count=0
    for device_id in "${selected_npu_ids[@]}"; do
        [[ -n "$device_id" ]] && (( selected_npu_count += 1 ))
    done
    (( selected_npu_count >= NPUS )) || {
        echo "NPUS=${NPUS} exceeds ${visible_devices_name}=${visible_devices_value}." >&2
        exit 2
    }
fi

selected_launcher_bin() {
    if [[ "$LAUNCHER" == deepspeed ]]; then
        printf '%s\n' "$DEEPSPEED_BIN"
    else
        printf '%s\n' "$TORCHRUN_BIN"
    fi
}

require_selected_launcher() {
    (( NPUS > 1 )) || return 0
    local launcher_bin
    launcher_bin="$(selected_launcher_bin)"
    command -v "$launcher_bin" >/dev/null 2>&1 || {
        echo "${LAUNCHER} executable not found: ${launcher_bin}" >&2
        exit 2
    }
}

# Batch examples: jobs run sequentially in one invocation, with every job using
# all requested NPUs. Select any combination of the lists below.
# DATASETS="flickr coco webqa"
# MODEL_FAMILIES="llava_mistral llava_llama"
# IR_QUERY_TYPES="image text"
# Server example: two checkpoint families, two datasets and both IR directions.
# DATASETS="flickr coco" MODEL_FAMILIES="llava_mistral llava_llama" \
# IR_QUERY_TYPES="image text" NPUS=2 ACTION=encode \
#     bash scripts/three_stage_retrieval_pipeline_multiview_npu.sh
# Multiple rankers for one retrieval job:
# RANKER_MODEL_PATHS="<checkpoint-a> <checkpoint-b>" NPUS=2 ACTION=all \
#     bash scripts/three_stage_retrieval_pipeline_multiview_npu.sh
# NPUS=2 runs each batch job sequentially with two-NPU DeepSpeed inference.
# Datasets: flickr coco CUHK-PEDES ICFG-PEDES RSTPReid webqa remuq llava.
# Families: qwen2 qwen25 qwen3 llava_llama llava_mistral.
DATASETS="${DATASETS-}"
MODEL_FAMILIES="${MODEL_FAMILIES-}"
# Flickr/COCO batch directions: image, text, or both (the default with either list above set).
# Dataset-image prior modes support only IR image->text. For COCO batch runs the
# launcher forces IR_QUERY_TYPES=image; text_only retains both directions.
IR_QUERY_TYPES="${IR_QUERY_TYPES-}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT-$DEPLOYMENT_ROOT/checkpoints}"
# CHECKPOINT_ROOT defaults to the checkpoints directory next to the project.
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
RERANK_PRIOR_AVERAGE_EXAMPLES="${RERANK_PRIOR_AVERAGE_EXAMPLES:-0}"
RERANK_PRIOR_AVERAGE_SWEEP="${RERANK_PRIOR_AVERAGE_SWEEP:-false}"
RERANK_PRIOR_EXAMPLE_MAX_TOKENS="${RERANK_PRIOR_EXAMPLE_MAX_TOKENS:-0}"
RERANK_PRIOR_SEED="${RERANK_PRIOR_SEED:-42}"
RERANK_PRIOR_CACHE_DIR="${RERANK_PRIOR_CACHE_DIR:-${PROJECT}/cache/rerank_prior}"
# evaluation keeps the legacy target-dataset pool. auto selects Unified for
# Flickr/COCO and InfoSeek for ReMUQ/LLaVA. Explicit sources are validated.
RERANK_PRIOR_SOURCE="${RERANK_PRIOR_SOURCE:-evaluation}"
RERANK_PRIOR_SOURCE_ROOT="${RERANK_PRIOR_SOURCE_ROOT-}"
RERANK_PRIOR_SOURCE_LIMIT="${RERANK_PRIOR_SOURCE_LIMIT:-1000}"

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
    exec "${PYTHON_BIN:-python}" -B src/three_stage_retrieval_pipeline_multiview_npu.py index \
        --sparse-root "$SPARSE_ROOT" --threads "${SPARSE_THREADS:-16}" "$@"
fi
case "$ACTION" in
    encode|prepare|all|search|recover-stage2) ;;
    *) echo "ACTION must be all, encode, prepare, search, recover-stage2 or index." >&2; exit 2 ;;
esac

requested_staging_root="$STAGING_ROOT"
if [[ "$ACTION" == recover-stage2 ]]; then
    [[ "$batch_mode" == false ]] || {
        echo "recover-stage2 does not support batch mode." >&2
        exit 2
    }
    cli_args=("$@")
    argument_index=0
    while (( argument_index < ${#cli_args[@]} )); do
        argument="${cli_args[argument_index]}"
        next_index=$((argument_index + 1))
        case "$argument" in
            --staging-root)
                requested_staging_root="${cli_args[next_index]-}"
                ;;
            --staging-root=*)
                requested_staging_root="${argument#*=}"
                ;;
        esac
        ((argument_index += 1))
    done
    [[ -n "$requested_staging_root" ]] || {
        echo "recover-stage2 requires STAGING_ROOT or --staging-root." >&2
        exit 2
    }
fi

TBPR_TYPE="${TBPR_TYPE:-}"                 # TBPR only: type (default) or origin_type
DATASET_SPLIT="${DATASET_SPLIT:-test}"
VIEW_SELECTION_SPLIT="${VIEW_SELECTION_SPLIT:-$DATASET_SPLIT}"
# Parent of the data directory; the dataset loader appends "data/" itself.
DATA_ROOT="${DATA_ROOT:-$DEPLOYMENT_ROOT}"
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
VIEW_PROBABILITY_MASS_INCLUDE_CROSSING="${VIEW_PROBABILITY_MASS_INCLUDE_CROSSING:-false}"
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
case "$VIEW_SELECTION_MODE" in
    all)
        [[ "$VIEW_SELECTION_SAMPLING_POLICY" == legacy ]] || {
            echo "VIEW_SELECTION_MODE=all requires VIEW_SELECTION_SAMPLING_POLICY=legacy." >&2
            exit 2
        }
        ;;
    probability_mass)
        case "$VIEW_SELECTION_SAMPLING_POLICY" in
            corpus_multiround|corpus_single_fixed|corpus_single_auto) ;;
            *)
                echo "VIEW_SELECTION_MODE=probability_mass requires a corpus_* sampling policy." >&2
                exit 2
                ;;
        esac
        ;;
esac

# Command-line options are forwarded after common_args, so validate any
# explicit overrides before launching Python.
requested_sampling_policy="$VIEW_SELECTION_SAMPLING_POLICY"
requested_selection_mode="$VIEW_SELECTION_MODE"
requested_rerank_prior_mode="$RERANK_PRIOR_MODE"
cli_args=("$@")
argument_index=0
while (( argument_index < ${#cli_args[@]} )); do
    argument="${cli_args[argument_index]}"
    next_index=$((argument_index + 1))
    case "$argument" in
        --view-selection-sampling-policy)
            requested_sampling_policy="${cli_args[next_index]-}"
            ;;
        --view-selection-sampling-policy=*)
            requested_sampling_policy="${argument#*=}"
            ;;
        --view-selection-mode)
            requested_selection_mode="${cli_args[next_index]-}"
            ;;
        --view-selection-mode=*)
            requested_selection_mode="${argument#*=}"
            ;;
        --rerank-prior-mode)
            requested_rerank_prior_mode="${cli_args[next_index]-}"
            ;;
        --rerank-prior-mode=*)
            requested_rerank_prior_mode="${argument#*=}"
            ;;
    esac
    ((argument_index += 1))
done
requested_rerank_prior_mode="${requested_rerank_prior_mode,,}"
case "$requested_rerank_prior_mode" in
    dataset_image_precomputed|dataset_image_online)
        if [[ "$batch_mode" == true ]]; then
            case " ${DATASETS,,} " in
                *" coco "*)
                    if [[ "${IR_QUERY_TYPES,,}" == *text* ]]; then
                        echo "Dataset-image prior modes support COCO image->text only; overriding IR_QUERY_TYPES='${IR_QUERY_TYPES}' with 'image'." >&2
                    fi
                    IR_QUERY_TYPES="image"
                    ;;
            esac
        fi
        ;;
esac
case "$requested_selection_mode" in
    all)
        [[ "$requested_sampling_policy" == legacy ]] || {
            echo "--view-selection-mode all requires --view-selection-sampling-policy legacy." >&2
            exit 2
        }
        ;;
    probability_mass)
        case "$requested_sampling_policy" in
            corpus_multiround|corpus_single_fixed|corpus_single_auto) ;;
            *)
                echo "--view-selection-mode probability_mass requires a corpus_* sampling policy." >&2
                exit 2
                ;;
        esac
        ;;
    *)
        echo "VIEW_SELECTION_MODE must be probability_mass or all." >&2
        exit 2
        ;;
esac

extra=()
case "${RERANK_PRIOR_AVERAGE_SWEEP,,}" in
    true|1|yes) extra+=(--rerank-prior-average-sweep) ;;
    false|0|no) ;;
    *) echo "RERANK_PRIOR_AVERAGE_SWEEP must be true or false." >&2; exit 2 ;;
esac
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
probability_mass_rule_args=()
case "${VIEW_PROBABILITY_MASS_INCLUDE_CROSSING,,}" in
    true|1|yes) probability_mass_rule_args+=(--view-probability-mass-include-crossing) ;;
    false|0|no) ;;
    *)
        echo "VIEW_PROBABILITY_MASS_INCLUDE_CROSSING must be true or false." >&2
        exit 2
        ;;
esac
if [[ -n "${VIEW_PMI_PRIOR_PROMPT_MODE:-}" ]]; then
    extra+=(--view-pmi-prior-prompt-mode "${VIEW_PMI_PRIOR_PROMPT_MODE,,}")
fi
if [[ -n "$TBPR_TYPE" ]]; then
    extra+=(--tbpr-type "$TBPR_TYPE")
fi
extra+=(--view-selection-split "$VIEW_SELECTION_SPLIT")
if [[ -n "${DTYPE:-}" ]]; then
    extra+=(--dtype "$DTYPE")
fi
if [[ -n "${RERANK_PRIOR_SOURCE_ROOT:-}" ]]; then
    extra+=(--rerank-prior-source-root "$RERANK_PRIOR_SOURCE_ROOT")
fi
if [[ "$ACTION" == recover-stage2 ]]; then
    extra+=(--staging-root "$requested_staging_root")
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
    --view-selection-sampling-policy "$VIEW_SELECTION_SAMPLING_POLICY"
    --view-selection-rounds "$VIEW_SELECTION_ROUNDS" --view-selection-seed "$VIEW_SELECTION_SEED"
    --view-example-mode "$VIEW_EXAMPLE_MODE"
    --view-texts-per-round "$VIEW_TEXTS_PER_ROUND" --view-images-per-round "$VIEW_IMAGES_PER_ROUND"
    --view-probability-mass-threshold "$VIEW_PROBABILITY_MASS_THRESHOLD"
    "${probability_mass_rule_args[@]}" "$pool_flag"
    --view-example-max-tokens "${VIEW_EXAMPLE_MAX_TOKENS:-16384}"
    --rerank-prior-mode "$RERANK_PRIOR_MODE"
    --rerank-prior-example-mode "$RERANK_PRIOR_EXAMPLE_MODE"
    --rerank-prior-examples "$RERANK_PRIOR_EXAMPLES"
    --rerank-prior-average-examples "$RERANK_PRIOR_AVERAGE_EXAMPLES"
    --rerank-prior-example-max-tokens "$RERANK_PRIOR_EXAMPLE_MAX_TOKENS"
    --rerank-prior-seed "$RERANK_PRIOR_SEED"
    --rerank-prior-cache-dir "$RERANK_PRIOR_CACHE_DIR"
    --rerank-prior-source "${RERANK_PRIOR_SOURCE,,}"
    --rerank-prior-source-limit "$RERANK_PRIOR_SOURCE_LIMIT"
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
    require_selected_launcher
    export DATASET QUERY_TYPE MODEL_FAMILY MODEL_PATH CHECKPOINT_ROOT
    export RANKER_FAMILY RANKER_FAMILIES RANKER_MODEL_PATH RANKER_MODEL_PATHS
    export NPUS NUM_NODES LAUNCHER DEEPSPEED_BIN TORCHRUN_BIN MASTER_PORT
    exec "${PYTHON_BIN:-python}" -B src/three_stage_retrieval_pipeline_multiview_npu.py batch "$ACTION" \
        "${common_args[@]}" "$@"
fi

DATASET="${DATASET:-flickr}"
MODEL_PATH="${MODEL_PATH:-$DEPLOYMENT_ROOT/checkpoints/llava-hf-llava-v1.6-mistral-7b-hf}"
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
                "${override_path:-${CHECKPOINT_ROOT:-$DEPLOYMENT_ROOT/checkpoints}/${family_directory}}"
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

launch_command=("${PYTHON_BIN:-python}" -B)
if (( NPUS > 1 )); then
    require_selected_launcher
    if [[ "$LAUNCHER" == deepspeed ]]; then
        launch_command=(
            "$DEEPSPEED_BIN"
            --num_gpus="$NPUS"
            --num_nodes="$NUM_NODES"
            --master_port="$MASTER_PORT"
        )
    else
        launch_command=(
            "$TORCHRUN_BIN"
            --nnodes="$NUM_NODES"
            --nproc-per-node="$NPUS"
            --master-port="$MASTER_PORT"
        )
    fi
fi
export PYTHONDONTWRITEBYTECODE=1
printf 'Multiview launcher: backend=%s npus=%s nodes=%s master_port=%s\n' \
    "$([[ "$NPUS" -gt 1 ]] && printf '%s' "$LAUNCHER" || printf 'python')" "$NPUS" "$NUM_NODES" "$MASTER_PORT" >&2
exec "${launch_command[@]}" src/three_stage_retrieval_pipeline_multiview_npu.py "$ACTION" \
    "${single_args[@]}" "${common_args[@]}" "$@"
