#!/bin/bash
USE_FREERET_DENSE="${USE_FREERET_DENSE-false}"  # true: FreeRet pre-MLP dense; prompts/sparse unchanged
USE_FREERET_FULL_PROMPT="${USE_FREERET_FULL_PROMPT-false}"  # Complete FreeRet dense/sparse prompts; requires FreeRet dense
USE_FREERET_PROMPT_CONSTRAINTS="${USE_FREERET_PROMPT_CONSTRAINTS-false}"  # Prepend FreeRet constraints to all representation views
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/freeret_dense_mode.sh" || exit $?

BASE_MODEL=llava-hf-llava-v1.6-mistral-7b-hf
LORA_MODEL=llava-hf-llama3-llava-next-8b-hf_3epoch-lr4e-4-perbatch-8-32-flickr_lora_64_16_0_05_no_cutoff_and_pad_to_after_pad
GPUS=4
NUM_NODES=1
TARGET_TYPE=text
DATASET=flickr
FILTER=no_filter
EXPENDED_TOKENS=0
MANUAL=no_manual
MANUAL_LENGTH=40
CLUSTER=no_cluster
REPS_LOC=after_pad
EOL_TYPE=disassembleeol_separate
SPARSE_VALUE_TYPE=sum
SPARSE_LOWER_OR_UPPER=lower
CALCULATE_TYPE=concat
# prompt_shared_5: match the candidate corpus encoded with the shared five views.
PROMPT_TYPE="${PROMPT_TYPE:-prompt_5}"
USE_MEAN=no_mean
# Set USE_FIXED_ALPHA=true to use ALPHA directly; false keeps existing selection logic.
ALPHA="${ALPHA:-0.9}"
BETA="${BETA:-0.1}"
USE_FIXED_ALPHA="${USE_FIXED_ALPHA:-false}"
VIEW_POSITION_MODE="${VIEW_POSITION_MODE:-default}"
VIEW_POSITION_SUFFIX=""
case "${BASE_MODEL}" in
    llava-hf-llama3-llava-next-8b-hf|llava-hf-llava-v1.6-mistral-7b-hf)
        if [[ "${VIEW_POSITION_MODE,,}" == "restart_per_view" ]]; then VIEW_POSITION_SUFFIX="_viewpos_restart"; fi
        ;;
esac
DENSE_OUTPUT_ROOT="${DENSE_OUTPUT_ROOT:-dense_output}${VIEW_POSITION_SUFFIX}"
SPARSE_OUTPUT_ROOT="${SPARSE_OUTPUT_ROOT:-sparse_output}${VIEW_POSITION_SUFFIX}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./output}${VIEW_POSITION_SUFFIX}"
USE_GENERATED_VALIDATION_DATA="${USE_GENERATED_VALIDATION_DATA:-false}"
GENERATED_VALIDATION_DATA_ROOT="${GENERATED_VALIDATION_DATA_ROOT:-./generated_llava70b_data}"

FUSION_ALPHA_ARGS=()
if [[ "${USE_FIXED_ALPHA}" == "true" ]]; then
    FUSION_ALPHA_ARGS+=(--use_fixed_alpha)
fi

GENERATED_VALIDATION_ARGS=()
VALIDATION_PATH_SUFFIX=""
if [[ "${USE_GENERATED_VALIDATION_DATA}" == "true" ]]; then
    GENERATED_VALIDATION_ARGS+=(--use_generated_validation_data)
    GENERATED_VALIDATION_ARGS+=(--generated_validation_data_root "${GENERATED_VALIDATION_DATA_ROOT}")
    VALIDATION_PATH_SUFFIX="_generated_val"
fi


deepspeed --num_gpus=$GPUS --num_nodes=$NUM_NODES src/search.py --use_freeret_dense "${USE_FREERET_DENSE}" --use_freeret_prompt_constraints "${USE_FREERET_PROMPT_CONSTRAINTS}" --use_freeret_full_prompt "${USE_FREERET_FULL_PROMPT}" \
    --model_name_or_path ./checkpoints/${BASE_MODEL} \
    --per_device_batch_size 1 \
    --threads 16 \
    --dataset_name flickr \
    --dataset_split test \
    --fp16 \
    --passage_reps ${DENSE_OUTPUT_ROOT}/${BASE_MODEL}/${DATASET}/${TARGET_TYPE}/${FILTER}/${CALCULATE_TYPE}/${PROMPT_TYPE}/test/${EXPENDED_TOKENS}_${MANUAL}_${MANUAL_LENGTH}_${SPARSE_VALUE_TYPE}_${CLUSTER}_${REPS_LOC}_${EOL_TYPE}_${SPARSE_LOWER_OR_UPPER}_${USE_MEAN} \
    --sparse_index ${SPARSE_OUTPUT_ROOT}/${BASE_MODEL}/${DATASET}/${TARGET_TYPE}/${FILTER}/${CALCULATE_TYPE}/${PROMPT_TYPE}/test/${EXPENDED_TOKENS}_${MANUAL}_${MANUAL_LENGTH}_${SPARSE_VALUE_TYPE}_${CLUSTER}_${REPS_LOC}_${EOL_TYPE}_${SPARSE_LOWER_OR_UPPER}_${USE_MEAN} \
    --val_passage_reps ${DENSE_OUTPUT_ROOT}/${BASE_MODEL}/${DATASET}/${TARGET_TYPE}/${FILTER}/${CALCULATE_TYPE}/${PROMPT_TYPE}/val/${EXPENDED_TOKENS}_${MANUAL}_${MANUAL_LENGTH}_${SPARSE_VALUE_TYPE}_${CLUSTER}_${REPS_LOC}_${EOL_TYPE}_${SPARSE_LOWER_OR_UPPER}_${USE_MEAN}${VALIDATION_PATH_SUFFIX} \
    --val_sparse_index ${SPARSE_OUTPUT_ROOT}/${BASE_MODEL}/${DATASET}/${TARGET_TYPE}/${FILTER}/${CALCULATE_TYPE}/${PROMPT_TYPE}/val/${EXPENDED_TOKENS}_${MANUAL}_${MANUAL_LENGTH}_${SPARSE_VALUE_TYPE}_${CLUSTER}_${REPS_LOC}_${EOL_TYPE}_${SPARSE_LOWER_OR_UPPER}_${USE_MEAN}${VALIDATION_PATH_SUFFIX} \
    --output_dir ${OUTPUT_ROOT}/${BASE_MODEL}/${DATASET}/${TARGET_TYPE}/${FILTER}/${CALCULATE_TYPE}/${PROMPT_TYPE}/test/${EXPENDED_TOKENS}_${MANUAL}_${MANUAL_LENGTH}_${SPARSE_VALUE_TYPE}_${CLUSTER}_${REPS_LOC}_${EOL_TYPE}_${SPARSE_LOWER_OR_UPPER}_${USE_MEAN}/result \
    --depth 1000 \
    --remove_query \
    --query_type image \
    --use_gpu \
    --retrieval_batch_size 1 \
    --num_expended_tokens 0 \
    --alpha "${ALPHA}" \
    --beta "${BETA}" \
    "${FUSION_ALPHA_ARGS[@]}" \
    --reps_loc 'after_pad' \
    --eol_type disassembleeol_separate \
    --sparse_value_type sum \
    --sparse_lower_or_upper lower \
    --sparse_length 40 \
    --calculate_type concat \
    --prompt_type "${PROMPT_TYPE}" \
    --view_position_mode "${VIEW_POSITION_MODE:-default}" \
    "${GENERATED_VALIDATION_ARGS[@]}"
