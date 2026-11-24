#!/usr/bin/env bash
set -euo pipefail

# Example: DATASET=flickr QUERY_TYPE=text STAGE1_METHOD=sparse bash scripts/encode_multiview.sh
# Set MODEL_PATH to a local LLaVA-NeXT or Qwen-VL Instruct checkpoint to override the default.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ACTION=encode
exec bash "$SCRIPT_DIR/three_stage_retrieval_pipeline_multiview.sh" "$@"
