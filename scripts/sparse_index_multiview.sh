#!/usr/bin/env bash
set -euo pipefail

# Set SPARSE_ROOT to the Stage 1 artifact printed by encode_multiview.sh for the desired dataset and direction.
# Example: SPARSE_ROOT="/path/to/whole-sparse-artifact" bash scripts/sparse_index_multiview.sh
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ACTION=index
exec bash "$SCRIPT_DIR/three_stage_retrieval_pipeline_multiview.sh" "$@"
