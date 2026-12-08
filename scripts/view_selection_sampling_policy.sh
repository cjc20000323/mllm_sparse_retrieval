#!/usr/bin/env bash
# Shared view-selection sampling policy. Empty preserves existing selection behavior.
if [[ -n "${VIEW_SELECTION_SAMPLING_POLICY:-}" ]]; then
    case "${VIEW_SELECTION_SAMPLING_POLICY}" in
        legacy|corpus_multiround|corpus_single_fixed|corpus_single_auto) ;;
        *)
            echo "Invalid VIEW_SELECTION_SAMPLING_POLICY: ${VIEW_SELECTION_SAMPLING_POLICY}" >&2
            exit 2
            ;;
    esac
    export VIEW_SELECTION_SAMPLING_POLICY
fi
