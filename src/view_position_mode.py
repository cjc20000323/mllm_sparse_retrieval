"""Shared helpers for the optional packed-view position encoding mode."""
from __future__ import annotations

from typing import Sequence

import torch


DEFAULT_VIEW_POSITION_MODE = "default"
RESTART_VIEW_POSITION_MODE = "restart_per_view"
VIEW_POSITION_MODES = (DEFAULT_VIEW_POSITION_MODE, RESTART_VIEW_POSITION_MODE)
TARGET_LLAVA_FAMILIES = ("llava_llama", "llava_mistral")


def llava_family_from_path(value: str | None) -> str | None:
    path = str(value or "")
    if "llava-hf-llama3-llava-next-8b-hf" in path:
        return "llava_llama"
    if "llava-hf-llava-v1.6-mistral-7b-hf" in path:
        return "llava_mistral"
    return None


def normalize_view_position_mode(value: str | None) -> str:
    mode = str(value or DEFAULT_VIEW_POSITION_MODE).strip().lower()
    if mode not in VIEW_POSITION_MODES:
        raise ValueError(
            f"view_position_mode must be one of {VIEW_POSITION_MODES}, got {value!r}"
        )
    return mode


def restart_span_positions(
    positions: torch.Tensor,
    spans: Sequence[Sequence[tuple[int, int]]],
) -> torch.Tensor:
    """Restart every packed span at the first span's origin position.

    ``positions`` is the two-dimensional tensor used by LLaVA-style models.
    The caller keeps the existing attention mask unchanged; only the
    per-span positions are rewritten here.
    """
    if positions.ndim != 2:
        raise ValueError("restart_span_positions expects a 2D position tensor")
    if len(spans) != positions.shape[0]:
        raise ValueError(
            f"Expected {positions.shape[0]} span rows, got {len(spans)}"
        )
    for row, row_spans in enumerate(spans):
        if not row_spans:
            continue
        origin = positions[row, row_spans[0][0]].clone()
        for start, end in row_spans:
            if start < 0 or end <= start or end > positions.shape[1]:
                raise ValueError(f"Invalid view span ({start}, {end})")
            positions[row, start:end] = origin + torch.arange(
                end - start, dtype=positions.dtype, device=positions.device
            )
    return positions
