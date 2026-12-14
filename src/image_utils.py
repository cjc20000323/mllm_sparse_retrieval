"""Model-independent Pillow image conversion helpers."""
from __future__ import annotations


def palette_safe_rgb(image):
    """Convert a Pillow image to RGB without warning on byte-valued palette alpha."""
    if image.mode == "P" and isinstance(image.info.get("transparency"), bytes):
        image = image.convert("RGBA")
    return image.convert("RGB")
