"""Morphological cleanup and binary hole filling."""
import cv2
import numpy as np
from scipy import ndimage
from .config import MorphologyConfig

def structuring_element(shape: str, size: int) -> np.ndarray:
    """Create rectangular, elliptical, or cross-shaped structuring element."""
    k = max(1, int(size))
    kind = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE,
            "cross": cv2.MORPH_CROSS}.get(shape.lower())
    if kind is None:
        raise ValueError(f"Unknown structuring element: {shape}")
    return cv2.getStructuringElement(kind, (k, k))

def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed background regions; open boundaries remain unfilled."""
    binary = mask > 0
    return (ndimage.binary_fill_holes(binary).astype(np.uint8) * 255)

def clean_mask(mask: np.ndarray, config: MorphologyConfig) -> np.ndarray:
    """Apply configured morphology and optional connected hole filling."""
    op = config.operation.lower()
    kernel = structuring_element(config.shape, config.kernel_size)
    n = max(1, int(config.iterations))
    if op == "none":
        result = mask.copy()
    elif op == "erode":
        result = cv2.erode(mask, kernel, iterations=n)
    elif op == "dilate":
        result = cv2.dilate(mask, kernel, iterations=n)
    elif op == "open":
        result = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=n)
    elif op == "close":
        result = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=n)
    elif op == "open_close":
        result = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=n)
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel, iterations=n)
    else:
        raise ValueError(f"Unknown morphology operation: {config.operation}")
    return fill_holes(result) if config.fill_holes else result
