"""Global, Otsu, and adaptive binary thresholding."""
import cv2
import numpy as np
from .config import ThresholdConfig

def make_binary(gray: np.ndarray, config: ThresholdConfig) -> np.ndarray:
    """Return uint8 mask with foreground=255 and background=0."""
    mode = config.mode.lower()
    if mode == "manual":
        _, mask = cv2.threshold(gray, int(config.value), 255, cv2.THRESH_BINARY)
    elif mode == "otsu":
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif mode in ("adaptive_mean", "adaptive_gaussian"):
        block = max(3, int(config.adaptive_block_size))
        if block % 2 == 0:
            block += 1
        method = cv2.ADAPTIVE_THRESH_MEAN_C if mode == "adaptive_mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        mask = cv2.adaptiveThreshold(gray, 255, method, cv2.THRESH_BINARY, block, config.adaptive_c)
    else:
        raise ValueError(f"Unknown threshold mode: {config.mode}")
    if config.invert:
        mask = cv2.bitwise_not(mask)
    return mask

def combine_foreground(binary: np.ndarray, background_mask: np.ndarray) -> np.ndarray:
    """Restrict thresholded pixels to pixels identified as foreground."""
    bg = cv2.threshold(background_mask, 127, 255, cv2.THRESH_BINARY)[1]
    return cv2.bitwise_and(binary, bg)
