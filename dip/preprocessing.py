"""Image conversion, denoising, and optional foreground extraction."""
from typing import Optional, Tuple
import cv2
import numpy as np
from .config import PreprocessConfig

class ForegroundExtractor:
    """Stateful background subtractor for video streams."""
    def __init__(self, config: PreprocessConfig):
        self.config = config
        self.subtractor = None
        self.average: Optional[np.ndarray] = None
        if config.background == "mog2":
            self.subtractor = cv2.createBackgroundSubtractorMOG2(
                history=config.history, varThreshold=config.var_threshold,
                detectShadows=False
            )

    def apply(self, frame: np.ndarray) -> Optional[np.ndarray]:
        if self.config.background == "none":
            return None
        if self.config.background == "mog2":
            return self.subtractor.apply(frame, learningRate=self.config.learning_rate)
        if self.config.background == "running":
            gray = to_gray(frame).astype(np.float32)
            if self.average is None:
                self.average = gray.copy()
                return np.zeros_like(gray, dtype=np.uint8)
            diff = cv2.absdiff(gray, cv2.convertScaleAbs(self.average))
            _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            cv2.accumulateWeighted(gray, self.average, 0.02)
            return mask
        raise ValueError(f"Unknown background mode: {self.config.background}")

def to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert BGR/RGB or grayscale input to 8-bit grayscale."""
    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {frame.shape}")
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray

def denoise(gray: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Apply a selected denoising filter. Kernel size is normalized to odd."""
    mode = config.blur.lower()
    if mode == "none":
        return gray.copy()
    k = max(1, int(config.kernel_size))
    if k % 2 == 0:
        k += 1
    if mode == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)
    if mode == "median":
        return cv2.medianBlur(gray, k)
    if mode == "bilateral":
        return cv2.bilateralFilter(gray, k, config.bilateral_sigma, config.bilateral_sigma)
    raise ValueError(f"Unknown blur mode: {config.blur}")

def preprocess(frame: np.ndarray, config: PreprocessConfig,
               foreground: Optional[ForegroundExtractor] = None
               ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return denoised grayscale and optional background-subtraction mask."""
    gray = denoise(to_gray(frame), config)
    bg_mask = foreground.apply(frame) if foreground else None
    return gray, bg_mask
