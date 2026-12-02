"""Configuration dataclasses for the DIP pipeline."""
from dataclasses import dataclass
from typing import Optional

@dataclass
class PreprocessConfig:
    blur: str = "gaussian"       # none | gaussian | median | bilateral
    kernel_size: int = 5         # odd integer
    bilateral_sigma: float = 50.0
    background: str = "none"     # none | mog2 | running
    history: int = 500
    var_threshold: float = 16.0
    learning_rate: float = -1.0

@dataclass
class ThresholdConfig:
    mode: str = "otsu"           # manual | otsu | adaptive_mean | adaptive_gaussian
    value: int = 100
    adaptive_block_size: int = 31
    adaptive_c: float = 5.0
    invert: bool = False

@dataclass
class MorphologyConfig:
    operation: str = "open_close"  # none | erode | dilate | open | close | open_close
    shape: str = "ellipse"         # rect | ellipse | cross
    kernel_size: int = 3
    iterations: int = 1
    fill_holes: bool = True

@dataclass
class ShapeConfig:
    min_area: int = 500
    max_area: Optional[int] = None
    min_aspect_ratio: float = 1.2  # height / width
    max_aspect_ratio: float = 6.0
    min_extent: float = 0.15
    max_extent: float = 0.95
    min_solidity: float = 0.45
    min_circularity: float = 0.0
    max_circularity: float = 1.1
    use_convex_hull: bool = True
    draw_rejected: bool = False
