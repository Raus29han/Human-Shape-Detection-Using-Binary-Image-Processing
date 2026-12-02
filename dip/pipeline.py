"""End-to-end classical DIP pipeline."""
from dataclasses import asdict
from typing import Any, Dict, Optional
import cv2
import numpy as np
from .config import PreprocessConfig, ThresholdConfig, MorphologyConfig, ShapeConfig
from .preprocessing import ForegroundExtractor, preprocess
from .binarization import make_binary, combine_foreground
from .morphology import clean_mask
from .shape_analysis import analyze_shapes, annotate, connected_component_stats

class HumanShapePipeline:
    """Reusable pipeline; retain one instance for stateful video background models."""
    def __init__(self, pre: Optional[PreprocessConfig] = None,
                 threshold: Optional[ThresholdConfig] = None,
                 morphology: Optional[MorphologyConfig] = None,
                 shapes: Optional[ShapeConfig] = None):
        self.pre = pre or PreprocessConfig()
        self.threshold = threshold or ThresholdConfig()
        self.morphology = morphology or MorphologyConfig()
        self.shapes = shapes or ShapeConfig()
        self.foreground = ForegroundExtractor(self.pre)

    def process(self, frame: np.ndarray) -> Dict[str, Any]:
        """Process one BGR frame and return every intermediate DIP stage."""
        gray, bg_mask = preprocess(frame, self.pre, self.foreground)
        binary = make_binary(gray, self.threshold)
        if bg_mask is not None:
            binary = combine_foreground(binary, bg_mask)
        cleaned = clean_mask(binary, self.morphology)
        components = connected_component_stats(cleaned)
        objects, hierarchy = analyze_shapes(cleaned, self.shapes)
        annotated = annotate(frame, objects, self.shapes)
        return {"original": frame, "gray": gray, "background_mask": bg_mask,
                "binary": binary, "cleaned": cleaned, "annotated": annotated,
                "components": components, "objects": objects, "hierarchy": hierarchy}
