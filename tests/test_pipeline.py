import numpy as np
import cv2
from dip.config import PreprocessConfig, ThresholdConfig, MorphologyConfig, ShapeConfig
from dip.pipeline import HumanShapePipeline

def test_synthetic_upright_silhouette_is_detected():
    image = np.full((300, 200, 3), 245, np.uint8)
    # Simple synthetic upright person-like silhouette.
    cv2.circle(image, (100, 55), 22, (20, 20, 20), -1)
    cv2.rectangle(image, (72, 80), (128, 185), (20, 20, 20), -1)
    cv2.line(image, (80, 105), (45, 165), (20, 20, 20), 12)
    cv2.line(image, (120, 105), (155, 165), (20, 20, 20), 12)
    cv2.line(image, (88, 180), (75, 270), (20, 20, 20), 15)
    cv2.line(image, (112, 180), (125, 270), (20, 20, 20), 15)
    pipeline = HumanShapePipeline(
        PreprocessConfig(blur="gaussian", kernel_size=3),
        ThresholdConfig(mode="otsu", invert=True),
        MorphologyConfig(operation="close", kernel_size=5, fill_holes=True),
        ShapeConfig(min_area=500, min_aspect_ratio=1.2, max_aspect_ratio=6.0,
                    min_extent=0.05, min_solidity=0.2)
    )
    result = pipeline.process(image)
    assert result["cleaned"].dtype == np.uint8
    assert set(np.unique(result["cleaned"])).issubset({0, 255})
    assert any(obj["accepted"] for obj in result["objects"])
