"""Connected components, contours, geometric descriptors, and annotation."""
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
from .config import ShapeConfig

def _safe_ratio(a: float, b: float) -> float:
    return float(a / b) if b else 0.0

def connected_component_stats(mask: np.ndarray) -> List[Dict[str, int]]:
    """Return foreground connected-component statistics (excluding background label 0)."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    components: List[Dict[str, int]] = []
    for label in range(1, count):
        x, y, width, height, area = (int(v) for v in stats[label])
        cx, cy = centroids[label]
        components.append({
            "label": label, "x": x, "y": y, "width": width,
            "height": height, "area": area,
            "centroid_x": int(round(cx)), "centroid_y": int(round(cy))
        })
    return components

def analyze_shapes(mask: np.ndarray, config: ShapeConfig) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Find external contours, calculate features, and mark accepted candidates."""
    contours, hierarchy = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = mask.shape[:2]
    objects: List[Dict[str, Any]] = []
    for idx, contour in enumerate(contours):
        area = float(cv2.contourArea(contour))
        x, y, w, h = cv2.boundingRect(contour)
        perimeter = float(cv2.arcLength(contour, True))
        aspect = _safe_ratio(h, w)
        extent = _safe_ratio(area, w * h)
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = _safe_ratio(area, hull_area)
        circularity = _safe_ratio(4.0 * np.pi * area, perimeter * perimeter)
        moments = cv2.moments(contour)
        cx = _safe_ratio(moments["m10"], moments["m00"])
        cy = _safe_ratio(moments["m01"], moments["m00"])
        hu = cv2.HuMoments(moments).flatten()
        hu_log = [-float(np.sign(v) * np.log10(abs(v))) if v != 0 else 0.0 for v in hu]
        max_area = config.max_area if config.max_area is not None else h_img * w_img * 0.9
        accepted = (
            config.min_area <= area <= max_area and
            config.min_aspect_ratio <= aspect <= config.max_aspect_ratio and
            config.min_extent <= extent <= config.max_extent and
            solidity >= config.min_solidity and
            config.min_circularity <= circularity <= config.max_circularity
        )
        objects.append({
            "id": idx + 1, "area": area, "bbox_x": x, "bbox_y": y,
            "bbox_width": w, "bbox_height": h, "aspect_ratio": aspect,
            "extent": extent, "solidity": solidity, "perimeter": perimeter,
            "circularity": circularity, "centroid_x": cx, "centroid_y": cy,
            "hu_moments_log": hu_log, "accepted": bool(accepted),
            "contour": contour, "hull": hull
        })
    return objects, hierarchy

def annotate(frame: np.ndarray, objects: List[Dict[str, Any]], config: ShapeConfig) -> np.ndarray:
    """Draw candidate geometry and concise metrics on a BGR frame."""
    out = frame.copy()
    for obj in objects:
        if not obj["accepted"] and not config.draw_rejected:
            continue
        x, y, w, h = (obj["bbox_x"], obj["bbox_y"], obj["bbox_width"], obj["bbox_height"])
        color = (0, 220, 0) if obj["accepted"] else (0, 165, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        center = (int(obj["centroid_x"]), int(obj["centroid_y"]))
        cv2.circle(out, center, 4, (0, 0, 255), -1)
        if config.use_convex_hull:
            cv2.polylines(out, [obj["hull"]], True, (255, 100, 0), 1)
        label = f'#{obj["id"]} A:{obj["area"]:.0f} AR:{obj["aspect_ratio"]:.2f} S:{obj["solidity"]:.2f}'
        cv2.putText(out, label, (x, max(18, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out

def export_metrics(objects: List[Dict[str, Any]], csv_path: str = None, json_path: str = None) -> None:
    """Export per-object scalar features; contour arrays are intentionally omitted."""
    import csv, json
    rows = [{k: v for k, v in obj.items() if k not in ("contour", "hull")} for obj in objects]
    if csv_path:
        fields = list(rows[0].keys()) if rows else ["id", "area", "accepted"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    if json_path:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
