# Human Shape Detection Using Binary Image Processing

A modular Python project that detects **human-like silhouette candidates** using classical Digital Image Processing (DIP). It deliberately exposes each stage—grayscale conversion, denoising, thresholding, morphology, connected components/contours, geometric filtering, and annotation—so parameters and intermediate masks can be inspected.

> **Important:** This is a silhouette/shape heuristic, not semantic human recognition. It works best when a person contrasts with the background or can be isolated by background subtraction. It may classify similarly shaped non-human objects as humans.

## 1. Features

- JPG/JPEG, PNG, BMP images; recorded video; webcam/live feed.
- Gaussian, median, bilateral, or no denoising.
- Optional MOG2 or running-average background subtraction.
- Manual/global, Otsu, adaptive mean, and adaptive Gaussian thresholding; invertible foreground polarity.
- Rectangular, elliptical, and cross structuring elements.
- Erosion, dilation, opening, closing, opening+closing, and hole filling.
- 8-connected component statistics plus external contours, bounding boxes, centroids, area, aspect ratio, extent, solidity, perimeter, circularity, Hu moments, optional convex hulls.
- Five-stage diagnostic view and CSV/JSON metric export.
- CLI, optional Streamlit image viewer, and a synthetic regression test.

## 2. Setup

Python 3.9+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

Optional GUI and tests:

```bash
pip install ".[gui,dev]"
```

## 3. Run

### Static image

```bash
human-shape-dip --image data/person.jpg --threshold otsu --invert \
  --morph open_close --element ellipse --morph-kernel 5 \
  --min-area 800 --min-aspect 1.2 --show --save-panel
```

Or without installing the console entry point:

```bash
python -m dip.cli --image data/person.jpg --threshold otsu --invert --show
```

Outputs are written to `outputs/`: `annotated.png`, `binary.png`, `cleaned.png`, `metrics.csv`, `metrics.json`, and optionally `diagnostics.png`.

### Recorded video

```bash
human-shape-dip --video data/clip.mp4 --background mog2 --threshold otsu \
  --morph open_close --show
```

### Webcam

```bash
human-shape-dip --webcam --background mog2 --threshold otsu --show
```

Press `q` in the OpenCV preview to stop. Background subtraction is stateful; use one pipeline instance for the whole stream.

### Streamlit viewer

```bash
streamlit run app.py
```

The viewer supports image upload and interactive threshold, denoising, morphology, and geometry controls. CLI currently provides the full image/video/webcam interface.

## 4. Pipeline theory and design

### Stage A — Input and preprocessing

OpenCV loads frames in BGR order. `to_gray` converts BGR/BGRA to 8-bit grayscale. A low-pass denoiser suppresses sensor noise before thresholding:
- **Gaussian:** smooths high-frequency noise; larger kernels blur edges more.
- **Median:** effective for impulse/salt-and-pepper noise while preserving edges.
- **Bilateral:** smooths within regions while preserving strong edges; slower.

Optional foreground extraction:
- **MOG2:** adaptive Gaussian-mixture background model; useful for a stationary camera and moving subjects.
- **Running average:** updates a temporal grayscale average and thresholds absolute difference. It is intentionally simple and sensitive to illumination changes.

The background mask is ANDed with the threshold mask. For MOG2, initial frames may be absorbed into the background model; allow warm-up time.

### Stage B — Binarization

The mask convention is foreground `255`, background `0`.
- **Manual/global:** `I(x,y) > T`; best when lighting and contrast are consistent.
- **Otsu:** selects a global threshold by minimizing within-class variance. Useful for bimodal histograms.
- **Adaptive mean/Gaussian:** local threshold based on a neighborhood; handles gradual non-uniform illumination but can amplify texture.

If the subject is dark on a bright background, use `--invert`. If it is bright on dark, leave inversion off. Always inspect the binary mask before tuning later stages.

### Stage C — Morphology

A structuring element probes local foreground geometry:
- **Erosion:** shrinks foreground; removes small bright specks and thin links, but can break limbs.
- **Dilation:** expands foreground; closes small gaps, but can merge nearby people.
- **Opening (erosion → dilation):** removes small foreground noise.
- **Closing (dilation → erosion):** seals narrow breaks and small holes.
- **Hole filling:** fills enclosed background components using SciPy `binary_fill_holes`; open gaps connected to the image border are not filled.

Ellipse is a useful general-purpose element; rectangle is more aggressive at corners; cross is less isotropic. Start with a 3–5 pixel kernel and one iteration. Large kernels can destroy shape detail or merge subjects.

### Stage D — Components and shape descriptors

`connectedComponentsWithStats` first measures 8-connected foreground components; `findContours(..., RETR_EXTERNAL, ...)` then obtains external silhouettes. For each contour:
- **Area:** contour area in pixels.
- **Aspect ratio:** bounding-box height / width; upright people often have a larger value. Sitting, crouching, or bent poses require a lower minimum.
- **Extent:** contour area / bounding-box area.
- **Solidity:** contour area / convex-hull area.
- **Perimeter:** contour boundary length.
- **Circularity:** `4πA / P²`; equals 1 for an ideal circle and decreases for elongated/irregular shapes.
- **Centroid:** moment-based `(cx, cy)`.
- **Hu moments:** seven scale/rotation-related shape invariants, exported in signed-log form.
- **Convex hull:** optional blue outline in annotation.

A candidate is accepted only if all configured geometric ranges pass. These are interpretable rules, not a trained classifier. `RETR_EXTERNAL` intentionally focuses on outer silhouette boundaries; the API returns hierarchy for extension to `RETR_TREE` if internal contour hierarchy is needed.

### Stage E — Visualization and outputs

The diagnostic panel shows Original → Grayscale/Denoised → Binary → Morphology Cleaned → Detected Shapes. Green boxes are accepted candidates; orange boxes are rejected candidates when enabled in configuration. Red dots are centroids; blue lines are convex hulls. CSV/JSON include scalar features and acceptance status.

## 5. Parameter tuning workflow

1. First obtain a clean foreground mask; select polarity and threshold mode.
2. If speckles remain, try median filtering or opening with a small element.
3. If the silhouette has tiny gaps, try closing, then hole filling.
4. Tune minimum area to reject noise and maximum area to reject a foreground/background region.
5. Tune height/width ratio for expected pose; lower it for sitting/bending.
6. Adjust extent and solidity only after inspecting representative subjects.
7. Use MOG2 for a mostly fixed camera and moving subject; give it time to initialize.

Suggested starting values are deliberately broad. There is no universal aspect ratio or solidity interval for every camera, body pose, distance, or crop.

## 6. Synthetic test and evaluation

Run:

```bash
pytest -q
```

The test constructs a simple high-contrast upright person-like shape and checks that the pipeline returns a valid binary mask and at least one accepted candidate.

For a meaningful evaluation set, collect labeled frames across:
- clean, high-contrast full-body silhouettes;
- cluttered indoor/outdoor backgrounds;
- overlapping people and partial occlusion;
- sitting, bending, walking, and side-view poses;
- low contrast clothing/background pairs;
- shadows, backlighting, and illumination changes;
- camera motion and moving background objects.

Record ground-truth person boxes or masks. Report precision, recall, F1, and intersection-over-union (IoU) at a declared matching threshold. The included project exports per-object features but does not claim benchmark accuracy because no labeled dataset is bundled.

## 7. Known limitations and mitigations

| Failure mode | Why it happens | Classical mitigation |
|---|---|---|
| Complex texture/background | Thresholding segments texture as foreground | Denoise; adaptive threshold carefully; MOG2; stronger area/shape filtering |
| Occlusion/overlapping people | Connected components merge into one blob | Smaller closing kernel; watershed/distance-transform split as a future extension |
| Clothing similar to background | Silhouette boundary disappears | Change viewpoint/lighting; background model; avoid expecting morphology to reconstruct missing pixels |
| Lighting shifts/shadows | Global thresholds and frame differences drift | Adaptive threshold; MOG2 shadow handling/tuning; normalize illumination |
| Non-human tall objects | Geometry overlaps human ranges | Add domain-specific rules, temporal tracking, or a learned classifier if semantics are required |
| Person cropped at image edge | Area, extent, and aspect ratio are distorted | Relax geometry limits and flag border-touching contours |
| Camera motion | Background model sees widespread motion | Stabilize video or use a static camera |

Binary processing cannot infer a human where the silhouette evidence is absent. For robust unconstrained detection, a trained detector or segmentation model is a better fit; this project is intended to make classical DIP behavior visible and tunable.

## 8. MATLAB equivalents

| Python / OpenCV / SciPy | MATLAB equivalent |
|---|---|
| `cv2.imread`, `cv2.VideoCapture` | `imread`, `VideoReader`, `webcam` |
| `cv2.cvtColor(..., COLOR_BGR2GRAY)` | `rgb2gray` |
| `GaussianBlur`, `medianBlur`, `bilateralFilter` | `imgaussfilt`, `medfilt2`, `imbilatfilt` |
| `cv2.threshold` (manual/Otsu) | `imbinarize(I,T)`, `imbinarize(I)` |
| `cv2.adaptiveThreshold` | `adaptthresh` + `imbinarize` |
| `getStructuringElement` | `strel('rectangle'/'disk'/'diamond', ...)` |
| `erode`, `dilate`, `morphologyEx` | `imerode`, `imdilate`, `imopen`, `imclose` |
| SciPy `binary_fill_holes` | `imfill(BW,'holes')` |
| `connectedComponentsWithStats` (optional) | `bwconncomp`, `regionprops` |
| `findContours`, `convexHull` | `bwboundaries`, `bwconvhull` |
| `moments`, Hu moments | `regionprops`; custom moment calculations |
| Matplotlib diagnostic panel | `subplot`, `imshow`, `title` |
| CSV/JSON export | `writetable`, `jsonencode` / `fopen` |

## 9. Module map

```text
human_shape_detection_dip/
├── app.py                 # Optional Streamlit image viewer
├── dip/
│   ├── config.py          # Tunable dataclasses
│   ├── preprocessing.py   # Gray conversion, denoise, background model
│   ├── binarization.py    # Manual, Otsu, adaptive threshold
│   ├── morphology.py      # Structuring elements, morphology, hole fill
│   ├── shape_analysis.py  # Contours, descriptors, annotation, export
│   ├── pipeline.py        # End-to-end orchestration
│   ├── visualization.py   # Five-panel diagnostic plot
│   └── cli.py             # Image/video/webcam CLI
├── tests/
│   └── test_pipeline.py
├── outputs/
├── requirements.txt
└── pyproject.toml
```

## 10. Notes for extension

- Add `cv2.connectedComponentsWithStats` when component-level statistics are preferred to contour area.
- Change `RETR_EXTERNAL` to `RETR_TREE` to inspect contour nesting/hierarchy.
- Add watershed splitting for touching people.
- Add temporal association (IoU or centroid distance) for stable IDs across video frames; current IDs are per-frame contour indices.
- Add a calibration profile per camera and pose class for more stable geometric rules.
