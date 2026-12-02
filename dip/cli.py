"""Command-line interface for image, video-file, and webcam processing."""
import argparse
from pathlib import Path
import cv2
from .config import PreprocessConfig, ThresholdConfig, MorphologyConfig, ShapeConfig
from .pipeline import HumanShapePipeline
from .shape_analysis import export_metrics
from .visualization import show_diagnostics

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Classical binary DIP human silhouette detector")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="Input JPG/PNG/BMP image")
    src.add_argument("--video", help="Input video file")
    src.add_argument("--webcam", action="store_true", help="Use default webcam")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--threshold", choices=["manual", "otsu", "adaptive_mean", "adaptive_gaussian"], default="otsu")
    p.add_argument("--threshold-value", type=int, default=100)
    p.add_argument("--invert", action="store_true")
    p.add_argument("--blur", choices=["none", "gaussian", "median", "bilateral"], default="gaussian")
    p.add_argument("--kernel", type=int, default=5)
    p.add_argument("--background", choices=["none", "mog2", "running"], default="none")
    p.add_argument("--morph", choices=["none", "erode", "dilate", "open", "close", "open_close"], default="open_close")
    p.add_argument("--element", choices=["rect", "ellipse", "cross"], default="ellipse")
    p.add_argument("--morph-kernel", type=int, default=3)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--no-fill-holes", action="store_true")
    p.add_argument("--min-area", type=int, default=500)
    p.add_argument("--max-area", type=int, default=None)
    p.add_argument("--min-aspect", type=float, default=1.2)
    p.add_argument("--max-aspect", type=float, default=6.0)
    p.add_argument("--min-solidity", type=float, default=0.45)
    p.add_argument("--show", action="store_true", help="Show diagnostic window/panel")
    p.add_argument("--save-panel", action="store_true", help="Save diagnostic panel for image input")
    p.add_argument("--csv", default="metrics.csv")
    p.add_argument("--json", default="metrics.json")
    return p

def main() -> None:
    args = build_parser().parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    pre = PreprocessConfig(blur=args.blur, kernel_size=args.kernel, background=args.background)
    th = ThresholdConfig(mode=args.threshold, value=args.threshold_value, invert=args.invert)
    morph = MorphologyConfig(operation=args.morph, shape=args.element,
                             kernel_size=args.morph_kernel, iterations=args.iterations,
                             fill_holes=not args.no_fill_holes)
    shape = ShapeConfig(min_area=args.min_area, max_area=args.max_area,
                        min_aspect_ratio=args.min_aspect, max_aspect_ratio=args.max_aspect,
                        min_solidity=args.min_solidity)
    pipeline = HumanShapePipeline(pre, th, morph, shape)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"Could not read image: {args.image}")
        result = pipeline.process(frame)
        cv2.imwrite(str(outdir / "annotated.png"), result["annotated"])
        cv2.imwrite(str(outdir / "binary.png"), result["binary"])
        cv2.imwrite(str(outdir / "cleaned.png"), result["cleaned"])
        export_metrics(result["objects"], str(outdir / args.csv), str(outdir / args.json))
        if args.show or args.save_panel:
            show_diagnostics(result, save_path=str(outdir / "diagnostics.png") if args.save_panel else None,
                             show=args.show)
        print(f"Candidates: {len(result['objects'])}; accepted: {sum(o['accepted'] for o in result['objects'])}")
        print(f"Outputs written to: {outdir.resolve()}")
        return

    source = 0 if args.webcam else args.video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source}")
    writer = None
    all_rows = []
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = pipeline.process(frame)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(outdir / "annotated_video.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 25.0, (w, h))
            writer.write(result["annotated"])
            for obj in result["objects"]:
                row = {k: v for k, v in obj.items() if k not in ("contour", "hull")}
                row["frame"] = frame_index
                all_rows.append(row)
            if args.show:
                cv2.imshow("Human Shape Detection - press q to quit", result["annotated"])
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_index += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    import csv, json
    if all_rows:
        with open(outdir / args.csv, "w", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer_csv.writeheader()
            writer_csv.writerows(all_rows)
    with open(outdir / args.json, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    print(f"Processed {frame_index} frames. Outputs written to: {outdir.resolve()}")

if __name__ == "__main__":
    main()
