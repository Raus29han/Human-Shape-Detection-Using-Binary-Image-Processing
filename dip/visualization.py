"""Matplotlib diagnostic panel for transparent pipeline inspection."""
import matplotlib.pyplot as plt
import cv2
import numpy as np

def show_diagnostics(result: dict, title: str = "Human Shape Detection - DIP stages",
                     save_path: str = None, show: bool = True) -> None:
    """Display original, grayscale, binary, cleaned mask, and final annotation."""
    panels = [
        ("Original", cv2.cvtColor(result["original"], cv2.COLOR_BGR2RGB)),
        ("Grayscale / Denoised", result["gray"]),
        ("Binary Mask", result["binary"]),
        ("Morphology Cleaned", result["cleaned"]),
        ("Detected Human Shapes", cv2.cvtColor(result["annotated"], cv2.COLOR_BGR2RGB))
    ]
    fig, axes = plt.subplots(1, 5, figsize=(20, 5))
    fig.suptitle(title)
    for ax, (name, image) in zip(axes, panels):
        ax.imshow(image, cmap="gray" if image.ndim == 2 else None)
        ax.set_title(name)
        ax.axis("off")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
