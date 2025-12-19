#!/usr/bin/env python3
"""Convert an image into a pencil-sketch effect.

Algorithm (classic): grayscale -> invert -> gaussian blur -> dodge blend.

Usage:
  python pencil_sketch.py input.jpg
  python pencil_sketch.py input.jpg --output output.png --blur 18
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def dodge_blend(gray: np.ndarray, blurred_inv: np.ndarray) -> np.ndarray:
    """Dodge blend: result = gray * 255 / (255 - blurred_inv)."""
    denom = 255.0 - blurred_inv.astype(np.float32)
    denom = np.clip(denom, 1.0, 255.0)
    out = (gray.astype(np.float32) * 255.0) / denom
    return np.clip(out, 0, 255).astype(np.uint8)


def pencil_sketch(img: Image.Image, blur_radius: float) -> Image.Image:
    gray = img.convert("L")
    inv = Image.fromarray(255 - np.array(gray), mode="L")
    blurred = inv.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    gray_np = np.array(gray)
    blurred_np = np.array(blurred)
    sketch_np = dodge_blend(gray_np, blurred_np)

    return Image.fromarray(sketch_np, mode="L")


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert a photo into a pencil sketch.")
    parser.add_argument("input", type=Path, help="Path to input image (jpg/png/webp)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (default: <input_stem>_sketch.png)",
    )
    parser.add_argument(
        "--blur",
        type=float,
        default=18.0,
        help="Gaussian blur radius (higher = softer sketch). Default: 18",
    )

    args = parser.parse_args()

    in_path: Path = args.input
    if not in_path.exists():
        raise SystemExit(f"Input file not found: {in_path}")

    out_path: Path = args.output or (in_path.with_name(f"{in_path.stem}_sketch.png"))

    with Image.open(in_path) as im:
        im = im.convert("RGB")
        sketch = pencil_sketch(im, blur_radius=args.blur)
        sketch.save(out_path)

    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
