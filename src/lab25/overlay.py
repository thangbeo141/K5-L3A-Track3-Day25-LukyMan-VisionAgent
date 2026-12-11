"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    return [round(v * size / 1000) for v, size in zip(box, (img_w, img_h, img_w, img_h))]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(3, round(min(image.size) / 250))
    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if box is not None:
            pixels = norm1000_to_pixels(box, *image.size)
            draw.rectangle(pixels, outline=color, width=width)
            draw.text((pixels[0] + width, pixels[1] + width), label, fill=color)
    if caption:
        # Default Pillow fonts may not support Vietnamese on older installations.
        caption = caption.encode("ascii", "replace").decode("ascii")
        bounds = draw.textbbox((5, 5), caption)
        draw.rectangle((0, 0, bounds[2] + 5, bounds[3] + 5), fill="black")
        draw.text((5, 5), caption, fill="white")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG")
    return out_path
