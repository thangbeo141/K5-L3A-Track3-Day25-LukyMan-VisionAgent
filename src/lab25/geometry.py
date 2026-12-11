"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    if not box_a or not box_b:
        return 0.0
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = area_a + area_b - intersection
    return intersection / union if area_a > 0 and area_b > 0 and union > 0 else 0.0


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return ["Box cần đúng 4 tọa độ."]
    if any(type(value) not in (int, float) for value in box):
        return ["Tọa độ phải là số nguyên hoặc số thực."]
    if any(isinstance(value, float) and not math.isfinite(value) for value in box):
        return ["Tọa độ phải hữu hạn."]

    xmin, ymin, xmax, ymax = box
    if not (0 <= xmin < xmax <= 1000 and 0 <= ymin < ymax <= 1000):
        return ["Tọa độ phải tăng theo từng trục và nằm trong khoảng 0–1000."]
    if not BOX_AREA_MIN < box_area_ratio(box) < BOX_AREA_MAX:
        return [f"Tỉ lệ diện tích phải nằm giữa {BOX_AREA_MIN} và {BOX_AREA_MAX}."]
    return []


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    errors = []
    for key in ("image_id", "category", "model_name"):
        if not isinstance(pred.get(key), str) or not pred[key].strip():
            errors.append(f"{key} must be a nonempty string")
    latency = pred.get("latency_ms")
    if type(latency) not in (int, float) or not math.isfinite(latency) or latency <= 0:
        errors.append("latency_ms must be positive and finite")
    if type(pred.get("abstain")) is not bool:
        errors.append("abstain must be bool")
    elif pred["abstain"]:
        if pred.get("decision") != "ABSTAIN" or pred.get("abstain_reason") not in ABSTAIN_REASONS:
            errors.append("invalid abstention decision/reason")
        if pred.get("box_norm1000") not in (None, []):
            errors.append("abstention must have no box")
    else:
        if pred.get("decision") not in ("APPROVE", "REJECT") or pred.get("abstain_reason") is not None:
            errors.append("invalid non-abstention decision/reason")
        errors.extend(box_errors(pred.get("box_norm1000")))
    return errors


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n == 0:
        return (0.0, 1.0)
    if not 0 <= k <= n or n < 0:
        raise ValueError("Require 0 <= k <= n")
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)
