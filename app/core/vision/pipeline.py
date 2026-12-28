"""ID-card detection, orientation, and the top-half classification crop."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from app.config import settings


_ID_CLASS = "id card"
_PASSPORT_CLASS = "passport"


def rotate_to_upright(image: np.ndarray, predicted_angle: str) -> np.ndarray:
    if predicted_angle == "90":
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if predicted_angle == "180":
        return cv2.rotate(image, cv2.ROTATE_180)
    if predicted_angle == "270":
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image


def _projection_variance(binary: np.ndarray, angle: float) -> float:
    crop_h, crop_w = binary.shape
    matrix = cv2.getRotationMatrix2D((crop_w / 2, crop_h / 2), float(angle), 1.0)
    rotated = cv2.warpAffine(binary, matrix, (crop_w, crop_h), flags=cv2.INTER_NEAREST)
    return float(np.var(rotated.sum(axis=1, dtype=np.float64)))


def skew_angle(gray: np.ndarray, max_deg: float = 10, step: float = 0.2) -> float:
    """Angle, in degrees, that makes text rows horizontal.

    Two-stage coarse-to-fine search on a downscaled binarized copy (max edge
    1000 px): first sweeps 1.0 deg steps, then refines +/-1.0 deg at `step`.
    """
    height, width = gray.shape
    margin_y, margin_x = int(height * 0.04), int(width * 0.04)
    cropped = gray[margin_y:height - margin_y, margin_x:width - margin_x]
    max_edge = max(cropped.shape)
    if max_edge > 1000:
        scale = 1000.0 / max_edge
        cropped = cv2.resize(cropped, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    binary = cv2.threshold(cropped, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    coarse_step = max(1.0, float(step))
    coarse_best, best_score = 0.0, -1.0
    for angle in np.arange(-max_deg, max_deg + coarse_step * 0.5, coarse_step):
        score = _projection_variance(binary, float(angle))
        if score > best_score:
            coarse_best, best_score = float(angle), score

    if step >= coarse_step:
        return coarse_best

    best = coarse_best
    lo = max(-max_deg, coarse_best - coarse_step)
    hi = min(max_deg, coarse_best + coarse_step)
    for angle in np.arange(lo, hi + step * 0.5, step):
        score = _projection_variance(binary, float(angle))
        if score > best_score:
            best, best_score = float(angle), score
    return best


def _rotation_canvas(width: int, height: int, angle: float) -> tuple[np.ndarray, int, int]:
    """Rotation that keeps the whole page inside the frame.

    The extra margin is white. Rotating inside the original size clips the corners.
    """
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    radians = np.deg2rad(abs(angle))
    cosine, sine = float(np.cos(radians)), float(np.sin(radians))
    bound_w = int(np.ceil(height * sine + width * cosine))
    bound_h = int(np.ceil(height * cosine + width * sine))
    matrix[0, 2] += (bound_w - width) / 2
    matrix[1, 2] += (bound_h - height) / 2
    return matrix, bound_w, bound_h


def _crop_to_original_size(image: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Restore exact original (orig_h, orig_w) after rotation expansion.

    If vertical height increased, trim excess rows from the top.
    If horizontal width increased, trim excess columns evenly from both sides.
    """
    cur_h, cur_w = image.shape[:2]
    y0 = max(0, cur_h - orig_h)
    y1 = y0 + min(orig_h, cur_h)
    dw = max(0, cur_w - orig_w)
    x0 = dw // 2
    x1 = x0 + min(orig_w, cur_w)
    return image[y0:y1, x0:x1]


def deskew(image: np.ndarray, min_deg: float = 0.3) -> tuple[np.ndarray, float]:
    """Rotate the full-resolution image once by the angle found on a downscaled copy.

    Angles below min_deg are left alone so the interpolation does not blur the page.
    Output dimensions are cropped back to match the input (H, W) so downstream
    vision-token shapes stay stable and avoid cuDNN/CUDA graph recompilation.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angle = skew_angle(gray)
    if abs(angle) < min_deg:
        return image, angle
    height, width = gray.shape
    matrix, bound_w, bound_h = _rotation_canvas(width, height, angle)
    corrected = cv2.warpAffine(
        image, matrix, (bound_w, bound_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    corrected = _crop_to_original_size(corrected, height, width)
    return corrected, angle


CLASSIFY_TOP_FRACTION = 0.40


def top_crop(image: np.ndarray, fraction: float = CLASSIFY_TOP_FRACTION) -> np.ndarray:
    height = image.shape[0]
    if height < 2:
        return image
    cut = max(1, min(height, round(height * fraction)))
    return image[:cut, :]


def top_half(image: np.ndarray) -> np.ndarray:
    return top_crop(image, 0.5)


class VisionModels:
    def __init__(self):
        self.detector = YOLO(settings.ID_MODEL_PATH)
        self.orientation = YOLO(settings.ORIENT_MODEL_PATH)

    def detect(self, image: np.ndarray) -> tuple[list[tuple[int, int, int, int]], bool]:
        """Return id-card boxes and whether any passport box was present."""
        results = self.detector.predict(
            source=image,
            conf=settings.ID_DETECT_CONF,
            imgsz=settings.ID_DETECT_IMGSZ,
            verbose=False,
        )
        id_boxes: list[tuple[int, int, int, int]] = []
        saw_passport = False
        boxes = results[0].boxes
        if boxes is None:
            return id_boxes, saw_passport
        for box in boxes:
            class_id = int(box.cls[0].item())
            class_name = str(self.detector.names.get(class_id, class_id))
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
            if class_name == _ID_CLASS or class_id == 0:
                id_boxes.append((x1, y1, x2, y2))
            elif class_name == _PASSPORT_CLASS or class_id == 1:
                saw_passport = True
        return id_boxes, saw_passport

    def upright(self, image: np.ndarray) -> np.ndarray:
        results = self.orientation.predict(
            source=image,
            imgsz=settings.ORIENT_IMGSZ,
            verbose=False,
        )
        top1 = int(results[0].probs.top1)
        angle = str(self.orientation.names[top1])
        return rotate_to_upright(image, angle)


def read_bgr(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image


def write_bgr(path: str | Path, image: np.ndarray, jpeg_quality: int = 92) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    params = (
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        if destination.suffix.lower() in {".jpg", ".jpeg"}
        else []
    )
    if not cv2.imwrite(str(destination), image, params):
        raise OSError(f"Could not write {destination}")
    return str(destination)


def crop_box(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, x1))
    x2 = max(x1 + 1, min(width, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(y1 + 1, min(height, y2))
    return image[y1:y2, x1:x2]
