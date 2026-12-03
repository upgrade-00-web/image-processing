"""Вариант 11: обнаружение царапин на поверхности и измерение их длины.

Конвейер: сглаживание → фильтр Собеля → порог → морфология (закрытие, открытие) →
удаление мелких областей → скелетизация → длина по скелету.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from .errors import ImageIOError, ParameterError
from .io_utils import load, normalize
from .operations import morphology, otsu
from .filters import gaussian_filter

TOLERANCE_PX = 3  # допуск совпадения центральных линий, пиксели


@dataclass(frozen=True)
class PipelineParams:
    """Параметры конвейера.

    thr_method: ``robust`` — порог ``медиана + k·σ`` по карте градиента, где σ = 1,4826·MAD
    (k = ``thr``); ``otsu`` — порог Оцу (``thr`` игнорируется); ``fixed`` — фиксированный
    порог ``thr`` (0…255) по градиенту, нормированному на 99,9-й перцентиль.
    """

    sigma: float = 1.0          # σ предварительного гауссова сглаживания (0 — без сглаживания)
    sobel_ksize: int = 3        # размер ядра Собеля (1, 3, 5, 7)
    thr_method: str = "robust"  # robust | otsu | fixed
    thr: float = 4.0            # k (robust) или порог 0…255 (fixed)
    close_ksize: int = 7        # структурный элемент закрытия
    open_ksize: int = 3         # структурный элемент открытия
    min_area: int = 120         # минимальная площадь области, px

    def __post_init__(self) -> None:
        if self.sigma < 0:
            raise ParameterError("sigma не может быть отрицательным")
        if self.sobel_ksize not in (1, 3, 5, 7):
            raise ParameterError("sobel_ksize должен быть 1, 3, 5 или 7")
        if self.thr_method not in ("robust", "otsu", "fixed"):
            raise ParameterError("thr_method должен быть robust, otsu или fixed")
        if self.thr_method == "robust" and self.thr <= 0:
            raise ParameterError("для robust параметр thr (k) должен быть > 0")
        if self.thr_method == "fixed" and not 0 < self.thr <= 255:
            raise ParameterError("для fixed порог должен лежать в диапазоне (0, 255]")
        if self.close_ksize < 1 or self.open_ksize < 1:
            raise ParameterError("размеры структурных элементов должны быть ≥ 1")
        if self.min_area < 1:
            raise ParameterError("min_area должен быть ≥ 1")

    def label(self) -> str:
        """Строка параметров для CSV."""
        thr = "otsu" if self.thr_method == "otsu" else f"{self.thr_method}:{self.thr:g}"
        return (f"sigma={self.sigma:g} sobel={self.sobel_ksize} thr={thr} "
                f"close={self.close_ksize} open={self.open_ksize}")


@dataclass
class PipelineResult:
    """Промежуточные и итоговые результаты одного прогона."""

    smooth: np.ndarray
    gradient: np.ndarray        # нормированный модуль Собеля, uint8
    threshold_value: float
    binary: np.ndarray          # после порога
    morphed: np.ndarray         # после морфологии и фильтра площади
    skeleton: np.ndarray        # бинарный скелет (0/255)
    components: list[dict] = field(default_factory=list)  # по связным областям


def skeleton_length(skel: np.ndarray) -> float:
    """Длина скелета: горизонтальные/вертикальные шаги — 1, диагональные — √2.

    Диагональная связь не считается, если пиксели уже соединены через ортогонального
    соседа (так исключаются «треугольники» и завышение длины).
    """
    s = skel > 0
    if not s.any():
        return 0.0
    right = s[:, :-1] & s[:, 1:]
    down = s[:-1, :] & s[1:, :]
    d1 = s[:-1, :-1] & s[1:, 1:] & ~(s[:-1, 1:] | s[1:, :-1])  # диагональ ↘
    d2 = s[:-1, 1:] & s[1:, :-1] & ~(s[:-1, :-1] | s[1:, 1:])  # диагональ ↙
    return float(right.sum() + down.sum() + math.sqrt(2) * (d1.sum() + d2.sum()))


def gradient_magnitude(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Модуль градиента Собеля √(Gx² + Gy²), float32 (без нормировки)."""
    return cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize),
    )


def robust_sigma(mag: np.ndarray) -> tuple[float, float]:
    """Медиана и робастное СКО (1,4826·MAD) карты градиента."""
    med = float(np.median(mag))
    return med, (1.4826 * float(np.median(np.abs(mag - med))) or 1e-6)


def run_pipeline(gray: np.ndarray, p: PipelineParams,
                 timings: dict[str, float] | None = None) -> PipelineResult:
    """Выполняет конвейер над полутоновым изображением.

    Если передан словарь ``timings``, в него записывается время этапов (секунды).
    """
    if gray.ndim != 2:
        raise ParameterError("конвейер ожидает полутоновое изображение")
    t0 = time.perf_counter()

    def tick(stage: str) -> None:
        nonlocal t0
        now = time.perf_counter()
        if timings is not None:
            timings[stage] = timings.get(stage, 0.0) + (now - t0)
        t0 = now

    smooth = gaussian_filter(gray, p.sigma) if p.sigma > 0 else gray.copy()
    tick("smooth")
    mag = gradient_magnitude(smooth, p.sobel_ksize)
    tick("sobel")
    top = float(np.percentile(mag, 99.9)) or 1.0
    grad = np.clip(mag / top * 255, 0, 255).astype(np.uint8)  # для показа и Оцу
    if p.thr_method == "robust":
        med, sigma_r = robust_sigma(mag)
        thr_abs = med + p.thr * sigma_r
    elif p.thr_method == "otsu":
        thr_abs = otsu(grad, blur=False)[0] / 255 * top
    else:
        thr_abs = p.thr / 255 * top
    binary = ((mag > thr_abs) * 255).astype(np.uint8)
    thr = thr_abs / top * 255  # порог в единицах нормированного градиента
    tick("threshold")
    closed = morphology(binary, "close", p.close_ksize)
    opened = morphology(closed, "open", p.open_ksize)
    # фильтр площади
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    keep = np.zeros(opened.shape, np.uint8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= p.min_area:
            x, y, w, h = (int(stats[i, c]) for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                      cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            keep[y:y + h, x:x + w][labels[y:y + h, x:x + w] == i] = 255
    tick("morphology")
    skel = (skeletonize(keep > 0) * 255).astype(np.uint8)
    tick("skeleton")
    comps = []
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(keep, connectivity=8)
    for i in range(1, n2):
        x, y, w, h = (int(stats2[i, c]) for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                   cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        box = lab2[y:y + h, x:x + w] == i
        part = np.where(box, skel[y:y + h, x:x + w], 0).astype(np.uint8)
        comps.append({"id": i, "area": int(stats2[i, cv2.CC_STAT_AREA]), "length": skeleton_length(part),
                      "skeleton_px": int((part > 0).sum())})
    tick("length")
    return PipelineResult(smooth, grad, float(thr), binary, keep, skel, comps)


# --------------------------------------------------------------- эталон
def load_ground_truth(image_path: str | Path) -> tuple[np.ndarray, dict] | None:
    """Загружает эталон для ``images/<имя>.png``: (метки центральных линий, запись JSON).

    Возвращает None, если рядом нет ``gt/<имя>_labels.png`` (изображение без разметки).
    """
    p = Path(image_path)
    label_file = p.parent / "gt" / f"{p.stem}_labels.png"
    json_file = p.parent / "ground_truth.json"
    if not label_file.is_file() or not json_file.is_file():
        return None
    labels = load(label_file, gray=True)
    for rec in json.loads(json_file.read_text(encoding="utf-8")):
        if rec["image"] == p.stem:
            return labels, rec
    return None


def tolerance_mask(labels: np.ndarray, size: int = 5) -> np.ndarray:
    """Эталонная маска с допуском: центральные линии, расширенные до ``size`` px (0/255)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate((labels > 0).astype(np.uint8) * 255, kernel)


def centerline_scores(skel: np.ndarray, labels: np.ndarray, tol: int = TOLERANCE_PX) -> dict[str, float]:
    """Точность, полнота и F1 по центральным линиям с допуском ``tol`` пикселей."""
    gt = labels > 0
    sk = skel > 0
    if not sk.any() or not gt.any():
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    dist_to_gt = ndi.distance_transform_edt(~gt)
    dist_to_sk = ndi.distance_transform_edt(~sk)
    precision = float((dist_to_gt[sk] <= tol).mean())
    recall = float((dist_to_sk[gt] <= tol).mean())
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def per_scratch_lengths(skel: np.ndarray, labels: np.ndarray, record: dict) -> list[dict]:
    """Для каждой эталонной царапины — измеренная длина скелета в её окрестности."""
    out = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOLERANCE_PX + 1,) * 2)
    for s in record["scratches"]:
        zone = cv2.dilate((labels == s["id"]).astype(np.uint8), kernel) > 0
        measured = skeleton_length(np.where(zone, skel, 0))
        true = float(s["length"])
        out.append({"scratch": s["id"], "true_length": true, "measured_length": measured,
                    "error": measured - true, "error_pct": (measured - true) / true * 100})
    return out
