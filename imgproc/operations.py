"""Операции из раздела 3 методички: гистограмма, фильтры, БПФ, пороги, морфология, геометрия."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .errors import ParameterError
from .io_utils import normalize, to_uint8

INTERPOLATIONS: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "area": cv2.INTER_AREA,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


# ---------------------------------------------------------------- гистограмма
def histogram(img: np.ndarray) -> np.ndarray:
    """Гистограмма яркости (256 бинов) полутонового изображения."""
    return np.bincount(img.ravel(), minlength=256)


def equalization_lut(img: np.ndarray, use_cdf_min: bool = True) -> np.ndarray:
    """Таблица преобразования эквализации по накопленной гистограмме.

    ``use_cdf_min=False`` — формула из методички ``cdf / N * 255``;
    ``use_cdf_min=True`` — с вычитанием минимума CDF (так работает ``cv2.equalizeHist``).
    """
    hist = histogram(img).astype(np.float64)
    cdf = hist.cumsum()
    total = cdf[-1]
    if not use_cdf_min:
        return np.round(cdf / total * 255).astype(np.uint8)
    first = hist[np.nonzero(hist)[0][0]]
    if first == total:  # изображение постоянное
        return np.arange(256, dtype=np.uint8)
    lut = np.round((cdf - first) / (total - first) * 255)
    return np.clip(lut, 0, 255).astype(np.uint8)


def equalize_manual(img: np.ndarray, use_cdf_min: bool = True) -> np.ndarray:
    """Эквализация гистограммы «вручную» через таблицу соответствия."""
    return equalization_lut(img, use_cdf_min)[img]


def clahe(img: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Адаптивная эквализация CLAHE."""
    if clip <= 0 or tile < 1:
        raise ParameterError("clip должен быть > 0, tile ≥ 1")
    return cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile))).apply(img)


# ------------------------------------------------------ линейная фильтрация
def unsharp(img: np.ndarray, sigma: float = 1.2, amount: float = 0.6) -> np.ndarray:
    """Повышение резкости (unsharp masking): ``img + amount·(img − blur)``."""
    if sigma <= 0:
        raise ParameterError("sigma должен быть > 0")
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def sobel_magnitude(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Модуль градиента Собеля (float32, без обрезки)."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=ksize)
    return cv2.magnitude(gx, gy)


def sobel(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Границы по Собелю, приведённые к uint8."""
    return cv2.convertScaleAbs(sobel_magnitude(img, ksize))


def canny(img: np.ndarray, low: float = 80, high: float | None = None) -> np.ndarray:
    """Бинарные границы Canny; верхний порог по умолчанию — ``2.25·low``."""
    if low <= 0:
        raise ParameterError("порог Canny должен быть > 0")
    return cv2.Canny(img, low, high if high else low * 2.25)


# ------------------------------------------------------------ частотная область
def spectrum(img: np.ndarray) -> np.ndarray:
    """Комплексный спектр с нулевой частотой в центре."""
    return np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))


def log_spectrum(img: np.ndarray) -> np.ndarray:
    """Логарифм амплитудного спектра, нормированный к 0…255 (для показа)."""
    return normalize(np.log1p(np.abs(spectrum(img))))


def _radius_grid(shape: tuple[int, int]) -> np.ndarray:
    """Расстояние каждого отсчёта спектра до центра."""
    h, w = shape
    y, x = np.ogrid[:h, :w]
    return np.sqrt((y - h // 2) ** 2 + (x - w // 2) ** 2)


def lowpass_mask(shape: tuple[int, int], radius: float, kind: str = "ideal", order: int = 2) -> np.ndarray:
    """Маска ФНЧ: ``ideal`` (круг) или ``butterworth`` (плавный край)."""
    if radius <= 0:
        raise ParameterError("radius должен быть > 0")
    r = _radius_grid(shape)
    if kind == "ideal":
        return (r <= radius).astype(np.float64)
    if kind == "butterworth":
        return 1.0 / (1.0 + (r / radius) ** (2 * order))
    raise ParameterError(f"неизвестный тип маски: {kind}")


def fft_filter(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Прямое БПФ → умножение на маску → обратное БПФ (float64, без обрезки)."""
    return np.real(np.fft.ifft2(np.fft.ifftshift(spectrum(img) * mask)))


def lowpass(img: np.ndarray, radius: float = 40, kind: str = "ideal") -> np.ndarray:
    """Фильтр нижних частот в частотной области."""
    return to_uint8(fft_filter(img, lowpass_mask(img.shape, radius, kind)))


def highpass(img: np.ndarray, radius: float = 40, kind: str = "ideal", offset: float = 128) -> np.ndarray:
    """Фильтр верхних частот; к результату добавляется сдвиг яркости ``offset``."""
    mask = 1.0 - lowpass_mask(img.shape, radius, kind)
    return to_uint8(fft_filter(img, mask) + offset)


def energy_fraction(img: np.ndarray, radii: list[float]) -> list[float]:
    """Доля энергии спектра внутри круга каждого радиуса."""
    power = np.abs(spectrum(img)) ** 2
    r = _radius_grid(img.shape)
    total = power.sum()
    return [float(power[r <= rad].sum() / total) for rad in radii]


# --------------------------------------------------------- пороги и морфология
def otsu(img: np.ndarray, blur: bool = True) -> tuple[float, np.ndarray]:
    """Порог Оцу после гауссова сглаживания 5×5; возвращает (порог, бинарное изображение)."""
    src = cv2.GaussianBlur(img, (5, 5), 0) if blur else img
    thr, binary = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(thr), binary


def fixed_threshold(img: np.ndarray, value: float) -> np.ndarray:
    """Бинаризация с заданным порогом."""
    if not 0 <= value <= 255:
        raise ParameterError("threshold должен лежать в диапазоне 0…255")
    return cv2.threshold(img, value, 255, cv2.THRESH_BINARY)[1]


def morphology(binary: np.ndarray, op: str, ksize: int = 5) -> np.ndarray:
    """Открытие (``open``) или закрытие (``close``) эллиптическим элементом."""
    if ksize < 1:
        raise ParameterError("размер структурного элемента должен быть ≥ 1")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(ksize), int(ksize)))
    flag = {"open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE}.get(op)
    if flag is None:
        raise ParameterError(f"неизвестная морфологическая операция: {op}")
    return cv2.morphologyEx(binary, flag, kernel)


def find_objects(binary: np.ndarray, min_area: int = 300) -> list[dict[str, Any]]:
    """Связные области площадью не меньше ``min_area``: площадь, центр, рамка."""
    n, _, stats, cent = cv2.connectedComponentsWithStats(binary, connectivity=8)
    found = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area >= min_area:
            found.append({"area": area, "cx": float(cent[i][0]), "cy": float(cent[i][1]),
                          "x": x, "y": y, "w": w, "h": h})
    return found


def draw_objects(binary: np.ndarray, min_area: int = 300) -> np.ndarray:
    """Цветная подложка с контурами (красные) и рамками (зелёные) найденных объектов."""
    canvas = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = [c for c in contours if cv2.contourArea(c) >= min_area]
    cv2.drawContours(canvas, big, -1, (0, 0, 255), 2)
    for c in big:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return canvas


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Пересечение к объединению для двух бинарных масок."""
    ma, mb = a > 0, b > 0
    union = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / union) if union else 1.0


# ------------------------------------------------------------------ геометрия
def rotate(img: np.ndarray, angle: float = 15, interp: str = "linear", border: str = "reflect") -> np.ndarray:
    """Поворот вокруг центра на ``angle`` градусов."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    mode = cv2.BORDER_REFLECT if border == "reflect" else cv2.BORDER_CONSTANT
    return cv2.warpAffine(img, m, (w, h), flags=INTERPOLATIONS[interp], borderMode=mode)


def resize(img: np.ndarray, scale: float, interp: str = "linear") -> np.ndarray:
    """Масштабирование в ``scale`` раз выбранным методом интерполяции."""
    if scale <= 0:
        raise ParameterError("scale должен быть > 0")
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=INTERPOLATIONS[interp])


def perspective(img: np.ndarray, shrink: float = 0.15) -> np.ndarray:
    """Перспективное преобразование: нижние углы сдвинуты внутрь на долю ``shrink``."""
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    dst = np.float32([[0, 0], [w, 0], [shrink * w, h], [(1 - shrink) * w, h]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h))


# --------------------------------------------------------------- квантование
def quantize(img: np.ndarray, bits: int) -> np.ndarray:
    """Равномерное квантование яркости до ``bits`` разрядов (значения — середины уровней)."""
    if not 1 <= bits <= 8:
        raise ParameterError("bits должен быть в диапазоне 1…8")
    step = 256 / 2**bits
    return to_uint8((np.floor(img / step) + 0.5) * step)


# ---------------------------------------------------------------- цвет (HSV)
def hsv_mask(img: np.ndarray, lower: tuple[int, int, int], upper: tuple[int, int, int]) -> np.ndarray:
    """Маска пикселей в диапазоне HSV, очищенная медианным фильтром."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    return cv2.medianBlur(mask, 5)
