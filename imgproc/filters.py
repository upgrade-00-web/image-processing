"""Фильтры подавления шума (вариант 13) и сетки параметров для экспериментов."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from .errors import ParameterError


def _odd(value: int, name: str) -> int:
    """Проверяет, что размер окна — нечётное целое число ≥ 1."""
    if int(value) != value or value < 1 or int(value) % 2 == 0:
        raise ParameterError(f"{name} должен быть нечётным целым ≥ 1, получено {value}")
    return int(value)


def _positive(value: float, name: str) -> float:
    """Проверяет, что значение строго положительно."""
    if value is None or value <= 0:
        raise ParameterError(f"{name} должен быть > 0, получено {value}")
    return float(value)


def box_filter(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Усредняющий (box) фильтр ``ksize × ksize``."""
    k = _odd(ksize, "ksize")
    return cv2.blur(img, (k, k), borderType=cv2.BORDER_REFLECT)


def gaussian_filter(img: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    """Гауссово размытие; размер ядра подбирается автоматически по σ."""
    s = _positive(sigma, "sigma")
    return cv2.GaussianBlur(img, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Медианный фильтр с квадратным окном ``ksize × ksize``."""
    k = _odd(ksize, "ksize")
    return cv2.medianBlur(img, k)


def bilateral_filter(img: np.ndarray, sigma_color: float = 50.0, sigma_space: float = 5.0) -> np.ndarray:
    """Двусторонний фильтр: сглаживает однородные области, сохраняя перепады."""
    sc = _positive(sigma_color, "sigma_color")
    ss = _positive(sigma_space, "sigma_space")
    return cv2.bilateralFilter(img, 0, sc, ss)


def nlm_filter(img: np.ndarray, h: float = 10.0) -> np.ndarray:
    """Нелокальное среднее (OpenCV fastNlMeansDenoising), полутоновое изображение."""
    hh = _positive(h, "h")
    if img.ndim == 3:
        return cv2.fastNlMeansDenoisingColored(img, None, hh, hh, 7, 21)
    return cv2.fastNlMeansDenoising(img, None, hh, 7, 21)


@dataclass(frozen=True)
class FilterSpec:
    """Описание метода: функция, значения по умолчанию и сетка параметров."""

    name: str
    title: str
    func: Callable[..., np.ndarray]
    default: dict[str, Any]
    grid: tuple[dict[str, Any], ...]


FILTERS: dict[str, FilterSpec] = {
    "box": FilterSpec(
        "box", "Усреднение (box)", box_filter, {"ksize": 5},
        tuple({"ksize": k} for k in (3, 5, 7, 9)),
    ),
    "gaussian": FilterSpec(
        "gaussian", "Гаусс", gaussian_filter, {"sigma": 1.2},
        tuple({"sigma": s} for s in (0.6, 0.8, 1.2, 1.6, 2.0)),
    ),
    "median": FilterSpec(
        "median", "Медиана", median_filter, {"ksize": 3},
        tuple({"ksize": k} for k in (3, 5, 7, 9)),
    ),
    "bilateral": FilterSpec(
        "bilateral", "Двусторонний", bilateral_filter,
        {"sigma_color": 50.0, "sigma_space": 5.0},
        tuple(
            {"sigma_color": c, "sigma_space": s}
            for c, s in ((25, 3), (40, 3), (50, 5), (75, 5), (100, 7))
        ),
    ),
    "nlm": FilterSpec(
        "nlm", "Нелокальное среднее", nlm_filter, {"h": 10.0},
        tuple({"h": h} for h in (5, 8, 12, 16, 20)),
    ),
}

_SHORT = {"ksize": "k", "sigma": "σ", "sigma_color": "σc", "sigma_space": "σs", "h": "h"}


def param_label(params: dict[str, Any], short: bool = False) -> str:
    """Строка параметров: ``sigma=1.2`` (CSV) или ``σ=1.2`` (подписи графиков)."""
    parts = []
    for key, value in params.items():
        name = _SHORT[key] if short else key
        parts.append(f"{name}={value:g}" if isinstance(value, float) else f"{name}={value}")
    return (", " if short else " ").join(parts)
