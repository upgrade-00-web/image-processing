"""Метрики качества: MSE, PSNR, SSIM, энтропия, контраст; замер времени работы."""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from skimage.metrics import structural_similarity


def _check(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"формы изображений не совпадают: {a.shape} и {b.shape}")


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Среднеквадратичная ошибка (оба массива приводятся к float64)."""
    _check(a, b)
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(d * d))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Пиковое отношение сигнал/шум, дБ (для идентичных изображений — inf)."""
    m = mse(a, b)
    if m == 0:
        return float("inf")
    return float(10 * np.log10(255.0**2 / m))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Индекс структурного сходства (data_range = 255)."""
    _check(a, b)
    channel_axis = None if a.ndim == 2 else 2
    return float(structural_similarity(a, b, data_range=255, channel_axis=channel_axis))


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Карта SSIM для полутоновых изображений (для визуализации искажений)."""
    _check(a, b)
    _, full = structural_similarity(a, b, data_range=255, full=True)
    return full


def evaluate(ref: np.ndarray, img: np.ndarray) -> dict[str, float]:
    """MSE, PSNR и SSIM изображения ``img`` относительно эталона ``ref``."""
    return {"mse": mse(ref, img), "psnr": psnr(ref, img), "ssim": ssim(ref, img)}


def entropy(img: np.ndarray) -> float:
    """Энтропия гистограммы яркости, бит/пиксель."""
    p = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    p /= p.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def rms_contrast(img: np.ndarray) -> float:
    """Среднеквадратичный контраст (СКО яркости)."""
    return float(img.astype(np.float64).std())


def timed(func: Callable[..., Any], *args: Any, repeats: int = 2, **kwargs: Any) -> tuple[Any, float]:
    """Вызывает функцию ``repeats`` раз, возвращает (результат, минимальное время, с)."""
    best = float("inf")
    result = None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        best = min(best, time.perf_counter() - t0)
    return result, best
