"""Ввод-вывод: чтение и запись изображений, поиск файлов, запись CSV.

Чтение и запись идут через ``np.fromfile`` / ``cv2.imdecode`` и ``cv2.imencode``:
обычный ``cv2.imread`` не открывает файлы, в пути к которым есть кириллица (Windows).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

from .errors import ImageIOError

SUPPORTED_EXT: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load(path: str | Path, gray: bool = False) -> np.ndarray:
    """Читает изображение; при любой проблеме выбрасывает ``ImageIOError``.

    :param path: путь к файлу.
    :param gray: True — вернуть полутоновой массив (H, W), иначе BGR (H, W, 3).
    """
    p = Path(path)
    if not p.is_file():
        raise ImageIOError(f"файл не найден: {p}")
    if p.suffix.lower() not in SUPPORTED_EXT:
        raise ImageIOError(
            f"неподдерживаемый формат «{p.suffix}» ({p.name}); "
            f"допустимы: {', '.join(SUPPORTED_EXT)}"
        )
    data = np.fromfile(str(p), dtype=np.uint8)
    if data.size == 0:
        raise ImageIOError(f"файл пуст: {p}")
    mode = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    try:
        img = cv2.imdecode(data, mode)
    except cv2.error as exc:  # повреждённый файл
        raise ImageIOError(f"не удалось декодировать {p.name}: {exc}") from exc
    if img is None:
        raise ImageIOError(f"не удалось декодировать файл: {p.name}")
    return img


def save(path: str | Path, img: np.ndarray) -> Path:
    """Сохраняет изображение (каталог создаётся автоматически)."""
    p = Path(path)
    if p.suffix.lower() not in SUPPORTED_EXT:
        raise ImageIOError(f"неподдерживаемое расширение для записи: {p.suffix}")
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix.lower(), img)
    if not ok:
        raise ImageIOError(f"не удалось закодировать {p.name}")
    buf.tofile(str(p))
    return p


def list_images(directory: str | Path) -> list[Path]:
    """Возвращает отсортированный список изображений каталога (непустой)."""
    d = Path(directory)
    if not d.is_dir():
        raise ImageIOError(f"каталог не найден: {d}")
    files = sorted(
        f for f in d.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXT
    )
    if not files:
        raise ImageIOError(f"в каталоге {d} нет изображений {SUPPORTED_EXT}")
    return files


def collect_inputs(path: str | Path) -> list[Path]:
    """Файл → список из одного файла; каталог → все изображения каталога."""
    p = Path(path)
    if p.is_dir():
        return list_images(p)
    if p.is_file():
        load(p)  # проверка формата и читаемости до начала работы
        return [p]
    raise ImageIOError(f"путь не найден: {p}")


def stage_path(out_dir: str | Path, src_stem: str, stage: str, ext: str = ".png") -> Path:
    """Имя файла этапа: ``<имя исходного>_<этап>.png``."""
    return Path(out_dir) / f"{src_stem}_{stage}{ext}"


def to_gray(img: np.ndarray) -> np.ndarray:
    """Переводит BGR в полутон (для полутонового возвращает копию)."""
    if img.ndim == 2:
        return img.copy()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_uint8(x: np.ndarray) -> np.ndarray:
    """Округляет, ограничивает диапазон 0…255 и приводит к uint8."""
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def normalize(img: np.ndarray) -> np.ndarray:
    """Линейно растягивает диапазон значений к 0…255."""
    a = img.astype(np.float64)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-9:
        return np.zeros(img.shape, np.uint8)
    return to_uint8((a - lo) / (hi - lo) * 255)


def write_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, object]],
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Записывает список словарей в CSV (UTF-8, разделитель — запятая)."""
    rows = list(rows)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return p
