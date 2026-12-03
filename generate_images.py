"""Генерация тестового набора: поверхности с царапинами (вариант 11) и эталонная разметка.

Изображения синтетические (допускается разделом 5.1 методички). Для каждой поверхности
сохраняются: ``images/<имя>.png`` и эталон ``images/gt/<имя>_labels.png`` (метка 1…n —
номер царапины, 0 — фон) и ``images/ground_truth.json`` с истинными длинами.

Запуск: ``python generate_images.py``. Результат детерминирован (фиксированный seed).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

SIZE = 512
SS = 2  # коэффициент суперсэмплинга для гладких линий
ROOT = Path(__file__).parent

# имя, seed, число царапин, контраст царапин, толщина (px), СКО текстуры
CONFIGS = [
    ("surface_01", 11, 6, 70, (2, 3), 6.0),
    ("surface_02", 22, 9, 55, (2, 3), 8.0),
    ("surface_03", 33, 12, 50, (1, 2), 7.0),
    ("surface_04", 44, 8, 42, (2, 4), 8.0),
]


def make_background(rng: np.random.Generator, texture_sigma: float) -> np.ndarray:
    """Шлифованный металл: горизонтальные штрихи, неравномерная засветка, пылинки."""
    n = SIZE * SS
    noise = rng.normal(0, 1, (n, n)).astype(np.float32)
    streaks = cv2.GaussianBlur(noise, (0, 0), sigmaX=22 * SS, sigmaY=0.8 * SS)
    streaks = streaks / streaks.std() * texture_sigma
    fine = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 1.2 * SS)
    fine = fine / fine.std() * texture_sigma * 0.35
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    light = 118 + 28 * np.exp(-(((x - 0.35) ** 2 + (y - 0.4) ** 2) / 0.18)) - 10 * y
    bg = light + streaks + fine
    for _ in range(35):  # пылинки / питтинг
        cx, cy = rng.integers(0, n, 2)
        r = int(rng.integers(1, 3)) * SS
        cv2.circle(bg, (int(cx), int(cy)), r, float(rng.choice([-25, 25])), -1, cv2.LINE_AA)
    return bg


def random_scratch(rng: np.random.Generator, taken: np.ndarray) -> list[tuple[float, float]] | None:
    """Случайная ломаная-царапина (3–5 точек), не пересекающая уже нарисованные."""
    for _ in range(200):
        length = rng.uniform(70, 230)
        angle = rng.uniform(0, math.pi)
        x0, y0 = rng.uniform(30, SIZE - 30, 2)
        pts = [(x0, y0)]
        for _ in range(int(rng.integers(2, 5))):
            angle += rng.normal(0, 0.18)
            step = length / 4
            x0, y0 = pts[-1][0] + step * math.cos(angle), pts[-1][1] + step * math.sin(angle)
            pts.append((x0, y0))
        if not all(15 < px < SIZE - 15 and 15 < py < SIZE - 15 for px, py in pts):
            continue
        probe = np.zeros_like(taken)
        cv2.polylines(probe, [np.round(np.array(pts) * SS).astype(np.int32)], False, 1, 25 * SS)
        if (probe & taken).any():
            continue
        return pts
    return None


def polyline_length(pts: list[tuple[float, float]]) -> float:
    """Истинная длина ломаной, пиксели."""
    return float(sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)))


def make_surface(name: str, seed: int, n_scratches: int, contrast: float,
                 thickness: tuple[int, int], tex_sigma: float) -> dict:
    """Строит одну поверхность; возвращает запись для ground_truth.json."""
    rng = np.random.default_rng(seed)
    bg = make_background(rng, tex_sigma)
    n = SIZE * SS
    taken = np.zeros((n, n), np.uint8)
    labels = np.zeros((n, n), np.uint8)
    scratches = []
    for idx in range(1, n_scratches + 1):
        pts = random_scratch(rng, taken)
        if pts is None:
            continue
        thick = int(rng.integers(thickness[0], thickness[1] + 1))
        poly = [np.round(np.array(pts) * SS).astype(np.int32)]
        layer = np.zeros((n, n), np.float32)
        cv2.polylines(layer, poly, False, 1.0, thick * SS, cv2.LINE_AA)
        sign = 1 if rng.random() < 0.7 else -1  # светлая или тёмная царапина
        bg += sign * contrast * rng.uniform(0.75, 1.0) * layer
        cv2.polylines(taken, poly, False, 1, 25 * SS)
        cv2.polylines(labels, poly, False, idx, 1)  # центральная линия
        scratches.append({"id": idx, "length": round(polyline_length(pts), 2),
                          "thickness": thick, "points": [[round(a, 1), round(b, 1)] for a, b in pts]})
    img = cv2.resize(np.clip(bg, 0, 255).astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    # эталонная центральная линия: рисуем заново в исходном масштабе
    gt = np.zeros((SIZE, SIZE), np.uint8)
    for s in scratches:
        cv2.polylines(gt, [np.round(np.array(s["points"])).astype(np.int32)], False, s["id"], 1)
    root = ROOT / "images"
    (root / "gt").mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(str(root / f"{name}.png"))
    ok, buf = cv2.imencode(".png", gt)
    buf.tofile(str(root / "gt" / f"{name}_labels.png"))
    return {"image": name, "scratches": scratches}


def main() -> None:
    """Генерирует все поверхности и записывает ground_truth.json."""
    records = [make_surface(*cfg) for cfg in CONFIGS]
    out = ROOT / "images" / "ground_truth.json"
    out.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in records:
        total = sum(s["length"] for s in r["scratches"])
        print(f"{r['image']}: царапин {len(r['scratches'])}, суммарная длина {total:.1f} px")


if __name__ == "__main__":
    main()
