"""Эксперименты варианта 11: прогоны с разными параметрами, метрики и таблицы."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from . import metrics, plots
from .errors import ImageIOError
from .io_utils import load, save, stage_path, to_gray, write_csv
from .noise import DEFAULT_SEED, NoiseSpec, add_noise
from .report import Figure, Section, Table, write_table
from .scratches import (PipelineParams, PipelineResult, centerline_scores, load_ground_truth,
                        per_scratch_lengths, run_pipeline, tolerance_mask)
from .stats import Row, mean, metric_mean, ordered_unique, select, std

BASE = PipelineParams()

SOBEL_VALUES = (1, 3, 5, 7)
SIGMA_VALUES = (0.0, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0)
K_VALUES = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
FIXED_VALUES = (30.0, 60.0, 90.0)
CLOSE_VALUES = (1, 3, 5, 7, 9, 11, 15)
OPEN_VALUES = (1, 3, 5)
NOISE_VALUES = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0)
NOISE_SIGMAS = (0.6, 1.0, 2.0)
GRID_SIGMA = (0.0, 0.6, 0.8, 1.0, 1.5, 2.0)
GRID_K = (3.0, 4.0, 5.0, 6.0)
GRID_CLOSE = (5, 7, 9)
GRID_OPEN = (1, 3)

CSV_COLUMNS = [
    "experiment", "image", "params", "sigma", "sobel_ksize", "thr_method", "thr", "close_ksize",
    "open_ksize", "noise_sigma", "mse", "psnr", "ssim", "time_ms", "precision", "recall", "f1",
    "n_true", "n_found", "len_true", "len_found", "len_err_pct", "len_mae_pct",
]


@dataclass
class Sample:
    """Изображение с эталонной разметкой."""

    name: str
    path: Path
    gray: np.ndarray
    labels: np.ndarray
    record: dict
    ref_mask: np.ndarray


def load_samples(paths: list[Path]) -> list[Sample]:
    """Загружает изображения с разметкой; файлы без эталона пропускаются."""
    samples = []
    for p in paths:
        gt = load_ground_truth(p)
        if gt is None:
            continue
        labels, rec = gt
        samples.append(Sample(p.stem, p, load(p, gray=True), labels, rec, tolerance_mask(labels)))
    if not samples:
        raise ImageIOError(
            "для режима benchmark нужны изображения с эталонной разметкой "
            "(images/gt/<имя>_labels.png и images/ground_truth.json); "
            "создайте их командой: python generate_images.py")
    return samples


def run_case(sample: Sample, params: PipelineParams, experiment: str, noise_sigma: float = 0.0,
             seed: int = DEFAULT_SEED, repeats: int = 1) -> Row:
    """Один прогон конвейера: метрики относительно эталона и время."""
    gray = sample.gray if noise_sigma <= 0 else add_noise(sample.gray, NoiseSpec("gauss", noise_sigma), seed)
    res, sec = metrics.timed(run_pipeline, gray, params, repeats=repeats)
    q = metrics.evaluate(sample.ref_mask, res.morphed)
    sc = centerline_scores(res.skeleton, sample.labels)
    per = per_scratch_lengths(res.skeleton, sample.labels, sample.record)
    len_true = float(sum(s["length"] for s in sample.record["scratches"]))
    len_found = float(sum(c["length"] for c in res.components))
    return {
        "experiment": experiment, "image": sample.name, "params": params.label(),
        "sigma": params.sigma, "sobel_ksize": params.sobel_ksize, "thr_method": params.thr_method,
        "thr": params.thr, "close_ksize": params.close_ksize, "open_ksize": params.open_ksize,
        "noise_sigma": noise_sigma,
        "mse": q["mse"], "psnr": min(q["psnr"], 100.0), "ssim": q["ssim"], "time_ms": sec * 1000,
        "precision": sc["precision"], "recall": sc["recall"], "f1": sc["f1"],
        "n_true": len(sample.record["scratches"]), "n_found": len(res.components),
        "len_true": len_true, "len_found": len_found,
        "len_err_pct": (len_found - len_true) / len_true * 100,
        "len_mae_pct": mean([abs(x["error_pct"]) for x in per]),
    }


def collect(samples: list[Sample], seed: int = DEFAULT_SEED,
            log: Callable[[str], None] = print) -> list[Row]:
    """Выполняет все серии экспериментов и возвращает строки результатов."""
    rows: list[Row] = []

    def series(experiment: str, variants: list[tuple[PipelineParams, float]], repeats: int = 1) -> None:
        for params, noise in variants:
            for s in samples:
                rows.append(run_case(s, params, experiment, noise, seed, repeats))
        log(f"  {experiment}: {len(variants)} вариантов × {len(samples)} изобр.")

    series("baseline", [(BASE, 0.0)], repeats=3)
    series("sobel", [(replace(BASE, sobel_ksize=k), 0.0) for k in SOBEL_VALUES])
    series("sigma", [(replace(BASE, sigma=s), 0.0) for s in SIGMA_VALUES])
    series("threshold", (
        [(replace(BASE, thr=k), 0.0) for k in K_VALUES]
        + [(replace(BASE, thr_method="otsu"), 0.0)]
        + [(replace(BASE, thr_method="fixed", thr=t), 0.0) for t in FIXED_VALUES]))
    series("morph", [(replace(BASE, close_ksize=c, open_ksize=o), 0.0)
                     for c in CLOSE_VALUES for o in OPEN_VALUES])
    series("noise", [(replace(BASE, sigma=s), n) for s in NOISE_SIGMAS for n in NOISE_VALUES])
    series("grid", [(replace(BASE, sigma=s, thr=k, close_ksize=c, open_ksize=o), 0.0)
                    for s in GRID_SIGMA for k in GRID_K for c in GRID_CLOSE for o in GRID_OPEN])
    tuned = best_config(rows)
    log(f"  лучшая конфигурация по сетке: {tuned.label()}")
    series("tuned", [(tuned, 0.0)], repeats=3)
    return rows


def best_config(rows: list[Row]) -> PipelineParams:
    """Параметры с максимальным средним F1 по сетке (при равенстве — меньшая ошибка длины)."""
    groups: dict[str, list[Row]] = {}
    for r in select(rows, experiment="grid"):
        groups.setdefault(r["params"], []).append(r)
    best = max(groups.values(), key=lambda g: (round(metric_mean(g, "f1"), 6),
                                                -abs(metric_mean(g, "len_err_pct"))))
    r = best[0]
    return PipelineParams(sigma=r["sigma"], sobel_ksize=r["sobel_ksize"], thr_method=r["thr_method"],
                          thr=r["thr"], close_ksize=r["close_ksize"], open_ksize=r["open_ksize"])


# ------------------------------------------------------------------ таблицы
def _agg(rows: list[Row], label: str | float | int) -> list:
    """Строка таблицы: среднее по изображениям для основных метрик."""
    return [label, metric_mean(rows, "mse"), metric_mean(rows, "psnr"), metric_mean(rows, "ssim"),
            metric_mean(rows, "precision"), metric_mean(rows, "recall"), metric_mean(rows, "f1"),
            metric_mean(rows, "len_err_pct"), metric_mean(rows, "len_mae_pct"),
            metric_mean(rows, "time_ms")]


SWEEP_HEADERS = ["MSE", "PSNR, дБ", "SSIM", "Точность", "Полнота", "F1",
                 "Ошибка суммарной длины, %", "Ср. модуль ошибки по царапинам, %", "Время, мс"]
SWEEP_DIGITS = {"MSE": 0, "PSNR, дБ": 2, "SSIM": 3, "Точность": 3, "Полнота": 3, "F1": 3,
                "Ошибка суммарной длины, %": 1, "Ср. модуль ошибки по царапинам, %": 1, "Время, мс": 1}
SWEEP_BEST = {"PSNR, дБ": "max", "SSIM": "max", "MSE": "min", "F1": "max",
              "Время, мс": "min"}


def sweep_table(rows: list[Row], experiment: str, name: str, title: str, first_col: str,
                key: Callable[[Row], object], label: Callable[[object], object] = lambda v: v,
                note: str = "") -> Table:
    """Таблица серии: одна строка на значение параметра, значения усреднены по изображениям."""
    sel = select(rows, experiment=experiment)
    keys: list[object] = []
    for r in sel:
        if key(r) not in keys:
            keys.append(key(r))
    body = [_agg([r for r in sel if key(r) == k], label(k)) for k in keys]
    return Table(name, title, [first_col] + SWEEP_HEADERS, body, digits=3, best=SWEEP_BEST, note=note,
                 col_digits=SWEEP_DIGITS)


def build_tables(samples: list[Sample], rows: list[Row], tuned: PipelineParams) -> dict[str, Table]:
    """Строит все итоговые таблицы эксперимента."""
    T: dict[str, Table] = {}

    T["images"] = Table(
        "images", "Тестовые изображения и эталонная разметка",
        ["Изображение", "Размер, px", "Царапин", "Суммарная длина, px", "Мин. длина, px",
         "Макс. длина, px", "Толщина, px"],
        [[s.name, f"{s.gray.shape[1]}×{s.gray.shape[0]}", len(s.record["scratches"]),
          sum(x["length"] for x in s.record["scratches"]),
          min(x["length"] for x in s.record["scratches"]),
          max(x["length"] for x in s.record["scratches"]),
          f"{min(x['thickness'] for x in s.record['scratches'])}–"
          f"{max(x['thickness'] for x in s.record['scratches'])}"] for s in samples],
        digits=1, note="Изображения синтетические; длины — длины ломаных, по которым рисовались царапины.")

    T["params"] = Table(
        "params", "Параметры конвейера и их значения по умолчанию",
        ["Параметр", "Смысл", "По умолчанию", "Исследуемые значения"],
        [["sigma", "σ гауссова сглаживания перед Собелем, px", f"{BASE.sigma:g}",
          ", ".join(f"{v:g}" for v in SIGMA_VALUES)],
         ["sobel_ksize", "размер ядра Собеля", str(BASE.sobel_ksize), ", ".join(map(str, SOBEL_VALUES))],
         ["thr (k)", "порог: медиана + k·σ_MAD градиента", f"{BASE.thr:g}",
          ", ".join(f"{v:g}" for v in K_VALUES)],
         ["thr_method", "robust / otsu / fixed", BASE.thr_method, "robust, otsu, fixed 30/60/90"],
         ["close_ksize", "эллиптический элемент закрытия, px", str(BASE.close_ksize),
          ", ".join(map(str, CLOSE_VALUES))],
         ["open_ksize", "эллиптический элемент открытия, px", str(BASE.open_ksize),
          ", ".join(map(str, OPEN_VALUES))],
         ["min_area", "минимальная площадь области, px", str(BASE.min_area), "не варьируется"]],
        digits=0)

    T["baseline"] = Table(
        "baseline_per_image", "Базовая конфигурация и подобранная конфигурация по изображениям",
        ["Изображение", "Конфигурация", "Найдено / истинно", "PSNR, дБ", "SSIM", "F1",
         "Длина найдена, px", "Длина истинная, px", "Ошибка длины, %", "Время, мс"],
        [[r["image"], tag, f"{r['n_found']} / {r['n_true']}", r["psnr"], r["ssim"], r["f1"],
          r["len_found"], r["len_true"], r["len_err_pct"], r["time_ms"]]
         for tag, exp in (("базовая", "baseline"), ("подобранная", "tuned"))
         for r in select(rows, experiment=exp)],
        digits=2, best={"F1": "max"},
        col_digits={"Длина найдена, px": 1, "Длина истинная, px": 1, "Ошибка длины, %": 1, "Время, мс": 1,
                    "SSIM": 3, "F1": 3},
        note=f"Подобранная конфигурация: {tuned.label()} (максимум среднего F1 по сетке).")

    T["sobel"] = sweep_table(rows, "sobel", "sobel", "Влияние размера ядра Собеля",
                             "Ядро Собеля", lambda r: r["sobel_ksize"],
                             note="Размер 1 в OpenCV — ядро 3×1 без встроенного сглаживания.")
    T["sigma"] = sweep_table(rows, "sigma", "sigma", "Влияние предварительного сглаживания σ",
                             "σ, px", lambda r: r["sigma"], lambda v: f"{v:g}",
                             note="σ = 0 — без сглаживания.")

    def thr_key(r: Row) -> str:
        if r["thr_method"] == "otsu":
            return "Оцу"
        return f"robust k={r['thr']:g}" if r["thr_method"] == "robust" else f"fixed {r['thr']:g}"

    T["threshold"] = sweep_table(
        rows, "threshold", "threshold", "Сравнение способов пороговой обработки",
        "Порог", thr_key,
        note="robust — медиана + k·1,4826·MAD; Оцу — по гистограмме градиента; fixed — по шкале 0…255.")
    T["close"] = sweep_table(
        [r for r in rows if r["experiment"] == "morph" and r["open_ksize"] == BASE.open_ksize],
        "morph", "close", f"Влияние размера структурного элемента закрытия (открытие {BASE.open_ksize}×{BASE.open_ksize})",
        "Закрытие, px", lambda r: r["close_ksize"])

    # морфология: сетка закрытие × открытие по F1
    morph = select(rows, experiment="morph")
    T["morph"] = Table(
        "morph_grid", "F1 в зависимости от размеров закрытия (строки) и открытия (столбцы)",
        ["Закрытие \\ открытие"] + [f"{o}×{o}" for o in OPEN_VALUES],
        [[f"{c}×{c}"] + [metric_mean(select(morph, close_ksize=c, open_ksize=o), "f1") for o in OPEN_VALUES]
         for c in CLOSE_VALUES], digits=3)

    # шум
    noise_rows = select(rows, experiment="noise")
    T["noise"] = Table(
        "noise", "F1 / ошибка суммарной длины (%) при аддитивном гауссовом шуме",
        ["σ шума"] + [f"F1, σсглаж.={s:g}" for s in NOISE_SIGMAS]
        + [f"Ошибка длины, % (σсглаж.={s:g})" for s in NOISE_SIGMAS],
        [[f"{n:g}"] + [metric_mean(select(noise_rows, sigma=s, noise_sigma=n), "f1") for s in NOISE_SIGMAS]
         + [metric_mean(select(noise_rows, sigma=s, noise_sigma=n), "len_err_pct") for s in NOISE_SIGMAS]
         for n in NOISE_VALUES], digits=3,
        note="Усреднение по всем изображениям; пороги и морфология — базовые.")

    # топ конфигураций сетки
    groups: dict[str, list[Row]] = {}
    for r in select(rows, experiment="grid"):
        groups.setdefault(r["params"], []).append(r)
    ranked = sorted(groups.items(), key=lambda kv: -metric_mean(kv[1], "f1"))[:10]
    T["top"] = Table(
        "top_configs", "Десять лучших конфигураций полного перебора (по среднему F1)",
        ["Место", "Параметры"] + SWEEP_HEADERS,
        [[i + 1, k] + _agg(v, "")[1:] for i, (k, v) in enumerate(ranked)],
        digits=3, best={"F1": "max"}, col_digits=SWEEP_DIGITS,
        note=f"Всего перебрано {len(groups)} конфигураций × {len(samples)} изображений.")

    # длины по царапинам
    per_rows = per_scratch_rows(samples, BASE)
    T["per_scratch"] = Table(
        "per_scratch", "Длина каждой царапины: истинная и измеренная (базовая конфигурация)",
        ["Изображение", "№", "Истинная, px", "Измеренная, px", "Ошибка, px", "Ошибка, %"],
        [[r["image"], r["scratch"], r["true_length"], r["measured_length"], r["error"], r["error_pct"]]
         for r in per_rows], digits=1)
    errs = [abs(r["error_pct"]) for r in per_rows]
    found = [r for r in per_rows if r["measured_length"] > 0]
    missed = len(per_rows) - len(found)
    T["length_summary"] = Table(
        "length_summary", "Точность измерения длины по скелету (базовая конфигурация)",
        ["Показатель", "Значение"],
        [["Число царапин", len(per_rows)],
         ["Не найдено совсем (длина 0)", missed],
         ["Медианная |ошибка|, %", float(np.median(errs))],
         ["Средняя |ошибка|, %", mean(errs)],
         ["Средняя |ошибка| без пропущенных, %", mean([abs(r["error_pct"]) for r in found])],
         ["Максимальная |ошибка|, %", max(errs)],
         ["Среднее смещение, % (знак: + завышение)", mean([r["error_pct"] for r in per_rows])],
         ["Корреляция истинная–измеренная", float(np.corrcoef(
             [r["true_length"] for r in per_rows], [r["measured_length"] for r in per_rows])[0, 1])]],
        digits=2, col_digits={"Значение": 2},
        note="Пропущенные царапины (ошибка −100 %) сильно влияют на среднее и максимум; "
             "медиана и средняя ошибка без пропущенных показывают типичную точность измерения.")

    # время по этапам
    stage_rows = stage_timing_rows(samples, BASE)
    total = sum(r["ms"] for r in stage_rows)
    T["stages"] = Table(
        "stage_time", "Время этапов конвейера (среднее по изображениям, 512×512)",
        ["Этап", "Время, мс", "Доля, %"],
        [[r["stage"], r["ms"], r["ms"] / total * 100] for r in stage_rows] + [["Итого", total, 100.0]],
        digits=2)
    T["_per_rows"] = per_rows  # type: ignore[assignment]
    T["_stage_rows"] = stage_rows  # type: ignore[assignment]
    return T


STAGE_NAMES = {"smooth": "Сглаживание", "sobel": "Фильтр Собеля", "threshold": "Порог",
               "morphology": "Морфология + фильтр площади", "skeleton": "Скелетизация",
               "length": "Измерение длины"}


def stage_timing_rows(samples: list[Sample], params: PipelineParams, repeats: int = 3) -> list[dict]:
    """Среднее по изображениям время каждого этапа."""
    acc = {k: [] for k in STAGE_NAMES}
    for s in samples:
        total = {k: 0.0 for k in STAGE_NAMES}
        for _ in range(repeats):
            t: dict[str, float] = {}
            run_pipeline(s.gray, params, t)
            for k in total:
                total[k] += t.get(k, 0.0)
        for k in acc:
            acc[k].append(total[k] / repeats * 1000)
    return [{"stage": STAGE_NAMES[k], "ms": mean(v)} for k, v in acc.items()]


def per_scratch_rows(samples: list[Sample], params: PipelineParams) -> list[dict]:
    """Истинные и измеренные длины всех царапин для заданных параметров."""
    out = []
    for s in samples:
        res = run_pipeline(s.gray, params)
        for r in per_scratch_lengths(res.skeleton, s.labels, s.record):
            out.append({"image": s.name, **r})
    return out


# ------------------------------------------------------------ промежуточные результаты
def overlay_tp_fp_fn(sample: Sample, res: PipelineResult, tol: int = 3) -> np.ndarray:
    """BGR-наложение: зелёный — верные пиксели скелета, красный — ложные, синий — пропущенные."""
    import cv2
    from scipy import ndimage as ndi

    gt, sk = sample.labels > 0, res.skeleton > 0
    near_gt = ndi.distance_transform_edt(~gt) <= tol
    near_sk = ndi.distance_transform_edt(~sk) <= tol
    canvas = cv2.cvtColor((sample.gray * 0.55).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for mask, color in ((gt & ~near_sk, (255, 80, 0)), (sk & ~near_gt, (0, 0, 255)), (sk & near_gt, (0, 220, 0))):
        canvas[cv2.dilate(mask.astype(np.uint8), grow) > 0] = color
    return canvas


def save_stages(sample: Sample, res: PipelineResult, out_dir: Path) -> None:
    """Сохраняет все промежуточные результаты конвейера (PNG) для одного изображения."""
    import cv2

    stem = sample.name
    save(stage_path(out_dir, stem, "1_original"), sample.gray)
    save(stage_path(out_dir, stem, "2_smooth"), res.smooth)
    save(stage_path(out_dir, stem, "3_sobel"), res.gradient)
    save(stage_path(out_dir, stem, "4_threshold"), res.binary)
    save(stage_path(out_dir, stem, "5_morphology"), res.morphed)
    save(stage_path(out_dir, stem, "6_skeleton"),
         cv2.dilate(res.skeleton, np.ones((2, 2), np.uint8)))
    save(stage_path(out_dir, stem, "7_overlay"), overlay_tp_fp_fn(sample, res))


# ------------------------------------------------------------------ запуск
def run_benchmark(paths: list[Path], out_dir: Path, seed: int = DEFAULT_SEED,
                  log: Callable[[str], None] = print) -> tuple[list[Row], list[Section]]:
    """Полный эксперимент: прогоны → CSV → таблицы → графики. Возвращает строки и разделы отчёта."""
    samples = load_samples(paths)
    log(f"Изображений с разметкой: {len(samples)}")
    rows = collect(samples, seed, log)
    tuned = best_config(rows)

    tabs = build_tables(samples, rows, tuned)
    per_rows = tabs.pop("_per_rows")  # type: ignore[arg-type]
    stage_rows = tabs.pop("_stage_rows")  # type: ignore[arg-type]
    for t in tabs.values():
        write_table(t, out_dir / "tables")
    write_csv(out_dir / "tables" / "per_scratch_tuned.csv",
              per_scratch_rows(samples, tuned))

    fig_dir, stage_dir = out_dir / "figures", out_dir / "stages"
    figs: dict[str, Figure] = {}
    for s in samples:
        res = run_pipeline(s.gray, BASE)
        save_stages(s, res, stage_dir)
        p = plots.fig_stages(s, res, per_scratch_lengths(res.skeleton, s.labels, s.record),
                             overlay_tp_fp_fn(s, res), fig_dir / f"stages_{s.name}.png")
        figs[f"stages_{s.name}"] = Figure(p, f"Этапы обработки, {s.name}: от исходного кадра до измеренных длин")
    figs["grad_hist"] = Figure(plots.fig_gradient_hist(samples, BASE, fig_dir / "gradient_hist.png"),
                               "Распределение модуля градиента: фон и пиксели царапин, пороги")
    figs["sobel"] = Figure(plots.fig_sobel(rows, fig_dir / "sweep_sobel.png"),
                           "Влияние размера ядра Собеля (среднее по изображениям, усы — СКО)")
    figs["sigma"] = Figure(plots.fig_sigma(rows, fig_dir / "sweep_sigma.png"),
                           "Влияние предварительного сглаживания σ")
    figs["threshold"] = Figure(plots.fig_threshold(rows, fig_dir / "sweep_threshold.png"),
                               "Влияние порога: F1, точность и полнота; кривая точность–полнота; ошибка длины")
    figs["thr_methods"] = Figure(plots.fig_threshold_methods(rows, fig_dir / "threshold_methods.png"),
                                 "Способы выбора порога: robust, Оцу, фиксированный")
    figs["morph"] = Figure(plots.fig_morph(rows, fig_dir / "morph_heatmap.png"),
                           "Морфология: F1 и ошибка длины в зависимости от размеров закрытия и открытия")
    figs["noise"] = Figure(plots.fig_noise(rows, fig_dir / "noise_robustness.png"),
                           "Устойчивость к гауссову шуму при разных σ сглаживания")
    figs["grid"] = Figure(plots.fig_grid(rows, fig_dir / "grid_sigma_k.png"),
                          "Совместное влияние σ сглаживания и порога k (закрытие 7, открытие 3)")
    figs["scatter"] = Figure(plots.fig_length_scatter(per_rows, fig_dir / "length_scatter.png"),
                             "Измерение длины: истинная и измеренная длина каждой царапины")
    figs["time"] = Figure(plots.fig_time(stage_rows, fig_dir / "stage_time.png"),
                          "Время выполнения этапов конвейера")
    figs["corr"] = Figure(plots.fig_metric_relation(rows, fig_dir / "metrics_vs_f1.png"),
                          "Связь MSE / PSNR / SSIM по маске с F1 по центральным линиям (все прогоны)")
    figs["per_image"] = Figure(plots.fig_per_image(rows, fig_dir / "per_image.png"),
                               "Базовая и подобранная конфигурации по изображениям")

    first, last = samples[0].name, samples[-1].name
    sections = [
        Section("1. Исходные данные", _intro_text(samples), [tabs["images"], tabs["params"]]),
        Section("2. Конвейер обработки на примерах",
                "Слева направо: сглаживание, модуль градиента Собеля, порог, морфология, скелет, "
                "сравнение с эталоном (зелёный — верно, красный — ложные пиксели, синий — пропущено) "
                "и сравнение длин.",
                [], [figs[f"stages_{first}"], figs[f"stages_{last}"]]),
        Section("3. Почему порог выбирается по робастной статистике",
                "Градиент текстуры похож на шум, а пиксели царапин — редкие выбросы далеко в хвосте "
                "распределения. Порог по робастной статистике (медиана + k·σ_MAD) подстраивается под "
                "уровень текстуры. Порог Оцу по такой гистограмме выбирается слишком низко: текстура "
                "попадает в маску, царапины склеиваются с фоном и длина завышается в разы.",
                [tabs["threshold"]], [figs["grad_hist"], figs["threshold"], figs["thr_methods"]]),
        Section("4. Ядро Собеля и предварительное сглаживание", "",
                [tabs["sobel"], tabs["sigma"]], [figs["sobel"], figs["sigma"]]),
        Section("5. Морфологическая обработка", "",
                [tabs["close"], tabs["morph"]], [figs["morph"]]),
        Section("6. Устойчивость к шуму", "", [tabs["noise"]], [figs["noise"]]),
        Section("7. Совместный подбор параметров", "",
                [tabs["top"], tabs["baseline"]], [figs["grid"], figs["per_image"]]),
        Section("8. Измерение длины царапин", "",
                [tabs["length_summary"], tabs["per_scratch"]], [figs["scatter"]]),
        Section("9. Метрики MSE, PSNR, SSIM и время работы",
                "MSE, PSNR и SSIM вычислены между итоговой бинарной маской и эталонной маской "
                "(центральные линии царапин, расширенные до 5 px). F1 считается по центральным линиям "
                "с допуском 3 px. Метрики по маске ограничены сверху из-за разной толщины царапин "
                "и найденных областей, поэтому для выбора параметров используется F1.",
                [tabs["stages"]], [figs["corr"], figs["time"]]),
    ]
    return rows, sections


def _intro_text(samples: list[Sample]) -> str:
    """Вводный абзац раздела «Исходные данные»."""
    return (
        f"Вариант 11: поверхность с царапинами. Фильтр Собеля → порог → морфология → измерение "
        f"длины. Обработано {len(samples)} синтетических изображений 512×512 (шлифованный металл, "
        f"светлые и тёмные царапины разной толщины, пылинки как помехи) с известной разметкой. "
        f"Метрики всегда считаются относительно эталона, а не относительно искажённого кадра."
    )
