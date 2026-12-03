"""Интерфейс командной строки (argparse).

Примеры::

    python main.py --method benchmark --input images --output results
    python main.py --method pipeline  --input images --output results --sigma 1.0 --threshold 4
    python main.py --method sobel     --input images/surface_01.png --output results --sobel-ksize 5
    python main.py --method gaussian  --input images --output results --sigma 2.0 --noise-sigma 15
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from . import __version__, metrics
from .errors import LabError, ParameterError
from .experiments import CSV_COLUMNS, run_benchmark
from .filters import FILTERS, param_label
from .io_utils import collect_inputs, load, save, stage_path, to_gray, write_csv
from .noise import DEFAULT_SEED, NoiseSpec, add_noise
from .operations import fixed_threshold, otsu
from .report import build_report
from .scratches import (PipelineParams, centerline_scores, gradient_magnitude, load_ground_truth,
                        run_pipeline, tolerance_mask)

METHODS = ("benchmark", "pipeline", "sobel", "threshold", "gaussian", "median", "bilateral")


def build_parser() -> argparse.ArgumentParser:
    """Создаёт разборщик аргументов командной строки."""
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Лабораторная № 18. Обработка изображений. Вариант 11: царапины на поверхности.")
    p.add_argument("--input", default="images", help="файл или каталог с изображениями (по умолчанию images)")
    p.add_argument("--output", default="results", help="каталог результатов (по умолчанию results)")
    p.add_argument("--method", choices=METHODS, default="benchmark",
                   help="benchmark — полный эксперимент (таблицы и графики); pipeline — конвейер "
                        "варианта 11; sobel, threshold — отдельные этапы; gaussian, median, "
                        "bilateral — сглаживающие фильтры")
    g = p.add_argument_group("параметры конвейера и этапов")
    g.add_argument("--sigma", type=float, help="σ гауссова сглаживания (pipeline: 1.0; gaussian: 1.2)")
    g.add_argument("--sobel-ksize", type=int, default=3, help="размер ядра Собеля: 1, 3, 5, 7")
    g.add_argument("--thr-method", choices=("robust", "otsu", "fixed"), default="robust",
                   help="способ выбора порога")
    g.add_argument("--threshold", type=float, help="k для robust (4.0) или порог 0…255 для fixed")
    g.add_argument("--close", type=int, default=7, help="размер элемента закрытия, px")
    g.add_argument("--open", type=int, default=3, help="размер элемента открытия, px")
    g.add_argument("--min-area", type=int, default=120, help="минимальная площадь области, px")
    f = p.add_argument_group("параметры фильтров и шума")
    f.add_argument("--ksize", type=int, help="размер окна median (3)")
    f.add_argument("--sigma-color", type=float, help="σ по яркости для bilateral (50)")
    f.add_argument("--sigma-space", type=float, help="σ по координатам для bilateral (5)")
    f.add_argument("--noise-sigma", type=float, default=0.0,
                   help="добавить гауссов шум с этим СКО (0 — без шума)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed генератора шума (по умолчанию 42)")
    p.add_argument("--quiet", action="store_true", help="не печатать ход работы")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _pipeline_params(a: argparse.Namespace) -> PipelineParams:
    """Параметры конвейера из аргументов (с проверкой значений)."""
    default = PipelineParams()
    thr = a.threshold if a.threshold is not None else (default.thr if a.thr_method == "robust" else 60.0)
    return PipelineParams(sigma=a.sigma if a.sigma is not None else default.sigma,
                          sobel_ksize=a.sobel_ksize, thr_method=a.thr_method, thr=thr,
                          close_ksize=a.close, open_ksize=a.open, min_area=a.min_area)


def _log(quiet: bool):
    """Функция вывода хода работы."""
    return (lambda *_: None) if quiet else print


def _run_pipeline_method(files: list[Path], out: Path, a: argparse.Namespace, log) -> list[dict]:
    """Метод pipeline: полный конвейер варианта 11 для каждого файла."""
    from . import plots
    from .experiments import Sample, overlay_tp_fp_fn, save_stages
    from .scratches import per_scratch_lengths

    params = _pipeline_params(a)
    rows = []
    for path in files:
        gray = to_gray(load(path))
        if a.noise_sigma > 0:
            gray = add_noise(gray, NoiseSpec("gauss", a.noise_sigma), a.seed)
        res, sec = metrics.timed(run_pipeline, gray, params, repeats=1)
        row: dict = {"image": path.name, "method": "pipeline", "params": params.label(),
                     "n_found": len(res.components),
                     "len_found": round(sum(c["length"] for c in res.components), 2),
                     "time_ms": round(sec * 1000, 2)}
        gt = load_ground_truth(path)
        if gt is not None and a.noise_sigma >= 0:
            labels, rec = gt
            ref = tolerance_mask(labels)
            row.update({k: round(v, 4) for k, v in metrics.evaluate(ref, res.morphed).items()})
            row.update({k: round(v, 4) for k, v in centerline_scores(res.skeleton, labels).items()})
            row["len_true"] = round(sum(s["length"] for s in rec["scratches"]), 2)
            row["len_err_pct"] = round((row["len_found"] - row["len_true"]) / row["len_true"] * 100, 2)
            sample = Sample(path.stem, path, gray, labels, rec, ref)
            save_stages(sample, res, out / "stages")
            plots.fig_stages(sample, res, per_scratch_lengths(res.skeleton, labels, rec),
                             overlay_tp_fp_fn(sample, res), out / "figures" / f"stages_{path.stem}.png")
        else:
            import cv2
            import numpy as np
            save(stage_path(out / "stages", path.stem, "1_original"), gray)
            save(stage_path(out / "stages", path.stem, "3_sobel"), res.gradient)
            save(stage_path(out / "stages", path.stem, "5_morphology"), res.morphed)
            save(stage_path(out / "stages", path.stem, "6_skeleton"),
                 cv2.dilate(res.skeleton, np.ones((2, 2), np.uint8)))
        rows.append(row)
        lengths = ", ".join(f"{c['length']:.0f}" for c in res.components)
        log(f"{path.name}: найдено {row['n_found']} объектов, длины (px): {lengths}")
    return rows


def _run_stage_method(files: list[Path], out: Path, a: argparse.Namespace, log) -> list[dict]:
    """Методы sobel / threshold: отдельные этапы конвейера."""
    rows = []
    for path in files:
        gray = to_gray(load(path))
        if a.noise_sigma > 0:
            gray = add_noise(gray, NoiseSpec("gauss", a.noise_sigma), a.seed)
        if a.method == "sobel":
            if a.sobel_ksize not in (1, 3, 5, 7):
                raise ParameterError("sobel-ksize должен быть 1, 3, 5 или 7")
            import numpy as np
            mag, sec = metrics.timed(gradient_magnitude, gray, a.sobel_ksize, repeats=1)
            result = np.clip(mag / (float(np.percentile(mag, 99.9)) or 1) * 255, 0, 255).astype(np.uint8)
            params = f"sobel={a.sobel_ksize}"
        else:
            if a.thr_method == "otsu":
                (thr, result), sec = metrics.timed(otsu, gray, repeats=1)
                params = f"otsu thr={thr:.0f}"
            else:
                value = a.threshold if a.threshold is not None else 128.0
                result, sec = metrics.timed(fixed_threshold, gray, value, repeats=1)
                params = f"fixed thr={value:g}"
        save(stage_path(out / "stages", path.stem, a.method), result)
        row = {"image": path.name, "method": a.method, "params": params, "time_ms": round(sec * 1000, 2)}
        gt = load_ground_truth(path)
        if gt is not None and a.method == "threshold":
            row.update({k: round(v, 4) for k, v in metrics.evaluate(tolerance_mask(gt[0]), result).items()})
        rows.append(row)
        log(f"{path.name}: {a.method} ({params}) за {row['time_ms']} мс")
    return rows


def _run_filter_method(files: list[Path], out: Path, a: argparse.Namespace, log) -> list[dict]:
    """Методы gaussian / median / bilateral: сглаживание, метрики относительно исходного кадра."""
    spec = FILTERS[a.method]
    params = dict(spec.default)
    overrides = {"sigma": a.sigma, "ksize": a.ksize, "sigma_color": a.sigma_color, "sigma_space": a.sigma_space}
    for key in params:
        if overrides.get(key) is not None:
            params[key] = overrides[key]
    rows = []
    for path in files:
        clean = to_gray(load(path))
        noisy = add_noise(clean, NoiseSpec("gauss", a.noise_sigma), a.seed) if a.noise_sigma > 0 else clean
        result, sec = metrics.timed(spec.func, noisy, repeats=1, **params)
        save(stage_path(out / "stages", path.stem, "original"), clean)
        if a.noise_sigma > 0:
            save(stage_path(out / "stages", path.stem, "noisy"), noisy)
        save(stage_path(out / "stages", path.stem, a.method), result)
        row = {"image": path.name, "method": a.method, "params": param_label(params), "time_ms": round(sec * 1000, 2)}
        row.update({k: round(v, 4) for k, v in metrics.evaluate(clean, result).items()})
        rows.append(row)
        log(f"{path.name}: {a.method} ({row['params']}) PSNR={row['psnr']:.2f} дБ SSIM={row['ssim']:.3f}")
    return rows


def run(args: argparse.Namespace) -> int:
    """Выполняет выбранный метод."""
    log = _log(args.quiet)
    out = Path(args.output)
    files = collect_inputs(args.input)
    if args.method == "benchmark":
        _pipeline_params(args)  # проверка значений параметров
        log(f"Метод benchmark: {len(files)} файлов → {out}")
        rows, sections = run_benchmark(files, out / "benchmark", args.seed, log)
        write_csv(out / "metrics.csv", rows, CSV_COLUMNS)
        report = build_report(
            sections, out / "REPORT.md",
            "Лабораторная № 18. Вариант 11: царапины на поверхности",
            "Отчёт сформирован автоматически: `python main.py --method benchmark`. "
            "Все числа воспроизводимы (фиксированный seed), CSV с каждым прогоном — `results/metrics.csv`.")
        log(f"Готово. Отчёт с таблицами и графиками: {report}")
    else:
        runner = {"pipeline": _run_pipeline_method, "sobel": _run_stage_method,
                  "threshold": _run_stage_method}.get(args.method, _run_filter_method)
        rows = runner(files, out, args, log)
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("image", "method", "params"), k))
        csv_path = write_csv(out / f"metrics_{args.method}.csv", rows, fields)
        log(f"Готово. Метрики: {csv_path}; промежуточные результаты: {out / 'stages'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа: возвращает код возврата процесса (0 — успех)."""
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except LabError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Прервано пользователем", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
