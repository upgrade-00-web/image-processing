"""Графики эксперимента (matplotlib, бэкенд Agg — окно не открывается)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .scratches import PipelineParams, gradient_magnitude, robust_sigma  # noqa: E402
from .io_utils import normalize  # noqa: E402
from .operations import otsu  # noqa: E402
from .stats import Row, mean, metric_mean, ordered_unique, select, std  # noqa: E402

DPI = 110
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.titlesize": 11, "axes.labelsize": 10,
})


def _save(fig: plt.Figure, path: Path) -> Path:
    """Сохраняет рисунок в PNG и освобождает память."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _imshow(ax: plt.Axes, img: np.ndarray, title: str, cmap: str | None = "gray") -> None:
    """Показывает изображение без осей с фиксированным диапазоном яркости."""
    if img.ndim == 3:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")
    ax.grid(False)


def _per_image_lines(ax: plt.Axes, sel: list[Row], xkey: str, metric: str, xs: Sequence[Any]) -> list[float]:
    """Тонкие линии по каждому изображению; возвращает средние значения по xs."""
    names = ordered_unique(sel, "image")
    for n in names:
        ax.plot(range(len(xs)), [metric_mean(select(sel, image=n, **{xkey: x}), metric) for x in xs],
                color="gray", alpha=0.35, lw=1)
    return [metric_mean(select(sel, **{xkey: x}), metric) for x in xs]


# ----------------------------------------------------------------- этапы
def fig_stages(sample: Any, res: Any, per: list[dict], overlay: np.ndarray, path: Path) -> Path:
    """Панель этапов: исходное → … → скелет → сравнение с эталоном → длины."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
    ax = axes.ravel()
    _imshow(ax[0], sample.gray, "а) исходное")
    _imshow(ax[1], res.smooth, "б) после гауссова сглаживания")
    _imshow(ax[2], res.gradient, "в) модуль градиента Собеля")
    _imshow(ax[3], res.binary, f"г) порог (≈{res.threshold_value:.0f} из 255)")
    _imshow(ax[4], res.morphed, "д) морфология + фильтр площади")
    _imshow(ax[5], cv2.dilate(res.skeleton, np.ones((2, 2), np.uint8)), "е) скелет")
    _imshow(ax[6], overlay, "ж) эталон: верно / ложно / пропущено")
    ids = [p["scratch"] for p in per]
    y = np.arange(len(ids))
    ax[7].barh(y - 0.2, [p["true_length"] for p in per], 0.4, label="истинная", color="#7f7f7f")
    ax[7].barh(y + 0.2, [p["measured_length"] for p in per], 0.4, label="измеренная", color=PALETTE[0])
    ax[7].set_yticks(y)
    ax[7].set_yticklabels([f"№{i}" for i in ids])
    ax[7].invert_yaxis()
    ax[7].set_xlabel("длина, px")
    ax[7].set_title("з) длина каждой царапины")
    ax[7].legend(loc="lower right")
    fig.suptitle(f"Конвейер вариант 11 — {sample.name}", fontsize=13)
    fig.tight_layout()
    return _save(fig, path)


def fig_gradient_hist(samples: Sequence[Any], params: PipelineParams, path: Path) -> Path:
    """Гистограммы градиента (в робастных σ) для фона и линий царапин + положения порогов."""
    bg_vals, sc_vals, otsu_z = [], [], []
    for s in samples:
        smooth = cv2.GaussianBlur(s.gray, (0, 0), params.sigma) if params.sigma > 0 else s.gray
        mag = gradient_magnitude(smooth, params.sobel_ksize)
        med, sig = robust_sigma(mag)
        z = (mag - med) / sig
        near = cv2.dilate((s.labels > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        line = cv2.dilate((s.labels > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        bg_vals.append(z[~near])
        sc_vals.append(z[line])
        top = float(np.percentile(mag, 99.9))
        grad8 = np.clip(mag / top * 255, 0, 255).astype(np.uint8)
        otsu_z.append((otsu(grad8, blur=False)[0] / 255 * top - med) / sig)
    bg, sc = np.concatenate(bg_vals), np.concatenate(sc_vals)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bins = np.linspace(-1, 30, 120)
    ax.hist(np.clip(bg, -1, 30), bins=bins, color="#7f7f7f", alpha=0.75, label="фон (текстура)", density=True)
    ax.hist(np.clip(sc, -1, 30), bins=bins, color="#d62728", alpha=0.65, label="центральные линии царапин",
            density=True)
    ax.set_yscale("log")
    ax.axvline(params.thr, color="k", ls="--", lw=1.5, label=f"robust, k={params.thr:g}")
    ax.axvline(mean(otsu_z), color="#2ca02c", ls="-.", lw=1.5, label=f"Оцу (≈{mean(otsu_z):.1f}σ)")
    ax.set_xlabel("модуль градиента Собеля, в робастных σ над медианой")
    ax.set_ylabel("плотность (лог. шкала)")
    ax.set_title("Распределение градиента: фон и царапины (все изображения)")
    ax.legend()
    return _save(fig, path)


# ----------------------------------------------------------- серии параметров
def _bar_metric(ax: plt.Axes, sel: list[Row], xkey: str, xs: Sequence[Any], metric: str, ylabel: str,
                color: str) -> None:
    """Столбцы «среднее ± СКО по изображениям» для каждого значения параметра."""
    vals = [[float(r[metric]) for r in select(sel, **{xkey: x})] for x in xs]
    ax.bar(range(len(xs)), [mean(v) for v in vals], yerr=[std(v) for v in vals], color=color,
           capsize=3, alpha=0.9)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.set_ylabel(ylabel)


def fig_sobel(rows: list[Row], path: Path) -> Path:
    """Столбчатые графики по размеру ядра Собеля: F1, ошибка длины, PSNR, время."""
    sel = select(rows, experiment="sobel")
    xs = ordered_unique(sel, "sobel_ksize")
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, (m, lab, c) in zip(axes, [("f1", "F1", PALETTE[0]), ("len_err_pct", "ошибка суммарной длины, %", PALETTE[1]),
                                      ("psnr", "PSNR маски, дБ", PALETTE[2]), ("time_ms", "время, мс", PALETTE[3])]):
        _bar_metric(ax, sel, "sobel_ksize", xs, m, lab, c)
        ax.set_xlabel("размер ядра Собеля")
        if m == "len_err_pct":
            ax.axhline(0, color="k", lw=0.8)
    fig.suptitle("Влияние размера ядра Собеля", y=1.03)
    fig.tight_layout()
    return _save(fig, path)


def fig_sigma(rows: list[Row], path: Path) -> Path:
    """Линии по σ сглаживания: F1 и ошибка длины (серые — отдельные изображения)."""
    sel = select(rows, experiment="sigma")
    xs = ordered_unique(sel, "sigma")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (m, lab, c) in zip(axes[:2], [("f1", "F1", PALETTE[0]), ("len_err_pct", "ошибка суммарной длины, %", PALETTE[1])]):
        avg = _per_image_lines(ax, sel, "sigma", m, xs)
        ax.plot(range(len(xs)), avg, "o-", color=c, lw=2.2, label="среднее")
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([f"{x:g}" for x in xs])
        ax.set_xlabel("σ предварительного сглаживания, px")
        ax.set_ylabel(lab)
        if m == "len_err_pct":
            ax.axhline(0, color="k", lw=0.8)
        ax.legend()
    ax = axes[2]
    for m, lab, c in (("psnr", "PSNR, дБ", PALETTE[2]),):
        ax.plot(range(len(xs)), [metric_mean(select(sel, sigma=x), m) for x in xs], "o-", color=c, label=lab)
    ax.set_ylabel("PSNR маски, дБ")
    ax2 = ax.twinx()
    ax2.plot(range(len(xs)), [metric_mean(select(sel, sigma=x), "ssim") for x in xs], "s--", color=PALETTE[4], label="SSIM")
    ax2.set_ylabel("SSIM маски")
    ax2.grid(False)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.set_xlabel("σ предварительного сглаживания, px")
    ax.legend(loc="lower left")
    ax2.legend(loc="upper right")
    fig.suptitle("Влияние предварительного сглаживания", y=1.02)
    fig.tight_layout()
    return _save(fig, path)


def fig_threshold(rows: list[Row], path: Path) -> Path:
    """F1/точность/полнота от k, кривая точность–полнота, ошибка длины от k."""
    sel = select(rows, experiment="threshold", thr_method="robust")
    ks = ordered_unique(sel, "thr")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    ax = axes[0]
    for m, lab, c in (("f1", "F1", PALETTE[0]), ("precision", "точность", PALETTE[2]), ("recall", "полнота", PALETTE[1])):
        ax.plot(ks, [metric_mean(select(sel, thr=k), m) for k in ks], "o-", color=c, label=lab)
    ax.set_xlabel("порог k (в робастных σ)")
    ax.set_ylabel("значение")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Метрики центральных линий")
    ax = axes[1]
    for n, c in zip(ordered_unique(sel, "image"), PALETTE):
        pts = [(metric_mean(select(sel, image=n, thr=k), "recall"), metric_mean(select(sel, image=n, thr=k), "precision"), k) for k in ks]
        pts = [(rx, py, k) for rx, py, k in pts if rx > 0.02]  # k, при которых ничего не найдено, не рисуем
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, label=n, ms=4)
        for rx, py, k in pts:
            if k in (3, 4, 6):
                ax.annotate(f"k={k:g}", (rx, py), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("полнота")
    ax.set_ylabel("точность")
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1.03)
    ax.legend(fontsize=8)
    ax.set_title("Кривая точность–полнота")
    ax = axes[2]
    avg = _per_image_lines(ax, sel, "thr", "len_err_pct", ks)
    ax.plot(range(len(ks)), avg, "o-", color=PALETTE[1], lw=2.2, label="среднее")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"{k:g}" for k in ks])
    ax.set_xlabel("порог k")
    ax.set_ylabel("ошибка суммарной длины, %")
    ax.set_title("Ошибка измерения длины")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def fig_threshold_methods(rows: list[Row], path: Path) -> Path:
    """Сравнение способов порога по F1 и ошибке длины."""
    sel = select(rows, experiment="threshold")
    labels, f1s, f1e, errs, errs_e = [], [], [], [], []
    for method, thr, lab in [("robust", 4.0, "robust k=4")] + [("otsu", BASE_THR, "Оцу")] + [
            ("fixed", t, f"fixed {t:g}") for t in (30.0, 60.0, 90.0)]:
        part = select(sel, thr_method=method) if method == "otsu" else select(sel, thr_method=method, thr=thr)
        if not part:
            continue
        labels.append(lab)
        v = [float(r["f1"]) for r in part]
        e = [abs(float(r["len_err_pct"])) for r in part]
        f1s.append(mean(v)); f1e.append(std(v)); errs.append(mean(e)); errs_e.append(std(e))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = [PALETTE[0], PALETTE[2]] + [PALETTE[3]] * (len(labels) - 2)
    axes[0].bar(labels, f1s, yerr=f1e, color=colors, capsize=3)
    axes[0].set_ylabel("F1")
    axes[0].set_title("Качество обнаружения")
    axes[1].bar(labels, errs, color=colors)
    axes[1].set_ylabel("модуль ошибки суммарной длины, %")
    axes[1].set_yscale("log")
    axes[1].set_title("Ошибка длины (логарифмическая шкала)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return _save(fig, path)


BASE_THR = 0.0  # у Оцу параметр thr не используется


def _heat(ax: plt.Axes, data: np.ndarray, xt: Sequence[Any], yt: Sequence[Any], title: str,
          cmap: str, fmt: str, vmin: float | None = None, vmax: float | None = None) -> None:
    """Тепловая карта с подписанными ячейками."""
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xt)))
    ax.set_xticklabels(xt)
    ax.set_yticks(range(len(yt)))
    ax.set_yticklabels(yt)
    mid = (np.nanmax(data) + np.nanmin(data)) / 2
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8,
                    color="white" if (cmap == "viridis" and v < mid) else "black")
    ax.set_title(title)
    ax.grid(False)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def fig_morph(rows: list[Row], path: Path) -> Path:
    """Тепловые карты F1 и ошибки длины по размерам закрытия и открытия."""
    sel = select(rows, experiment="morph")
    cs, os_ = ordered_unique(sel, "close_ksize"), ordered_unique(sel, "open_ksize")
    f1 = np.array([[metric_mean(select(sel, close_ksize=c, open_ksize=o), "f1") for o in os_] for c in cs])
    er = np.array([[metric_mean(select(sel, close_ksize=c, open_ksize=o), "len_err_pct") for o in os_] for c in cs])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    _heat(axes[0], f1, [f"{o}×{o}" for o in os_], [f"{c}×{c}" for c in cs], "F1", "viridis", ".2f")
    _heat(axes[1], er, [f"{o}×{o}" for o in os_], [f"{c}×{c}" for c in cs], "Ошибка суммарной длины, %", "coolwarm", ".0f",
          vmin=-np.abs(er).max(), vmax=np.abs(er).max())
    for ax in axes:
        ax.set_xlabel("открытие")
        ax.set_ylabel("закрытие")
    fig.tight_layout()
    return _save(fig, path)


def fig_noise(rows: list[Row], path: Path) -> Path:
    """F1, ошибка длины и PSNR от уровня шума для разных σ сглаживания."""
    sel = select(rows, experiment="noise")
    sig = ordered_unique(sel, "sigma")
    ns = ordered_unique(sel, "noise_sigma")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, (m, lab) in zip(axes, [("f1", "F1"), ("len_err_pct", "ошибка суммарной длины, %"), ("psnr", "PSNR маски, дБ")]):
        for s, c in zip(sig, PALETTE):
            ax.plot(ns, [metric_mean(select(sel, sigma=s, noise_sigma=n), m) for n in ns], "o-", color=c,
                    label=f"σ сглаживания = {s:g}")
        ax.set_xlabel("СКО гауссова шума, уровни яркости")
        ax.set_ylabel(lab)
        if m == "len_err_pct":
            ax.axhline(0, color="k", lw=0.8)
    axes[0].set_ylim(0, 1.3)
    axes[0].legend(ncol=2, loc="upper center")
    fig.tight_layout()
    return _save(fig, path)


def fig_grid(rows: list[Row], path: Path) -> Path:
    """Тепловые карты (σ × k) для F1 и ошибки длины при базовой морфологии."""
    sel = [r for r in select(rows, experiment="grid", close_ksize=7, open_ksize=3)]
    sig, ks = ordered_unique(sel, "sigma"), ordered_unique(sel, "thr")
    f1 = np.array([[metric_mean(select(sel, sigma=s, thr=k), "f1") for k in ks] for s in sig])
    er = np.array([[metric_mean(select(sel, sigma=s, thr=k), "len_err_pct") for k in ks] for s in sig])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    _heat(axes[0], f1, [f"{k:g}" for k in ks], [f"{s:g}" for s in sig], "F1", "viridis", ".2f")
    _heat(axes[1], er, [f"{k:g}" for k in ks], [f"{s:g}" for s in sig], "Ошибка суммарной длины, %", "coolwarm", ".0f",
          vmin=-np.abs(er).max(), vmax=np.abs(er).max())
    for ax in axes:
        ax.set_xlabel("порог k")
        ax.set_ylabel("σ сглаживания, px")
    fig.tight_layout()
    return _save(fig, path)


def fig_length_scatter(per_rows: list[dict], path: Path) -> Path:
    """Истинная и измеренная длина каждой царапины + гистограмма относительной ошибки."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    for n, c in zip(ordered_unique(per_rows, "image"), PALETTE):
        pts = [r for r in per_rows if r["image"] == n]
        ax.scatter([r["true_length"] for r in pts], [r["measured_length"] for r in pts], s=40, color=c, label=n,
                   edgecolor="white", lw=0.5)
    lim = max(r["true_length"] for r in per_rows) * 1.08
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="идеал y = x")
    ax.fill_between([0, lim], [0, lim * 0.95], [0, lim * 1.05], color="gray", alpha=0.15, label="±5 %")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("истинная длина, px")
    ax.set_ylabel("измеренная длина, px")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Длина каждой царапины")
    ax = axes[1]
    err = [r["error_pct"] for r in per_rows]
    ax.hist(err, bins=np.linspace(-30, 30, 25), color=PALETTE[0], alpha=0.85)
    ax.axvline(0, color="k", lw=1)
    ax.axvline(mean(err), color=PALETTE[1], ls="--", label=f"среднее = {mean(err):+.1f} %")
    ax.set_xlabel("относительная ошибка длины, %")
    ax.set_ylabel("число царапин")
    ax.legend()
    ax.set_title("Распределение ошибки")
    fig.tight_layout()
    return _save(fig, path)


def fig_time(stage_rows: list[dict], path: Path) -> Path:
    """Время этапов конвейера: столбцы и доли."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = [r["stage"] for r in stage_rows]
    ms = [r["ms"] for r in stage_rows]
    axes[0].barh(names, ms, color=PALETTE[0])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("время, мс")
    for i, v in enumerate(ms):
        axes[0].text(v, i, f" {v:.1f}", va="center", fontsize=9)
    axes[1].pie(ms, labels=None, autopct=lambda p: f"{p:.0f}%" if p > 4 else "", startangle=90,
                colors=plt.cm.tab20.colors[: len(ms)], pctdistance=0.8)
    axes[1].legend(names, loc="center left", bbox_to_anchor=(1, 0.5), fontsize=9)
    axes[1].set_title(f"Доли времени (итого {sum(ms):.1f} мс)")
    fig.tight_layout()
    return _save(fig, path)


def fig_metric_relation(rows: list[Row], path: Path) -> Path:
    """Рассеяние PSNR и SSIM маски против F1 по всем прогонам (с коэффициентами корреляции)."""
    sel = [r for r in rows if r["experiment"] in ("sobel", "sigma", "threshold", "morph", "noise", "grid")]
    f1 = np.array([r["f1"] for r in sel])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, (m, lab, c) in zip(axes, [("psnr", "PSNR маски, дБ", PALETTE[2]), ("ssim", "SSIM маски", PALETTE[4]),
                                      ("mse", "MSE маски (лог. шкала)", PALETTE[3])]):
        x = np.array([r[m] for r in sel], float)
        ax.scatter(x, f1, s=8, alpha=0.35, color=c)
        r_ = float(np.corrcoef(x, f1)[0, 1])
        ax.set_xlabel(lab)
        ax.set_ylabel("F1 (центральные линии)")
        ax.set_title(f"r = {r_:+.2f}  (n = {len(sel)})")
        if m == "mse":
            ax.set_xscale("log")
    fig.tight_layout()
    return _save(fig, path)


def fig_per_image(rows: list[Row], path: Path) -> Path:
    """Базовая и подобранная конфигурации по изображениям: F1 и ошибка длины."""
    base, tuned = select(rows, experiment="baseline"), select(rows, experiment="tuned")
    names = [r["image"] for r in base]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (m, lab) in zip(axes, [("f1", "F1"), ("len_err_pct", "ошибка суммарной длины, %")]):
        ax.bar(x - 0.2, [r[m] for r in base], 0.4, label="базовая", color=PALETTE[0])
        ax.bar(x + 0.2, [r[m] for r in tuned], 0.4, label="подобранная", color=PALETTE[2])
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylabel(lab)
        if m == "len_err_pct":
            ax.axhline(0, color="k", lw=0.8)
    axes[0].legend()
    fig.tight_layout()
    return _save(fig, path)
