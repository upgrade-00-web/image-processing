"""Тесты лабораторной работы № 18. Запуск: ``python -m unittest discover -s tests -v``."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imgproc import filters, metrics, operations  # noqa: E402
from imgproc.cli import main  # noqa: E402
from imgproc.errors import ImageIOError, ParameterError  # noqa: E402
from imgproc.io_utils import list_images, load, save  # noqa: E402
from imgproc.noise import NoiseSpec, add_noise  # noqa: E402
from imgproc.scratches import PipelineParams, run_pipeline, skeleton_length  # noqa: E402


def synthetic_line_image() -> np.ndarray:
    """Фон с лёгким шумом и одна светлая горизонтальная царапина длиной 160 px."""
    rng = np.random.default_rng(0)
    img = 100 + rng.normal(0, 2, (200, 200))
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.line(img, (20, 100), (180, 100), 200, 3)
    return img


class MetricsTest(unittest.TestCase):
    def test_identical_images(self) -> None:
        a = np.full((8, 8), 100, np.uint8)
        self.assertEqual(metrics.mse(a, a), 0.0)
        self.assertTrue(math.isinf(metrics.psnr(a, a)))
        self.assertAlmostEqual(metrics.ssim(a, a), 1.0)

    def test_mse_known_value_and_no_uint8_overflow(self) -> None:
        a = np.zeros((4, 4), np.uint8)
        b = np.full((4, 4), 10, np.uint8)
        self.assertAlmostEqual(metrics.mse(a, b), 100.0)
        self.assertAlmostEqual(metrics.mse(b, a), 100.0)  # без «заворачивания» по модулю 256
        self.assertAlmostEqual(metrics.psnr(a, b), 10 * math.log10(255**2 / 100))

    def test_shape_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            metrics.mse(np.zeros((2, 2), np.uint8), np.zeros((3, 3), np.uint8))


class NoiseTest(unittest.TestCase):
    def test_reproducible(self) -> None:
        img = np.full((32, 32), 128, np.uint8)
        spec = NoiseSpec("gauss", 10)
        self.assertTrue(np.array_equal(add_noise(img, spec, 1), add_noise(img, spec, 1)))
        self.assertFalse(np.array_equal(add_noise(img, spec, 1), add_noise(img, spec, 2)))

    def test_salt_pepper_fraction(self) -> None:
        img = np.full((200, 200), 128, np.uint8)
        out = add_noise(img, NoiseSpec("sp", 0.1))
        frac = np.mean((out == 0) | (out == 255))
        self.assertAlmostEqual(frac, 0.1, delta=0.01)

    def test_invalid(self) -> None:
        with self.assertRaises(ParameterError):
            NoiseSpec("gauss", 0)
        with self.assertRaises(ParameterError):
            NoiseSpec("unknown", 5)


class IOTest(unittest.TestCase):
    def test_roundtrip_cyrillic_path(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "папка" / "кадр.png"
            img = (np.arange(64 * 64) % 256).astype(np.uint8).reshape(64, 64)
            save(p, img)
            self.assertTrue(np.array_equal(load(p, gray=True), img))

    def test_errors(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ImageIOError):
                load(Path(d) / "нет.png")
            txt = Path(d) / "a.txt"
            txt.write_text("x")
            with self.assertRaises(ImageIOError):
                load(txt)
            with self.assertRaises(ImageIOError):
                list_images(d)  # пустой каталог


class FilterTest(unittest.TestCase):
    def test_shapes_and_dtype(self) -> None:
        img = synthetic_line_image()
        for spec in filters.FILTERS.values():
            out = spec.func(img, **spec.default)
            self.assertEqual(out.shape, img.shape)
            self.assertEqual(out.dtype, np.uint8)

    def test_invalid_parameters(self) -> None:
        img = synthetic_line_image()
        with self.assertRaises(ParameterError):
            filters.median_filter(img, 4)
        with self.assertRaises(ParameterError):
            filters.gaussian_filter(img, -1)
        with self.assertRaises(ParameterError):
            filters.bilateral_filter(img, 0, 5)

    def test_median_removes_impulse(self) -> None:
        img = np.full((21, 21), 100, np.uint8)
        img[10, 10] = 255
        self.assertEqual(int(filters.median_filter(img, 3)[10, 10]), 100)


class OperationsTest(unittest.TestCase):
    def test_equalization_matches_opencv(self) -> None:
        rng = np.random.default_rng(3)
        img = np.clip(rng.normal(60, 15, (64, 64)), 0, 255).astype(np.uint8)
        self.assertTrue(np.array_equal(operations.equalize_manual(img), cv2.equalizeHist(img)))

    def test_quantize_levels(self) -> None:
        img = np.arange(256, dtype=np.uint8).reshape(16, 16)
        self.assertEqual(len(np.unique(operations.quantize(img, 3))), 8)
        with self.assertRaises(ParameterError):
            operations.quantize(img, 9)

    def test_lowpass_preserves_mean(self) -> None:
        img = synthetic_line_image()
        out = operations.lowpass(img, 30)
        self.assertAlmostEqual(float(out.mean()), float(img.mean()), delta=1.5)


class ScratchTest(unittest.TestCase):
    def test_skeleton_length(self) -> None:
        line = np.zeros((20, 20), np.uint8)
        line[5, 3:14] = 255  # 11 пикселей → 10 шагов
        self.assertAlmostEqual(skeleton_length(line), 10.0)
        diag = np.zeros((20, 20), np.uint8)
        for i in range(6):
            diag[i + 2, i + 2] = 255  # 5 диагональных шагов
        self.assertAlmostEqual(skeleton_length(diag), 5 * math.sqrt(2), places=6)

    def test_params_validation(self) -> None:
        for bad in ({"sobel_ksize": 4}, {"sigma": -1}, {"thr": 0}, {"thr_method": "x"},
                    {"close_ksize": 0}, {"min_area": 0}):
            with self.assertRaises(ParameterError, msg=str(bad)):
                PipelineParams(**bad)

    def test_pipeline_measures_known_line(self) -> None:
        res = run_pipeline(synthetic_line_image(), PipelineParams())
        self.assertEqual(len(res.components), 1)
        self.assertAlmostEqual(res.components[0]["length"], 160, delta=12)

    def test_pipeline_is_deterministic(self) -> None:
        img = synthetic_line_image()
        a = run_pipeline(img, PipelineParams())
        b = run_pipeline(img, PipelineParams())
        self.assertTrue(np.array_equal(a.skeleton, b.skeleton))


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.img = self.dir / "in" / "line.png"
        save(self.img, synthetic_line_image())

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_cli(self, *args: str) -> int:
        return main([*args, "--quiet"])

    def test_median_writes_csv_and_stages(self) -> None:
        out = self.dir / "out"
        code = self.run_cli("--method", "median", "--input", str(self.img.parent), "--output", str(out),
                            "--noise-sigma", "10")
        self.assertEqual(code, 0)
        self.assertTrue((out / "metrics_median.csv").is_file())
        self.assertTrue((out / "stages" / "line_median.png").is_file())
        self.assertTrue((out / "stages" / "line_noisy.png").is_file())

    def test_pipeline_runs(self) -> None:
        out = self.dir / "out"
        self.assertEqual(self.run_cli("--method", "pipeline", "--input", str(self.img), "--output", str(out)), 0)
        self.assertTrue((out / "metrics_pipeline.csv").is_file())

    def test_errors_give_nonzero_exit_code(self) -> None:
        out = str(self.dir / "out")
        empty = self.dir / "empty"
        empty.mkdir()
        self.assertEqual(self.run_cli("--input", str(self.dir / "нет.png"), "--output", out), 1)
        self.assertEqual(self.run_cli("--method", "pipeline", "--input", str(empty), "--output", out), 1)
        self.assertEqual(self.run_cli("--method", "pipeline", "--input", str(self.img), "--output", out,
                                      "--sobel-ksize", "4"), 1)
        self.assertEqual(self.run_cli("--method", "median", "--input", str(self.img), "--output", out,
                                      "--ksize", "4"), 1)
        bad = self.dir / "bad.txt"
        bad.write_text("не картинка")
        self.assertEqual(self.run_cli("--method", "sobel", "--input", str(bad), "--output", out), 1)


if __name__ == "__main__":
    unittest.main()
