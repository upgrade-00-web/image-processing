"""Модели шума. Все генераторы инициализируются фиксированным seed (воспроизводимость)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import ParameterError
from .io_utils import to_uint8

DEFAULT_SEED = 42
MIXED_SP_AMOUNT = 0.02  # доля импульсных пикселей в смешанном шуме

KINDS = ("gauss", "sp", "mixed")


@dataclass(frozen=True)
class NoiseSpec:
    """Описание шума.

    kind: ``gauss`` — гауссов (level = СКО σ, в уровнях яркости);
          ``sp`` — «соль и перец» (level = доля испорченных пикселей, 0…1);
          ``mixed`` — гауссов σ = level плюс 2 % импульсов.
    """

    kind: str
    level: float

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ParameterError(f"неизвестный тип шума «{self.kind}», допустимы {KINDS}")
        if self.level <= 0:
            raise ParameterError("уровень шума должен быть больше нуля")
        if self.kind == "sp" and self.level >= 1:
            raise ParameterError("доля импульсного шума должна быть меньше 1")

    @property
    def key(self) -> str:
        """Короткий идентификатор для CSV и имён файлов."""
        return f"{self.kind}_{self.level:g}"

    @property
    def label(self) -> str:
        """Подпись для графиков и таблиц."""
        if self.kind == "gauss":
            return f"Гаусс σ={self.level:g}"
        if self.kind == "sp":
            return f"Импульсный {self.level * 100:g}%"
        return f"Смесь σ={self.level:g}+{MIXED_SP_AMOUNT * 100:g}%"


def add_noise(img: np.ndarray, spec: NoiseSpec, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Возвращает зашумлённую копию изображения (uint8)."""
    rng = np.random.default_rng(seed)
    out = img.astype(np.float64)
    if spec.kind in ("gauss", "mixed"):
        out = out + rng.normal(0.0, spec.level, img.shape)
    result = to_uint8(out)
    if spec.kind in ("sp", "mixed"):
        amount = spec.level if spec.kind == "sp" else MIXED_SP_AMOUNT
        r = rng.random(img.shape)
        result[r < amount / 2] = 0
        result[(r >= amount / 2) & (r < amount)] = 255
    return result
