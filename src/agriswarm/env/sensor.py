"""Bugünkü ölçüm modeli ve gözlem kaydı (T02a).

Ayak izindeki her hücre ayrı ve bağımsız ölçülür: y = s + e, e ~ N(0, sigma^2).
Gözlem [0, 1]'e kırpılmaz; kırpma Gauss gürültü varsayımını uçlarda bozardı.
Modların doğruluk farkı simülasyon varsayımıdır, fiziksel kalibrasyon değildir.

Gizli haritayı yalnız ``measure`` okur; diğer modüller sadece ``Observation`` görür.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

SURVEY = 0
INSPECTION = 1
MODE_NAMES = ("survey", "inspection")

_NOISE_STREAM = 1  # gürültüyü aynı seed'in başka kullanımlarından ayırır


class MeasurementId(NamedTuple):
    """Bir drone bir adımda tek çekim yapar; bu alanlar ölçümü tekil belirler."""

    flight: int  # uçuş tarihi d
    t: int  # uçuş içi adım
    drone: int
    mode: int
    y: int
    x: int


@dataclass(frozen=True)
class Observation:
    id: MeasurementId
    value: float
    noise_var: float  # R


@dataclass(frozen=True)
class SensorConfig:
    footprint: tuple[int, int]  # mod başına kare ayak izinin kenarı (tek sayı, hücre)
    sigma: tuple[float, float]  # mod başına gürültü standart sapması

    @classmethod
    def from_dict(cls, d: dict) -> "SensorConfig":
        cfg = cls(
            footprint=tuple(d[m]["footprint"] for m in MODE_NAMES),
            sigma=tuple(float(d[m]["sigma"]) for m in MODE_NAMES),
        )
        for f in cfg.footprint:
            if not isinstance(f, int) or f < 1 or f % 2 == 0:
                raise ValueError("footprint pozitif tek tamsayı olmalı")
        if not all(np.isfinite(s) and s > 0 for s in cfg.sigma):
            raise ValueError("sigma pozitif ve sonlu olmalı")
        return cfg


def measure(
    stress: np.ndarray,
    cfg: SensorConfig,
    *,
    seed: int,
    flight: int,
    t: int,
    drone: int,
    mode: int,
    y: int,
    x: int,
) -> list[Observation]:
    """(y, x) merkezli çekim. Grid dışına taşan hücreler atlanır.

    Gürültü çekim sırasından değil (seed, uçuş, adım, drone, mod, merkez) anahtarından
    türetilir. Ayak izinin tamamı için çekilir; kenarda atlama diğer hücreleri etkilemez.
    """
    h, w = stress.shape
    if not (0 <= y < h and 0 <= x < w):
        raise ValueError(f"merkez grid dışında: ({y}, {x})")
    if mode not in (SURVEY, INSPECTION):
        raise ValueError(f"bilinmeyen mod: {mode}")
    n, sigma = cfg.footprint[mode], cfg.sigma[mode]
    rng = np.random.default_rng([seed, _NOISE_STREAM, flight, t, drone, mode, y, x])
    noise = sigma * rng.standard_normal((n, n))

    r = n // 2
    out = []
    for i in range(n):
        for j in range(n):
            cy, cx = y - r + i, x - r + j
            if 0 <= cy < h and 0 <= cx < w:
                out.append(
                    Observation(
                        id=MeasurementId(flight, t, drone, mode, cy, cx),
                        value=float(stress[cy, cx] + noise[i, j]),
                        noise_var=sigma**2,
                    )
                )
    return out
