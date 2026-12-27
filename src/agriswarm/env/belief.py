"""Bağımsız hücreli temel belief (T02a). Yalnız gözlem kaydını kullanır.

Ters varyans ağırlıklı güncelleme:
    P+ = 1 / (1/P + 1/R),   mu+ = P+ * (mu/P + y/R)
"""

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from agriswarm.env.sensor import SURVEY, MeasurementId, Observation


@dataclass(frozen=True)
class BeliefConfig:
    prior_mean: float
    prior_var: float

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefConfig":
        cfg = cls(prior_mean=float(d["prior_mean"]), prior_var=float(d["prior_var"]))
        if not np.isfinite(cfg.prior_mean):
            raise ValueError("prior_mean sonlu olmalı")
        if not (np.isfinite(cfg.prior_var) and cfg.prior_var > 0):
            raise ValueError("prior_var pozitif ve sonlu olmalı")
        return cfg


class Belief:
    """Tek uçuşun haritası. Diziler (H, W), [y, x] indeksli."""

    def __init__(self, height: int, width: int, cfg: BeliefConfig, flight: int = 0):
        shape = (height, width)
        self.flight = flight
        self.mean = np.full(shape, cfg.prior_mean)
        self.var = np.full(shape, cfg.prior_var)
        self.last_t = np.full(shape, -1, dtype=np.int64)  # -1: bugün ölçülmedi
        self.count = np.zeros(shape, dtype=np.int64)  # bugünkü tekil ölçüm (iki mod)
        self.covered = np.zeros(shape, dtype=bool)  # bugün doğrudan Survey ile tarandı
        self._seen: dict[MeasurementId, Observation] = {}

    def update(self, observations: Iterable[Observation]) -> int:
        """Yeni ölçümleri işle ve sayısını döndür. Görülmüş kimlik bilgi eklemez."""
        n_new = 0
        for ob in observations:
            m = ob.id
            if m.flight != self.flight:
                raise ValueError("başka uçuşun ölçümü bugünkü taramaya işlenemez")
            if m in self._seen:
                if self._seen[m] != ob:
                    raise ValueError(f"aynı kimlikle farklı ölçüm: {m}")
                continue
            c = (m.y, m.x)
            post = 1.0 / (1.0 / self.var[c] + 1.0 / ob.noise_var)
            self.mean[c] = post * (self.mean[c] / self.var[c] + ob.value / ob.noise_var)
            self.var[c] = post
            self.last_t[c] = max(self.last_t[c], m.t)
            self.count[c] += 1
            if m.mode == SURVEY:
                self.covered[c] = True
            self._seen[m] = ob
            n_new += 1
        return n_new
