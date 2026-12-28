"""Yalnız kayıtlı geçmişten bugünün başlangıç tahmini (T02b).

Filtre: hücre bağımsız rastgele yürüyüş, s_f = s_(f-1) + w,  w ~ N(0, q * gün).
    mu0 = m,   P0 = V + q * (bugün - önceki uçuş günü)
m ve V, bir önceki uçuş tarihindeki durumun tahmini ve varyansıdır.
Hiç ölçülmemiş hücrede m, V nüfus öncülüdür (geniş belirsizlik).
"""

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from agriswarm.env.belief import Belief, BeliefConfig
from agriswarm.env.scenario import History
from agriswarm.env.sensor import Observation


@dataclass(frozen=True)
class Forecast:
    m: np.ndarray  # önceki uçuş tarihindeki durum tahmini
    V: np.ndarray
    mu0: np.ndarray  # bugünün dondurulmuş beklentisi
    P0: np.ndarray
    measured: np.ndarray  # geçmişte en az bir ölçümü olan hücreler


def _check_q(q: float) -> None:
    if not (np.isfinite(q) and q >= 0):
        raise ValueError("q negatif olamaz ve sonlu olmalı")


class FlightMemory:
    """Uçuştan uçuşa taşınan bilgi. Boyutu uçuş sayısıyla büyümez.

    ``m``, ``V``: son uçuş günündeki durumun tahmini ve varyansı.
    ``missed``: hücrenin en son Survey'inden beri taranmadan geçen uçuş sayısı.
    """

    def __init__(self, shape: tuple[int, int], prior: BeliefConfig, q: float):
        _check_q(q)
        self.q = q
        self.m = np.full(shape, prior.prior_mean)
        self.V = np.full(shape, prior.prior_var)
        self.measured = np.zeros(shape, dtype=bool)
        self.missed = np.zeros(shape, dtype=np.int64)
        self.flight = -1
        self.day: float | None = None

    def absorb(self, flight: int, day: float, observations: Iterable[Observation]) -> None:
        """Biten uçuşun bütün ölçümlerini işle (iki drone birlikte)."""
        if flight != self.flight + 1 or (self.day is not None and day <= self.day):
            raise ValueError("uçuşlar sırayla ve artan günlerle işlenmeli")
        V = self.V
        if self.day is not None:  # nüfus öncülü zamanla genişletilmez, yalnız ölçülmüş hücreler
            V = np.where(self.measured, V + self.q * (day - self.day), V)
        b = Belief.from_maps(self.m, V, flight)
        b.update(observations)
        self.m, self.V = b.mean, b.var
        self.measured |= b.count > 0
        self.missed = np.where(b.covered, 0, self.missed + 1)
        self.flight, self.day = flight, day

    def forecast(self, day: float) -> Forecast:
        """Bir sonraki uçuş gününün başlangıç tahmini."""
        if self.day is None or day <= self.day:
            raise ValueError("tahmin günü işlenen son uçuştan sonra olmalı")
        P0 = self.V + self.q * (day - self.day)
        return Forecast(self.m.copy(), self.V.copy(), self.m.copy(), P0, self.measured.copy())


def filter_forecast(history: History, prior: BeliefConfig, q: float) -> Forecast:
    """Bütün geçmişi zaman sırasıyla işleyen, belirsizliği günle artan filtre."""
    memory = FlightMemory(history.shape, prior, q)
    by_flight: list[list] = [[] for _ in range(history.today)]
    for o in history.observations:
        by_flight[o.id.flight].append(o)
    for f, obs in enumerate(by_flight):
        memory.absorb(f, history.days[f], obs)
    return memory.forecast(history.days[-1])


def last_observation_forecast(history: History, prior: BeliefConfig, q: float) -> Forecast:
    """Karşılaştırma: hücrenin yalnız en son ölçümü, yaşına göre artan varyansla."""
    _check_q(q)
    m = np.full(history.shape, prior.prior_mean)
    V = np.full(history.shape, prior.prior_var)
    measured = np.zeros(history.shape, dtype=bool)
    prev_day = history.days[-2]
    for o in sorted(history.observations, key=lambda o: (o.id.flight, o.id.t)):
        c = (o.id.y, o.id.x)
        m[c] = o.value
        V[c] = o.noise_var + q * (prev_day - history.days[o.id.flight])
        measured[c] = True
    return Forecast(m, V, m.copy(), V + q * (history.days[-1] - prev_day), measured)
