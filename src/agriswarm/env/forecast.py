"""Yalnız kayıtlı geçmişten bugünün başlangıç tahmini (T02b).

Filtre: hücre bağımsız rastgele yürüyüş, s_f = s_(f-1) + w,  w ~ N(0, q * gün).
    mu0 = m,   P0 = V + q * (bugün - önceki uçuş günü)
m ve V, bir önceki uçuş tarihindeki durumun tahmini ve varyansıdır.
Hiç ölçülmemiş hücrede m, V nüfus öncülüdür (geniş belirsizlik).
"""

from dataclasses import dataclass

import numpy as np

from agriswarm.env.belief import Belief, BeliefConfig
from agriswarm.env.scenario import History


@dataclass(frozen=True)
class Forecast:
    m: np.ndarray  # önceki uçuş tarihindeki durum tahmini
    V: np.ndarray
    mu0: np.ndarray  # bugünün dondurulmuş beklentisi
    P0: np.ndarray
    measured: np.ndarray  # geçmişte en az bir ölçümü olan hücreler


def _finish(m, V, measured, history: History, q: float) -> Forecast:
    return Forecast(m, V, m.copy(), V + q * (history.days[-1] - history.days[-2]), measured)


def _check_q(q: float) -> None:
    if not (np.isfinite(q) and q >= 0):
        raise ValueError("q negatif olamaz ve sonlu olmalı")


def filter_forecast(history: History, prior: BeliefConfig, q: float) -> Forecast:
    """Bütün geçmişi zaman sırasıyla işleyen, belirsizliği günle artan filtre."""
    _check_q(q)
    m = np.full(history.shape, prior.prior_mean)
    V = np.full(history.shape, prior.prior_var)
    measured = np.zeros(history.shape, dtype=bool)
    by_flight: list[list] = [[] for _ in range(history.today)]
    for o in history.observations:
        by_flight[o.id.flight].append(o)
    for f, obs in enumerate(by_flight):
        if f > 0:  # nüfus öncülü zamanla genişletilmez, yalnız ölçülmüş hücreler
            V = np.where(measured, V + q * (history.days[f] - history.days[f - 1]), V)
        b = Belief.from_maps(m, V, flight=f)
        b.update(obs)
        m, V = b.mean, b.var
        measured |= b.count > 0
    return _finish(m, V, measured, history, q)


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
    return _finish(m, V, measured, history, q)
