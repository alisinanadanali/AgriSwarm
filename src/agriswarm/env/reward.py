"""Karar maliyeti ve takım ödülü (T06, T08c). Saf fonksiyonlar; uçuş ve mesaj bilmez.

Olay iki yönlüdür: |w| = |s_d - s_(d-1)| > delta (kötüleşme veya olağan dışı iyileşme). Ortak
harita, p = P(|w| > delta) yeterince yüksekse hücreye alarm verir; eşik cost_false_alarm / (cost_miss + cost_false_alarm)'dır.

Hücre başına maliyet haritası üç sinyalden biridir:
    error_cost  alarmın GİZLİ gerçeğe göre hatası (ana ödül; yalnız simülasyonda hesaplanır)
    model_risk  modelin kendi beklediği hata, min(c_miss * p, c_fa * (1 - p)) (kontrol)
    variance    bağımsız hücreli varyansın başlangıca oranı (eski ödül, kontrol)

İlk iki sinyale bilgi terimi eklenir: info_weight * (varyansın başlangıca oranı). Böylece
olay çıkmayan yerde de tarama değerlidir; uzun süredir bakılmayan yer daha çok kazandırır.
Bir hücrenin yalnız ilk Survey'i ve Inspection'ları sayılır; tekrar Survey bilgi değeri getirmez.
``error_cost`` sinyalinde GERÇEK olay hücresinin bilgi terimi event_weight ile çarpılır (D-049);
model_risk gizli gerçeği hiç kullanmaz.

Uçuş sonunda taranmamış her hücre unscanned_cost * min(üst üste atlanan uçuş, max_skips) keser (D-048).

Kazanç, maliyetin adım öncesi - sonrası farkıdır; negatif olabilir ve kırpılmaz.
    genel toplamlı: r_i = alpha * (G_A + G_B) + beta * G_i - lambda * E_i
    tam ortak:      r   = G_A + G_B - lambda * (E_A + E_B)
Taranmamış yer cezası, uçuşun son adımında G'den düşülür.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from agriswarm.env.change import ChangeBelief

ERROR_COST, MODEL_RISK, VARIANCE = "error_cost", "model_risk", "variance"
SIGNALS = (ERROR_COST, MODEL_RISK, VARIANCE)


@dataclass(frozen=True)
class RewardConfig:
    signal: str
    shared: bool  # True: tam ortak ödül
    delta: float
    cost_miss: float
    cost_false_alarm: float
    alpha: float
    beta: float
    energy_weight: float  # lambda
    info_weight: float  # belirsizlik azalmasının ağırlığı; variance sinyalinde kullanılmaz
    event_weight: float  # gerçek olay hücresinde info_weight'in katı
    unscanned_cost: float  # c_u: ilk kez atlanan hücre başına
    max_skips: int  # atlama katının üst sınırı

    @classmethod
    def from_dict(cls, d: dict) -> "RewardConfig":
        cfg = cls(d["signal"], d["shared"], *(float(d[k]) for k in (
            "delta", "cost_miss", "cost_false_alarm", "alpha", "beta", "energy_weight", "info_weight",
            "event_weight", "unscanned_cost")), d["max_skips"])  # fmt: skip
        if cfg.signal not in SIGNALS or type(cfg.shared) is not bool:
            raise ValueError(f"signal {SIGNALS} içinde, shared true/false olmalı")
        if type(cfg.max_skips) is not int or cfg.max_skips < 1:
            raise ValueError("max_skips en az 1 olan bir tam sayı olmalı")
        numbers = (cfg.delta, cfg.cost_miss, cfg.cost_false_alarm, cfg.alpha, cfg.beta, cfg.energy_weight, cfg.info_weight,
                   cfg.event_weight, cfg.unscanned_cost)  # fmt: skip
        if not all(np.isfinite(v) and v >= 0 for v in numbers) or not cfg.cost_miss * cfg.cost_false_alarm > 0:
            raise ValueError("ağırlıklar sonlu ve negatif olmayan, hata maliyetleri pozitif olmalı")
        return cfg


def model_risk(p: np.ndarray, cfg: RewardConfig) -> np.ndarray:
    """En iyi alarm kararının, modele göre beklenen hatası."""
    return np.minimum(cfg.cost_miss * p, cfg.cost_false_alarm * (1 - p))


def alarms(p: np.ndarray, cfg: RewardConfig) -> np.ndarray:
    """``model_risk``'i en küçük yapan karar."""
    return cfg.cost_miss * p > cfg.cost_false_alarm * (1 - p)


def error_cost(p: np.ndarray, event: np.ndarray, cfg: RewardConfig) -> np.ndarray:
    """Alarm kararının gerçek hatası. ``event`` gizli etikettir."""
    a = alarms(p, cfg)
    return cfg.cost_miss * (event & ~a) + cfg.cost_false_alarm * (a & ~event)


def cost_map(belief: ChangeBelief, event: np.ndarray | None, cfg: RewardConfig) -> np.ndarray:
    """(2, H, W): hücre başına [karar maliyeti, ağırlıklı belirsizlik].

    ``event`` yalnız ``error_cost`` için kullanılır.
    """
    if cfg.signal == VARIANCE:
        uncertainty = belief.direct.var / belief.forecast.P0
        return np.stack([uncertainty, np.zeros_like(uncertainty)])
    p = belief.prob_change_beyond(cfg.delta)
    decision = model_risk(p, cfg) if cfg.signal == MODEL_RISK else error_cost(p, event, cfg)
    info = cfg.info_weight * belief.direct.novel_var / belief.forecast.P0
    if cfg.signal == ERROR_COST:
        info = np.where(event, cfg.event_weight, 1.0) * info
    return np.stack([decision, info])


def unscanned_penalty(covered: np.ndarray, missed: np.ndarray, cfg: RewardConfig) -> np.ndarray:
    """(H, W): uçuş sonunda kesilen ceza. ``missed``: bu uçuştan önce üst üste atlanan uçuş sayısı."""
    return np.where(covered, 0.0, cfg.unscanned_cost * np.minimum(missed + 1, cfg.max_skips))


def zone_sums(values: np.ndarray, zones: np.ndarray) -> np.ndarray:
    """(..., H, W) -> (..., 2), bölge başına toplam: [A, B]. Kazancı hangi drone'un sağladığına bakmaz."""
    return np.stack([values[..., zones == i].sum(-1) for i in (0, 1)], axis=-1)


def rewards(gain: Sequence[float], energy: Sequence[float], cfg: RewardConfig) -> tuple[float, float]:
    """Bölge kazançları ve drone enerjilerinden iki ödül.

    Doğrusaldır: iki planın farkları verilirse sonuç (ΔU_A, ΔU_B) olur.
    """
    total = float(sum(gain))
    if cfg.shared:
        r = total - cfg.energy_weight * float(sum(energy))
        return r, r
    return tuple(float(cfg.alpha * total + cfg.beta * g - cfg.energy_weight * e) for g, e in zip(gain, energy))


def team_value(real_gain: Sequence[float], energy: Sequence[float], energy_price: float) -> float:
    """W: önlenen gerçek hata maliyeti - enerji bedeli. Ödül modundan bağımsız değerlendirme."""
    return float(sum(real_gain) - energy_price * sum(energy))
