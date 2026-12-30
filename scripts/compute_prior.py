"""Nüfus öncülünü, q'yu ve değişim karışımını ayrılmış tarlalardan hesapla (T02a–T03b).

Bu seed'ler yalnız burada kullanılır; eğitim, doğrulama ve testte kullanılmaz.
Her tarla uçuş dizisinde (``Season``) dengeye gelene kadar ilerletilir, sonra ölçülür.
prior_var yalnız bilgi içindir; config'de geniş bir değer kullanılır (D-047).
Öncül: önceki uçuş tarihindeki (d-1) gizli stresin havuzlanmış ortalama ve varyansı.
q: ardışık uçuşlar arası değişimin karesel ortalaması / gün.
Karışım: aynı değişimlere uydurulan sıfır ortalamalı iki Gauss (olağan + seyrek olay);
ağırlıklı varyansları yine q'ya eşittir.

Kullanım:
    python scripts/compute_prior.py --config configs/experiment.yaml
"""

import argparse

import numpy as np

from agriswarm.config import load_config
from agriswarm.env.field import FieldConfig
from agriswarm.env.scenario import SPLITS, ScenarioConfig, Season

N_PARCELS = 200
BURN_IN = 10  # ortalama stresin dengeye geldiği uçuş (T03b ölçümü)
N_INTERVALS = 5  # sonrasında tarla başına ölçülen aralık


def fit_change_mixture(sq: np.ndarray, tol: float = 1e-6, max_iter: int = 500) -> tuple[float, float]:
    """Karesel değişimlerden EM ile (event_prob, ordinary_share = v0 / ortalama)."""
    total = sq.mean()
    p, v0, v1 = 0.05, total / 10, total * 10
    for _ in range(max_iter):
        old = np.array([p, v0, v1])
        ordinary = (1 - p) / np.sqrt(v0) * np.exp(-sq / (2 * v0))
        event = p / np.sqrt(v1) * np.exp(-sq / (2 * v1))
        g = event / (ordinary + event)
        p, v0, v1 = g.mean(), ((1 - g) * sq).sum() / (1 - g).sum(), (g * sq).sum() / g.sum()
        if np.max(np.abs(np.array([p, v0, v1]) / old - 1)) < tol:
            return float(p), float(v0 / total)
    raise RuntimeError("EM yakınsamadı")


def population_stats(raw: dict, n: int = N_PARCELS) -> tuple[float, float, float, float, float]:
    """(prior_mean, prior_var, q, event_prob, ordinary_share)."""
    fc, sc = FieldConfig.from_dict(raw["field"]), ScenarioConfig.from_dict(raw["scenario"])
    first = SPLITS["prior"][0]
    prev, sq = [], []
    for i in range(n):
        season = Season(sc, fc, first + i)
        for _ in range(BURN_IN):
            season.advance()
        for _ in range(N_INTERVALS):
            old = season.truth
            season.advance()
            prev.append(old)
            sq.append((season.truth - old) ** 2)
    sq = np.concatenate(sq).ravel()
    return (float(np.mean(prev)), float(np.var(prev)), float(sq.mean() / sc.interval_days), *fit_change_mixture(sq))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    mean, var, q, event_prob, share = population_stats(load_config(args.config))
    print(
        f"{args.config}: prior_mean={mean:.4f} prior_var={var:.4f} process_var_per_day={q:.6f} "
        f"event_prob={event_prob:.4f} ordinary_share={share:.4f}"
    )


if __name__ == "__main__":
    main()
