"""Nüfus öncülünü ve süreç gürültüsü q'yu ayrılmış parsellerden hesapla (T02a/T02b).

Bu seed'ler yalnız burada kullanılır; eğitim, doğrulama ve testte kullanılmaz.
Öncül: önceki uçuş tarihindeki (d-1) gizli stresin havuzlanmış ortalama ve varyansı.
q: ardışık uçuşlar arası değişimin karesel ortalaması / gün.

Kullanım:
    python scripts/compute_prior.py --config configs/experiment.yaml
"""

import argparse

import numpy as np

from agriswarm.config import load_config
from agriswarm.env.field import FieldConfig
from agriswarm.env.scenario import SPLITS, ScenarioConfig, generate_parcel

N_PARCELS = 200


def population_stats(raw: dict, n: int = N_PARCELS) -> tuple[float, float, float]:
    """(prior_mean, prior_var, q)."""
    fc, sc = FieldConfig.from_dict(raw["field"]), ScenarioConfig.from_dict(raw["scenario"])
    first = SPLITS["prior"][0]
    prev, sq = [], []
    for i in range(n):
        truth = generate_parcel(sc, fc, first + i).truth
        prev.append(truth[-2])
        sq.append(np.mean(np.diff(truth, axis=0) ** 2))
    return float(np.mean(prev)), float(np.var(prev)), float(np.mean(sq) / sc.interval_days)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    mean, var, q = population_stats(load_config(args.config))
    print(f"{args.config}: prior_mean={mean:.4f} prior_var={var:.4f} process_var_per_day={q:.6f}")


if __name__ == "__main__":
    main()
