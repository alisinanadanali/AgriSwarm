"""Geçmişsiz başlangıç öncülünü ayrılmış seed kümesinden hesapla (T02a).

Bu seed'ler yalnız öncül içindir; eğitim, doğrulama ve testte kullanılmaz.

Kullanım:
    python scripts/compute_prior.py --config configs/experiment.yaml
"""

import argparse

import numpy as np

from agriswarm.config import load_config
from agriswarm.env.field import FieldConfig, generate_field


def population_prior(cfg: FieldConfig, first_seed: int, n: int) -> tuple[float, float]:
    """Bütün hücrelerin havuzlanmış ortalaması ve varyansı."""
    maps = np.stack([generate_field(cfg, first_seed + i).stress for i in range(n)])
    return float(maps.mean()), float(maps.var())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--first-seed", type=int, default=900_000)
    p.add_argument("--n", type=int, default=200)
    args = p.parse_args()
    cfg = FieldConfig.from_dict(load_config(args.config)["field"])
    mean, var = population_prior(cfg, args.first_seed, args.n)
    print(f"{args.config}: prior_mean={mean:.4f} prior_var={var:.4f} (std={var**0.5:.4f})")


if __name__ == "__main__":
    main()
