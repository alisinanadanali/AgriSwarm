"""T02a inceleme çıktısı: gizli harita, tahmin, belirsizlik, kapsama ve mod örnekleri.

Ölçüm düzeni gösterim içindir (politika değildir): üst yarı Survey ile döşenir, sonra
tahmini en yüksek 20 hücreye Inspection yapılır. Hedefler yalnız belief'ten seçilir.

Kullanım:
    python scripts/plot_belief.py --config configs/experiment.yaml --seed 42
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agriswarm.config import load_config
from agriswarm.env.belief import Belief, BeliefConfig
from agriswarm.env.field import FieldConfig, generate_field
from agriswarm.env.sensor import INSPECTION, MODE_NAMES, SURVEY, SensorConfig, measure


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    raw = load_config(args.config)
    fc = FieldConfig.from_dict(raw["field"])
    sc = SensorConfig.from_dict(raw["sensor"])
    stress = generate_field(fc, args.seed).stress
    belief = Belief(fc.height, fc.width, BeliefConfig.from_dict(raw["belief"]))
    prior_mean, prior_var = belief.mean[0, 0], belief.var[0, 0]

    t, k = 0, sc.footprint[SURVEY]
    for y in range(k // 2, fc.height // 2, k):
        for x in range(k // 2, fc.width, k):
            belief.update(
                measure(stress, sc, seed=args.seed, flight=0, t=t, drone=0, mode=SURVEY, y=y, x=x)
            )
            t += 1
    for i in np.argsort(belief.mean, axis=None)[::-1][:20]:
        y, x = np.unravel_index(i, belief.mean.shape)
        belief.update(
            measure(stress, sc, seed=args.seed, flight=0, t=t, drone=0, mode=INSPECTION, y=int(y), x=int(x))
        )
        t += 1

    # Aynı hücrede iki modun tekrarlı ölçümleri; belief'e işlenmez
    cy, cx = (int(v) for v in np.unravel_index(np.argmax(belief.mean), belief.mean.shape))
    samples = {}
    for mode in (SURVEY, INSPECTION):
        shots = (
            measure(stress, sc, seed=args.seed, flight=0, t=10_000 + j, drone=0, mode=mode, y=cy, x=cx)
            for j in range(300)
        )
        samples[mode] = [o.value for s in shots for o in s if (o.id.y, o.id.x) == (cy, cx)]

    seen = belief.count > 0
    print(f"öncül: ortalama {prior_mean:.4f}, varyans {prior_var:.4f}")
    print(f"ölçülen hücre: {seen.sum()} / {seen.size}, Survey ile kapsanan: {belief.covered.sum()}")
    err = np.abs(belief.mean - stress)
    print(f"MAE ölçülen: {err[seen].mean():.4f}, aynı hücrelerde yalnız öncül: {np.abs(prior_mean - stress)[seen].mean():.4f}")
    print(f"varyans: ölçülmemiş {prior_var:.4f}, bir Survey {belief.var[belief.count == 1].max():.4f}, en düşük {belief.var.min():.5f}")
    for mode, v in samples.items():
        print(f"hücre ({cy}, {cx}) gerçek {stress[cy, cx]:.3f} | {MODE_NAMES[mode]:>10}: ort {np.mean(v):.3f}, std {np.std(v):.3f}")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    panels = [
        (stress, "Gizli gerçek stres (yalnız debug)", "RdYlGn_r", 0, 1),
        (belief.mean, "Tahmin (belief ortalaması)", "RdYlGn_r", 0, 1),
        (np.sqrt(belief.var), "Belirsizlik (standart sapma)", "viridis", 0, None),
        (belief.covered, "Bugün Survey ile kapsanan", "Greys", 0, 1),
        (belief.count, "Bugünkü ölçüm sayısı", "Blues", 0, None),
    ]
    for ax, (data, title, cmap, lo, hi) in zip(axes.flat, panels):
        im = ax.imshow(data, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.75)
    ax = axes.flat[5]
    bins = np.linspace(stress[cy, cx] - 0.5, stress[cy, cx] + 0.5, 41)
    for mode, color in ((SURVEY, "tab:orange"), (INSPECTION, "tab:blue")):
        ax.hist(samples[mode], bins=bins, alpha=0.6, color=color, label=MODE_NAMES[mode])
    ax.axvline(stress[cy, cx], color="k", ls="--", label="gerçek değer")
    ax.set_title(f"Hücre ({cy}, {cx}): mod başına 300 ölçüm")
    ax.set_xlabel("ölçülen değer (kırpılmamış)")
    ax.set_ylabel("adet")
    ax.legend()
    fig.suptitle(f"T02a, {Path(args.config).stem}, seed {args.seed}. Sentetik sensör, fiziksel kalibrasyon değildir.")
    fig.tight_layout()
    out = Path(args.out or f"outputs/belief_{Path(args.config).stem}_s{args.seed}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    print(f"PNG: {out}")


if __name__ == "__main__":
    main()
