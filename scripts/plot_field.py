"""Tarla haritasını PNG olarak çiz ve terminale özet yaz (inceleme/debug aracı).

Kullanım:
    python scripts/plot_field.py --config configs/experiment.yaml --seed 42
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agriswarm.config import load_config
from agriswarm.env.field import FieldConfig, field_summary, generate_field


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None, help="PNG yolu (varsayılan: outputs/field_<cfg>_s<seed>.png)")
    args = p.parse_args()

    cfg = FieldConfig.from_dict(load_config(args.config)["field"])
    field = generate_field(cfg, args.seed)

    for k, v in field_summary(field).items():
        print(f"{k:>24}: {v:.4f}" if isinstance(v, float) else f"{k:>24}: {v}")
    print("clusters (cx, cy, sigma, aspect, theta_deg, peak):")
    for c in field.clusters:
        print(f"  ({c.cx:6.2f}, {c.cy:6.2f}, {c.sigma:4.2f}, {c.aspect:4.2f}, {np.degrees(c.theta):6.1f}, {c.peak:4.2f})")

    out = Path(args.out or f"outputs/field_{Path(args.config).stem}_s{args.seed}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(field.stress, cmap="RdYlGn_r", vmin=0, vmax=1, origin="upper")
    ax.axvline(cfg.width / 2 - 0.5, color="k", ls="--", lw=1.5)
    ax.text(0.25, 1.01, "Zone A", ha="center", va="bottom", transform=ax.transAxes)
    ax.text(0.75, 1.01, "Zone B", ha="center", va="bottom", transform=ax.transAxes)
    ax.scatter([c.cx for c in field.clusters], [c.cy for c in field.clusters], marker="x", c="k", s=30, label="küme merkezi (warp öncesi)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"Gizli stres haritası — {cfg.width}x{cfg.height}, {cfg.area_ha:.0f} ha, seed {args.seed}", pad=20)
    ax.set_xlabel("x (hücre)")
    ax.set_ylabel("y (hücre)")
    fig.colorbar(im, ax=ax, label="stres (0 sağlıklı – 1 maks.)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"PNG: {out}")


if __name__ == "__main__":
    main()
