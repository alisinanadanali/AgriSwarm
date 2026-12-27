"""T02b inceleme çıktısı: her senaryo türü için tarih şeridi ve tahmin özeti.

Kullanım:
    python scripts/plot_forecast.py --config configs/experiment.yaml --seed 42
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agriswarm.config import load_config
from agriswarm.env.belief import BeliefConfig
from agriswarm.env.field import FieldConfig
from agriswarm.env.forecast import filter_forecast, last_observation_forecast
from agriswarm.env.scenario import KINDS, ScenarioConfig, generate_parcel, record_history
from agriswarm.env.sensor import SensorConfig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=8, help="özet tablosunda tür başına parsel")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    raw = load_config(args.config)
    fc, sc = FieldConfig.from_dict(raw["field"]), ScenarioConfig.from_dict(raw["scenario"])
    sensor, prior = SensorConfig.from_dict(raw["sensor"]), BeliefConfig.from_dict(raw["belief"])
    q = float(raw["belief"]["process_var_per_day"])

    print(f"Bugünkü gerçek durum için MAE (tür başına {args.n} parsel) ve filtrenin standart hatası")
    print(f"{'tür':>10} {'öncül':>7} {'son göz.':>8} {'filtre':>7} {'std(e/√P0)':>11} {'|w|>0,2 hücrede':>16} {'son uçuşta eksik':>17}")
    shown = {}
    for kind in KINDS:
        mae, z, z_event, gap = [], [], [], []
        for i in range(args.n):
            parcel = generate_parcel(sc, fc, args.seed + i, kind)
            hist = record_history(parcel, sensor)
            filt = filter_forecast(hist, prior, q)
            last = last_observation_forecast(hist, prior, q)
            s = parcel.truth[-1]
            last_seen = {(o.id.y, o.id.x) for o in hist.observations if o.id.flight == hist.today - 1}
            gap.append(1 - len(last_seen) / s.size)
            mae.append([np.abs(m - s).mean() for m in (prior.prior_mean, last.mu0, filt.mu0)])
            e = (s - filt.mu0) / np.sqrt(filt.P0)
            z.append(e.ravel())
            z_event.append(e[np.abs(parcel.true_change) > 0.2])
            if i == 0:
                shown[kind] = (parcel, hist, filt)
        ev = np.concatenate(z_event)
        ev_txt = f"{np.sqrt(np.mean(ev**2)):.2f}" if len(ev) else "-"
        a, b, c = np.mean(mae, axis=0)
        print(f"{kind:>10} {a:7.4f} {b:8.4f} {c:7.4f} {np.concatenate(z).std():11.2f} {ev_txt:>16} {np.mean(gap):17.1%}")

    n = sc.n_past
    titles = (
        [f"Gizli, gün {d:g}" for d in shown[KINDS[0]][0].days[:-1]]
        + [f"Gizli, bugün (gün {shown[KINDS[0]][0].days[-1]:g})"]
        + [f"Ölçüm, uçuş {f}" for f in range(n)]
        + ["Beklenti μ0", "Belirsizlik √P0", "Gerçek değişim w"]
    )
    fig, axes = plt.subplots(len(KINDS), len(titles), figsize=(2.6 * len(titles), 2.2 * len(KINDS)))
    p0_max = max(np.sqrt(f.P0).max() for _, _, f in shown.values())
    for row, kind in zip(axes, KINDS):
        parcel, hist, filt = shown[kind]
        seen = np.full((n, *hist.shape), np.nan)
        for o in hist.observations:
            seen[o.id.flight, o.id.y, o.id.x] = o.value
        stress = dict(cmap="RdYlGn_r", vmin=0, vmax=1)
        panels = [(m, stress) for m in (*parcel.truth, *seen, filt.mu0)]
        panels.append((np.sqrt(filt.P0), dict(cmap="viridis", vmin=0, vmax=p0_max)))
        panels.append((parcel.true_change, dict(cmap="RdBu_r", vmin=-0.6, vmax=0.6)))
        for ax, (data, kw) in zip(row, panels):
            ax.set_facecolor("0.6")  # eksik ölçüm gri
            im = ax.imshow(data, **kw)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(im, ax=row[-1], shrink=0.7)
        row[0].set_ylabel(kind, fontsize=12)
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=10)
    fig.suptitle("T02b: gizli haritalar ve w yalnız debug içindir; μ0 ve √P0 yalnız geçmişten. Gri: rotanın ulaşmadığı hücreler.")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path(args.out or f"outputs/forecast_{Path(args.config).stem}_s{args.seed}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80)
    print(f"PNG: {out}")


if __name__ == "__main__":
    main()
