"""T02c inceleme çıktısı: sürpriz, güncellenen tahmin ve görülmeyen komşular.

Bugün her iki şeritten biri Survey ile taranır (aradaki hücreler görülmez), sonra en
kötüleşme yönlü sürprizlere birkaç Inspection yapılır. Bu düzen yalnız gösterim içindir,
bir politika değildir.

Kullanım:
    python scripts/plot_change.py --config configs/experiment.yaml --seed 42
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agriswarm.config import load_config
from agriswarm.env.belief import BeliefConfig
from agriswarm.env.change import ChangeBelief, ChangeConfig
from agriswarm.env.field import FieldConfig
from agriswarm.env.forecast import filter_forecast
from agriswarm.env.scenario import KINDS, ONSET, ScenarioConfig, generate_parcel, record_history, strip_route
from agriswarm.env.sensor import INSPECTION, SURVEY, SensorConfig

DELTA = 0.2  # yalnız bu gösterim için; olay eşiği T06'da kararlaştırılır


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kind", choices=KINDS, default=ONSET)
    p.add_argument("--inspections", type=int, default=8)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    raw = load_config(args.config)
    fc, sc = FieldConfig.from_dict(raw["field"]), ScenarioConfig.from_dict(raw["scenario"])
    sensor, prior = SensorConfig.from_dict(raw["sensor"]), BeliefConfig.from_dict(raw["belief"])
    parcel = generate_parcel(sc, fc, args.seed, args.kind)
    hist = record_history(parcel, sensor)
    f = filter_forecast(hist, prior, float(raw["belief"]["process_var_per_day"]))
    b = ChangeBelief(f, ChangeConfig.from_dict(raw["change"]), hist.today)

    innovations = []
    fp = sensor.footprint[SURVEY]
    values = np.full(hist.shape, np.nan)
    for drone in (0, 1):
        for t, (y, x) in enumerate(strip_route(*hist.shape, drone, fp, False)):
            if (y // fp) % 2 == 0:
                shot = parcel.observe(sensor, flight=hist.today, t=t, drone=drone, mode=SURVEY, y=y, x=x)
                innovations += b.update(shot)
                for o in shot:
                    values[o.id.y, o.id.x] = o.value
    z_day = np.full(hist.shape, np.nan)
    for i in innovations:
        z_day[i.id.y, i.id.x] = i.z_day

    top = sorted(innovations, key=lambda i: -i.z)[: args.inspections]
    print("En büyük kötüleşme sürprizleri ve ardından yapılan Inspection:")
    print(f"{'hücre (y,x)':>12} {'mu0':>6} {'Survey':>7} {'z':>6} {'P(w>δ)':>8} -> {'Insp.':>6} {'tahmin':>7} {'P(w>δ)':>7} {'gerçek w':>9}")
    for k, i in enumerate(top):
        c = (i.id.y, i.id.x)
        before = b.prob_change_above(DELTA)[c]
        o = parcel.observe(sensor, flight=hist.today, t=10_000 + k, drone=0, mode=INSPECTION, y=c[0], x=c[1])
        b.update(o)
        print(
            f"{str(c):>12} {f.mu0[c]:6.2f} {values[c]:7.2f} {i.z:6.2f} {before:8.2f} -> "
            f"{o[0].value:6.2f} {b.mean[c]:7.2f} {b.prob_change_above(DELTA)[c]:7.2f} {parcel.true_change[c]:9.2f}"
        )

    prob, event = b.prob_change_above(DELTA), parcel.true_change > DELTA
    for name, m in (("taranan", b.covered), ("görülmeyen", b.count == 0)):
        hit = f"{(prob[m & event] > 0.5).mean():.2f}" if (m & event).any() else "-"
        print(
            f"{name:>10}: gerçek olay hücresi {int((m & event).sum())}, yakalanan {hit}, "
            f"yanlış işaretlenen {int((prob[m & ~event] > 0.5).sum())} / {int((m & ~event).sum())}"
        )

    stress, unc = dict(cmap="RdYlGn_r", vmin=0, vmax=1), dict(cmap="viridis", vmin=0, vmax=np.sqrt(f.P0).max())
    change, prob_kw = dict(cmap="RdBu_r", vmin=-0.6, vmax=0.6), dict(cmap="magma", vmin=0, vmax=1)
    past = np.full((hist.today, *hist.shape), np.nan)
    for o in hist.observations:
        past[o.id.flight, o.id.y, o.id.x] = o.value
    panels = [(f"Geçmiş ölçüm, gün {hist.days[k]:g}", past[k], stress) for k in range(hist.today)]
    panels += [
        ("Bugünün beklentisi μ0 (kalıcı seviye)", f.mu0, stress),
        ("Bugünkü Survey ölçümü", values, stress),
        ("Sürpriz z (dondurulan beklentiye göre)", z_day, dict(cmap="RdBu_r", vmin=-4, vmax=4)),
        ("Yeni tahmin", b.mean, stress),
        ("Bugünkü doğrudan tarama", b.covered.astype(float), dict(cmap="Greys", vmin=0, vmax=1.5)),
        ("Belirsizlik önce √P0", np.sqrt(f.P0), unc),
        ("Belirsizlik sonra √P", np.sqrt(b.var), unc),
        ("Tahmini değişim w", b.w_mean, change),
        (f"P(w > {DELTA:g})", prob, prob_kw),
        ("GİZLİ bugün (debug)", parcel.truth[-1], stress),
        ("GİZLİ gerçek değişim (debug)", parcel.true_change, change),
    ]
    fig, axes = plt.subplots(3, 5, figsize=(19, 9))
    for ax in axes.ravel()[len(panels) :]:
        ax.axis("off")
    for ax, (title, data, kw) in zip(axes.ravel(), panels):
        ax.set_facecolor("0.6")
        fig.colorbar(ax.imshow(data, **kw), ax=ax, shrink=0.7)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"T02c ({args.kind}, seed {args.seed}). Gri: ölçüm yok. Gizli paneller yalnız debug içindir.")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path(args.out or f"outputs/change_{Path(args.config).stem}_{args.kind}_s{args.seed}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80)
    print(f"PNG: {out}")


if __name__ == "__main__":
    main()
