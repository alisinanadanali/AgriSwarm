"""T03b inceleme çıktısı: uçuştan uçuşa eksik kalan ve telafi edilen hücreler.

Yardım elle yazılmıştır (politika değildir, anomaliye tepki vermez). İki zincir gösterilir:
yalnız 2. uçuşta yardım ve 2. uçuştan sonra her uçuşta yardım. Anomali türü gizli
gerçekliktir; yalnız debug için yazılır.

Kullanım:
    python scripts/plot_season.py --config configs/experiment.yaml --seed 42 --flights 18
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_flight import fly, help_plan

from agriswarm.config import load_config
from agriswarm.env.belief import BeliefConfig
from agriswarm.env.drone import DroneConfig, Flight, home_tasks, start_at_gap
from agriswarm.env.field import FieldConfig, make_zones
from agriswarm.env.forecast import FlightMemory
from agriswarm.env.scenario import ScenarioConfig, Season
from agriswarm.env.sensor import SURVEY, SensorConfig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--flights", type=int, default=18)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    raw = load_config(args.config)
    fc, sensor = FieldConfig.from_dict(raw["field"]), SensorConfig.from_dict(raw["sensor"])
    shape, fp = (fc.height, fc.width), sensor.footprint[SURVEY]
    zones, home = make_zones(fc.width, fc.height), [home_tasks(*shape, i, fp) for i in (0, 1)]

    n_maps = min(6, args.flights)
    fig, axes = plt.subplots(2, n_maps, figsize=(3.2 * n_maps, 6), squeeze=False)
    for row, (title, helps) in enumerate((("yalnız 2. uçuşta yardım", lambda f: f == 1), ("her uçuşta yardım", lambda f: f >= 1))):
        season = Season(ScenarioConfig.from_dict(raw["scenario"]), fc, args.seed)
        memory = FlightMemory(shape, BeliefConfig.from_dict(raw["belief"]), float(raw["belief"]["process_var_per_day"]))
        print(f"\n{title}\nuçuş  tür          B'nin ilk çekimi  önceki eksik  telafi  yeni eksik A/B")
        for f in range(args.flights):
            if f:
                season.advance()
            before = memory.missed > 0 if f else np.zeros(shape, dtype=bool)
            plans = [start_at_gap(t, memory.missed, fp) for t in home]
            first = plans[1][0]
            if helps(f):
                plans[1] = help_plan(plans[1], fc.width, fp)
            res = fly(Flight(*shape, DroneConfig.from_dict(raw["drone"]), fp), plans)
            obs = [o for s in res["shots"] for o in season.observe(sensor, **s._asdict())]
            memory.absorb(f, season.day, obs)
            gap = memory.missed > 0
            print(f"{f + 1:>4}  {season.kind or '-':<11}  ({first.y:>2}, {first.x:>2})          {before.sum():>8}"
                  f"  {(before & ~gap).sum():>10}  {(gap & (zones == 0)).sum():>8} / {(gap & (zones == 1)).sum()}")
            if f < n_maps:
                ax = axes[row, f]
                ax.imshow(np.where(gap, 1.0, np.where(before, 0.35, 0.0)), cmap="Oranges", vmin=0, vmax=1.2)
                ax.plot(first.x, first.y, "b^", ms=7)
                ax.axvline(fc.width / 2 - 0.5, color="k", ls="--", lw=0.8)
                ax.set_title(f"{title}\nuçuş {f + 1}", fontsize=9)
    fig.suptitle("Koyu: bu uçuşta eksik kaldı, açık: önceki eksik telafi edildi, üçgen: B'nin ilk çekimi")
    fig.tight_layout()
    out = Path(args.out or f"outputs/season_{Path(args.config).stem}_s{args.seed}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    print(f"\nPNG: {out}")


if __name__ == "__main__":
    main()
