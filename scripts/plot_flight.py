"""T03a inceleme çıktısı: temel uçuş ve elle yazılmış bir yardım uçuşu.

Yardım planı gösterim içindir (politika değildir): B, taramasının yarısında A'nın bölgesine
geçer, yolda Survey'e devam eder, hedefte Inspection yapar ve kendi rotasına döner. A bunu
bilmez ve kendi rotasını izler. Hiçbir ölçüm değeri veya gizli harita kullanılmaz.

Kullanım:
    python scripts/plot_flight.py --config configs/experiment.yaml
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agriswarm.config import load_config
from agriswarm.env.drone import MOVES, Action, DroneConfig, Flight, Task, follow, home_tasks
from agriswarm.env.field import FieldConfig, make_zones
from agriswarm.env.sensor import INSPECTION, SURVEY, SensorConfig


def fly(flight: Flight, plans: list[list[Task]]) -> dict:
    """Uçuşu bitir; yol, çekim ve enerji dökümünü döndür."""
    plans = [list(p) for p in plans]
    paths = [[d.pos] for d in flight.drones]
    shots, energy, blocked_total = [], [Counter(), Counter()], 0
    while not flight.done:
        actions = [follow(flight, i, plans[i]) for i in (0, 1)]
        before = [d.battery for d in flight.drones]
        new, blocked = flight.step(actions)
        blocked_total += len(blocked)
        for s in new:
            plans[s.drone].pop(0)
        shots += new
        for i, a in enumerate(actions):
            if a is None:
                continue
            key = "engellenme" if i in blocked else "hareket" if a in MOVES else Action(a).name.lower()
            energy[i][key] += before[i] - flight.drones[i].battery
            paths[i].append(flight.drones[i].pos)
    return dict(paths=paths, shots=shots, energy=energy, blocked=blocked_total, steps=flight.t)


def survey_count(shots, drone: int, shape: tuple[int, int], footprint: int) -> np.ndarray:
    n, r = np.zeros(shape, dtype=int), footprint // 2
    for s in shots:
        if s.drone == drone and s.mode == SURVEY:
            n[s.y - r : s.y + r + 1, s.x - r : s.x + r + 1] += 1
    return n


def help_plan(home: list[Task], width: int, footprint: int) -> list[Task]:
    """Yarı yolda A'nın bölgesinin ortasına git, 5 Inspection yap, kendi rotana dön."""
    k = len(home) // 2
    y, target = home[k].y, width // 4
    way = [Task(SURVEY, y, x) for x in range(width // 2 - 2, target, -footprint)]
    look = [Task(INSPECTION, y + dy, target + dx) for dy, dx in ((0, 0), (0, -1), (1, -1), (1, 0), (1, 1))]
    return home[:k] + way + look + home[k:]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    raw = load_config(args.config)
    fc, cfg = FieldConfig.from_dict(raw["field"]), DroneConfig.from_dict(raw["drone"])
    fp = SensorConfig.from_dict(raw["sensor"]).footprint[SURVEY]
    shape, zones = (fc.height, fc.width), make_zones(fc.width, fc.height)
    home = [home_tasks(*shape, i, fp) for i in (0, 1)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, (title, plans) in zip(
        axes, (("Temel uçuş", home), ("B yardıma gider", [home[0], help_plan(home[1], fc.width, fp)]))
    ):
        flight = Flight(*shape, cfg, fp)
        capacity = [d.battery for d in flight.drones]
        res = fly(flight, plans)
        n = [survey_count(res["shots"], i, shape, fp) for i in (0, 1)]
        seen = (n[0] + n[1]) > 0
        print(f"\n{title}: {res['steps']} adım, engellenme {res['blocked']}")
        for i, name in enumerate("AB"):
            own = zones == i
            parts = ", ".join(f"{k} {v}" for k, v in sorted(res["energy"][i].items()))
            print(f"  {name}: batarya {capacity[i]}, kalan {flight.drones[i].battery} | {parts}")
            print(f"     kendi bölgesinde kendi taradığı {(n[i][own] > 0).sum()} / {own.sum()} hücre, "
                  f"diğer bölgede {(n[i][~own] > 0).sum()}")
        print(f"  bölgesinde kimsenin taramadığı: A {(~seen & (zones == 0)).sum()}, B {(~seen & (zones == 1)).sum()}"
              f" | iki drone'un da taradığı: {((n[0] > 0) & (n[1] > 0)).sum()}")

        ax.imshow(np.where(seen, 0.0, 0.35), cmap="Greys", vmin=0, vmax=1)
        for i, color in enumerate(("tab:blue", "tab:orange")):
            ys, xs = np.array(res["paths"][i]).T
            ax.plot(xs, ys, color=color, lw=1, label=f"drone {'AB'[i]}")
            ax.plot(*flight.drones[i].base[::-1], "s", color=color, ms=8, mec="k")
        insp = [(s.x, s.y) for s in res["shots"] if s.mode == INSPECTION]
        if insp:
            ax.plot(*zip(*insp), "r.", ms=7, label="Inspection")
        ax.axvline(fc.width / 2 - 0.5, color="k", ls="--", lw=1)
        ax.set_title(f"{title} (gri: taranmadı, kare: üs)")
        ax.legend(loc="lower right")
    fig.tight_layout()
    out = Path(args.out or f"outputs/flight_{Path(args.config).stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    print(f"\nPNG: {out}")


if __name__ == "__main__":
    main()
