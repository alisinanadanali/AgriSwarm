"""T07 inceleme çıktısı: üç baseline aynı tarlalarda, aynı batarya ile.

Her politika kendi uçuş dizisini yaşar: aynı tarla, aynı gizli gelişim, kendi eksikleri.
Kaçırılan olay ve yanlış alarm gizli gerçekle ölçülür; politikalar bunu görmez. Öğrenme yoktur.

Kullanım:
    python scripts/compare_baselines.py --config configs/experiment.yaml --fields 4 --flights 2
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agriswarm.config import load_config
from agriswarm.env.parallel_env import AgriSwarmEnv
from agriswarm.env.reward import alarms
from agriswarm.policies.baselines import POLICIES, fly, make_policies

COLUMNS = ("adım", "taranan %", "eksik hücre", "enerji", "karar", "bilgi", "ceza", "ödül", "olay", "kaçan", "yanlış alarm")


def run(job):
    path, policy, seed, flights = job
    env = AgriSwarmEnv(load_config(path))
    rows, scans = [], None
    policies = make_policies(policy, env, seed)
    for f in range(flights):
        env.reset(seed=seed if f == 0 else None)
        steps, total = fly(env, policies)
        b, cfg = env.info.central, env.reward
        event = np.abs(env._season.true_change) > cfg.delta
        alarm = alarms(b.prob_change_beyond(cfg.delta), cfg)
        s = lambda k: float(np.sum([getattr(r, k) for r in steps]))  # noqa: E731
        rows.append((len(steps), 100 * b.covered.mean(), (~b.covered).sum(), s("energy"), s("gain"), s("info_gain"), s("penalty"),
                     total[0], event.sum(), (event & ~alarm).sum(), (alarm & ~event).sum()))  # fmt: skip
        if f == 0:
            scans = b.covered.copy()
    return policy, seed, rows, scans


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=100000)
    p.add_argument("--fields", type=int, default=4)
    p.add_argument("--flights", type=int, default=2)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    jobs = [(args.config, q, args.seed + k, args.flights) for q in POLICIES for k in range(args.fields)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, jobs))
    print(f"{args.fields} tarla x {args.flights} uçuş, uçuş başına ortalama")
    print(f"{'politika':<10}" + "".join(f"{c:>13}" for c in COLUMNS))
    for q in POLICIES:
        mean = np.mean([r for name, _, rows, _ in results if name == q for r in rows], axis=0)
        print(f"{q:<10}" + "".join(f"{v:>13.1f}" for v in mean))

    fig, axes = plt.subplots(1, len(POLICIES), figsize=(5 * len(POLICIES), 4))
    for ax, q in zip(axes, POLICIES):
        scans = next(s for name, seed, _, s in results if name == q and seed == args.seed)
        ax.imshow(scans, cmap="Greens", vmin=0, vmax=1.5)
        ax.axvline(scans.shape[1] / 2 - 0.5, color="k", ls="--", lw=0.8)
        ax.set_title(f"{q}: ilk uçuşta taranan yer")
    fig.tight_layout()
    out = Path(args.out or f"outputs/baselines_{Path(args.config).stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    print(f"PNG: {out}")


if __name__ == "__main__":
    main()
