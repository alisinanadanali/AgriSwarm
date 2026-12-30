"""T09 inceleme çıktısı: A'nın çağrılarına B'nin (beklenen değer politikası) verdiği cevapların hesabı.

Sırayla tarlaları uçar; bir kabul ve bir ret bulunca durur. Karar yalnız drone'un kendi bilgisine
dayanır; "gerçek olay" sütunu sonradan, gizli gerçekten eklenir.

Kullanım:
    python scripts/show_answers.py --config configs/debug.yaml --seed 0 --fields 60
"""

import argparse

import numpy as np

from agriswarm.config import load_config
from agriswarm.env.parallel_env import AgriSwarmEnv
from agriswarm.policies.baselines import fly, make_policies


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fields", type=int, default=60)
    args = p.parse_args()
    env = AgriSwarmEnv(load_config(args.config))
    c, wanted = env.drone, {True, False}
    for seed in range(args.seed, args.seed + args.fields):
        env.reset(seed=seed)
        crew = make_policies("value", env)
        fly(env, crew)
        event = np.abs(env._season.true_change) > env.reward.delta
        for i, policy in enumerate(crew):
            for a in policy.answers:
                if a.go not in wanted or not a.cells:
                    continue
                wanted.discard(a.go)
                n, k = len(a.cells), policy.price
                print(f"\nseed {seed}, t={a.t}: {'BA'[i]} çağırdı, {'AB'[i]} {'GİDER' if a.go else 'GİTMEZ'}; hedef {a.event}")
                print(f"  1 enerjinin taramadaki karşılığı          {k:6.2f} puan")
                print(f"  incelenmeye değen hücre                   {n:6d}  (gerçek olay: {sum(bool(event[h]) for h in a.cells)})")
                print(f"  beklenen kazanç                           {a.value:+6.1f}")
                print(f"  incelemelerin bedeli: {n} x ({c.inspection} + {c.move}) x {k:.2f}  {-a.work:+8.1f}")
                print(f"  gidiş-dönüş yolu:     2 x {a.distance} x {k:.2f}        {-a.travel:+8.1f}")
                print(f"  net                                       {a.value - a.work - a.travel:+6.1f}")
        if not wanted:
            return
    print(f"\n{args.fields} tarlada bulunamadı: {', '.join('kabul' if w else 'ret' for w in wanted)}")


if __name__ == "__main__":
    main()
