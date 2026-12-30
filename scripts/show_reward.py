"""T06 inceleme çıktısı: S1-S3 yardım örnekleri ve temel uçuşların ödül bileşenleri.

Gerçek hata gizli etiketi kullanır; politika bunu görmez.

Kullanım:
    python scripts/show_reward.py --config configs/experiment.yaml --seed 100000 --flights 4
"""

import argparse
from dataclasses import replace

from agriswarm.config import load_config
from agriswarm.env.drone import Action, follow, home_tasks
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv
from agriswarm.env.reward import ERROR_COST, SIGNALS, RewardConfig, cost_map, rewards, team_value, zone_sums
from agriswarm.env.sensor import SURVEY


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=100000)
    p.add_argument("--flights", type=int, default=4)
    args = p.parse_args()
    raw = load_config(args.config)
    cfg = RewardConfig.from_dict(raw["reward"])

    print("Yardım örnekleri (elle hesap: alpha = beta = 0,5, lambda = 1, B 1 birim fazla harcar)")
    print("      dG_A  dG_B   dU_A   dU_B    dW")
    unit = replace(cfg, alpha=0.5, beta=0.5, energy_weight=1.0, shared=False)
    for name, gain in (("S1", (8, -1)), ("S2", (6, -3)), ("S3", (2, -3))):
        u = rewards(gain, (0, 1), unit)
        print(f"  {name}  {gain[0]:>+4}  {gain[1]:>+4}  {u[0]:>+5.1f}  {u[1]:>+5.1f}  {team_value(gain, (0, 1), 1):>+4.0f}")

    env = AgriSwarmEnv(raw)
    event = lambda: abs(env._season.true_change) > cfg.delta  # noqa: E731
    costs = lambda: {s: cost_map(env.info.central, event(), replace(cfg, signal=s)) for s in SIGNALS}  # noqa: E731
    print("\nTemel uçuşlar, aynı tarla (gizli tür yalnız debug)")
    print("uçuş  tür          olay hücresi  sinyal       karar A  karar B  bilgi A  bilgi B     r_A      r_B")
    for f in range(args.flights):
        env.reset(seed=args.seed if f == 0 else None)
        start, plans = costs(), [home_tasks(*env.shape, i, env.sensor.footprint[SURVEY]) for i in (0, 1)]
        energy, total = [0, 0], [0.0, 0.0]
        while env.agents:
            actions = {}
            for i, name in enumerate(AGENTS):
                a = follow(env.flight, i, plans[i])
                if a == Action.SURVEY:
                    plans[i].pop(0)
                actions[name] = (Action.RETURN if a is None else a, 0)
            _, r, *_ = env.step(actions)
            energy = [e + d for e, d in zip(energy, env.last_step.energy)]
            total = [t + r[n] for t, n in zip(total, AGENTS)]
        end = costs()
        for s in SIGNALS:
            g = zone_sums(start[s] - end[s], env.info.zones)
            u = rewards(g.sum(0) - env.last_step.penalty, energy, replace(cfg, signal=s))
            head = f"{env._season.flight + 1:>4}  {env._season.kind:<11}  {event().sum():>12}" if s == ERROR_COST else " " * 31
            print(f"{head}  {s:<10}  {g[0, 0]:>+7.1f}  {g[0, 1]:>+7.1f}  {g[1, 0]:>+7.1f}  {g[1, 1]:>+7.1f}  {u[0]:>+7.1f}  {u[1]:>+7.1f}")
        print(f"      adım adım toplanan ödül: A {total[0]:+.1f}, B {total[1]:+.1f}; enerji {energy[0]}, {energy[1]}")


if __name__ == "__main__":
    main()
