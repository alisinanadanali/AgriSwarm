"""T05 inceleme çıktısı: iki drone ile kısa, okunabilir terminal rollout.

İki drone temel uçuşu izler. A, çağrı seçeneği ilk açıldığında bir kez çağırır; bu yalnız
gösterimdir, politika değildir. Ödül geçicidir (T06'da değişecek).

Kullanım:
    python scripts/rollout.py --config configs/debug.yaml --seed 1 --steps 10
"""

import argparse

from agriswarm.config import load_config
from agriswarm.env.drone import SHOT_ACTION, Action, follow, home_tasks
from agriswarm.env.observation import VECTOR_FIELDS
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv
from agriswarm.env.sensor import SURVEY


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=10)
    args = p.parse_args()

    env = AgriSwarmEnv(load_config(args.config))
    obs, _ = env.reset(seed=args.seed)
    plans = [home_tasks(*env.shape, i, env.sensor.footprint[SURVEY]) for i in (0, 1)]
    called, call_seen = False, VECTOR_FIELDS.index("call")
    print(" t  drone    eylem    konum     batarya  bildiği taranmış  çağrı             geçici ödül")
    for _ in range(args.steps):
        if not env.agents:
            break
        t, actions = env.flight.t, {}
        for i, name in enumerate(AGENTS):
            a = follow(env.flight, i, plans[i])
            if a in SHOT_ACTION.values():
                plans[i].pop(0)
            send = i == 0 and not called and bool(obs[name]["action_mask"][1][1])
            called |= send
            actions[name] = (Action.RETURN if a is None else a, int(send))
        obs, reward, *_ = env.step(actions)
        for i, name in enumerate(AGENTS):
            d, call = env.flight.drones[i], env.last_step.calls[i]
            if call is not None:
                note = f"gönderdi ({call.event.y}, {call.event.x})"
            else:
                note = "etkin çağrı var" if obs[name]["vector"][call_seen] else "-"
            print(f"{t:>2}  {name}  {Action(actions[name][0]).name:<7}  {str(d.pos):<9} {d.battery:>7}  "
                  f"{env.info.views[i].scanned.sum():>16}  {note:<17} {reward[name]:.4f}")  # fmt: skip
    print(f"\nadım {env.flight.t}, merkezde taranmış {env.info.central.covered.sum()} hücre, "
          f"episode {'sürüyor' if env.agents else 'bitti'}")  # fmt: skip


if __name__ == "__main__":
    main()
