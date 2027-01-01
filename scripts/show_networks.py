"""T10 inceleme çıktısı: EĞİTİLMEMİŞ ağların şeması, bir karar anı ve tam bir uçuş.

Uçuşu yalnız iki actor yapar; critic'in değeri sadece gösterilir. Son tablo, eğitimsiz actor'ların
açık eylemlerden eşit olasılıkla seçen politikaya benzediğini gösterir. Öğrenme yoktur.

Kullanım:
    python scripts/show_networks.py --config configs/experiment.yaml --seed 110001 --step 100
"""

import argparse

import numpy as np
import torch

from agriswarm.config import load_config
from agriswarm.env.drone import Action
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv
from agriswarm.policies.baselines import fly, make_policies
from agriswarm.policies.networks import Actor, Critic, actor_input, critic_input, masked_policy


def size(net: torch.nn.Module) -> str:
    return f"{sum(p.numel() for p in net.parameters()):,}"


def summary(name: str, env: AgriSwarmEnv, steps: list, total: float) -> None:
    taken = [a for s in steps for a in s.actions if a is not None]
    share = " ".join(f"{a.name} %{100 * taken.count(a) / len(taken):.0f}" for a in Action)
    print(f"  {name:<18} ödül {total:8.1f}  taranan %{100 * env.info.central.covered.mean():.1f}  {share}")


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=110001)
    p.add_argument("--step", type=int, default=100, help="gösterilecek karar adımı")
    args = p.parse_args()
    torch.manual_seed(0)
    env = AgriSwarmEnv(load_config(args.config))
    obs, _ = env.reset(seed=args.seed)
    n_actor, n_critic = len(actor_input(obs[AGENTS[0]])), len(critic_input(env.state()))
    actors, critic = {a: Actor(n_actor) for a in AGENTS}, Critic(n_critic)
    print(f"actor (A ve B ayrı)  {n_actor} -> 128 -> 128 -> {len(Action)}   {size(actors[AGENTS[0]])} parametre, her biri")
    print(f"critic (tek, eğitim) {n_critic} -> 128 -> 128 -> 1   {size(critic)} parametre")

    steps, total = [], 0.0
    while env.agents:
        acts, t = {}, env.flight.t
        if t == args.step:
            print(f"\nadım {t}: critic'in değeri {critic(critic_input(env.state())):.3f}")
        for a, o in obs.items():
            mask = torch.from_numpy(o["action_mask"][0])
            logits = actors[a](actor_input(o))
            pi = masked_policy(logits, mask)
            move = Action(int(pi.sample()))
            acts[a] = np.array([move, 0])
            if t == args.step:
                print(f"{a}: seçilen {move.name}, entropi {pi.entropy():.3f} (eşit olasılıkta {np.log(int(mask.sum())):.3f})")
                for k in Action:
                    print(f"    {k.name:<8} logit {logits[k]:8.4f}  maske {mask[k]}  olasılık %{100 * pi.probs[k]:5.2f}")
        obs, reward, *_ = env.step(acts)
        steps.append(env.last_step)
        total += reward[AGENTS[0]]

    print("\naynı tarlada tam uçuş:")
    summary("eğitimsiz actor", env, steps, total)
    for name in ("random", "strip"):
        env.reset(seed=args.seed)
        steps, totals = fly(env, make_policies(name, env))
        summary(name, env, steps, totals[0])


if __name__ == "__main__":
    main()
