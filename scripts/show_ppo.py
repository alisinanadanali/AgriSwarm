"""T11 inceleme çıktısı: birkaç uçuş kaydı ve TEK bir PPO güncellemesi.

Tensor akışını, seçilmiş birkaç kararın avantajını ve olasılığının nasıl değiştiğini gösterir.
Tek güncelleme öğrenme kanıtı değildir; eğitim döngüsü T12'dedir.

Kullanım:
    python scripts/show_ppo.py --config configs/debug.yaml --seed 120000
"""

import argparse
import time

import torch

from agriswarm.config import load_config
from agriswarm.env.drone import Action
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv
from agriswarm.policies.baselines import make_policies
from agriswarm.policies.networks import Actor, Critic, actor_input, critic_input, masked_policy
from agriswarm.policies.ppo import Learner, PPOConfig, gae
from agriswarm.policies.rollout import record_flight


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=120000)
    p.add_argument("--flights", type=int, default=None, help="varsayılan: config'teki sayı")
    args = p.parse_args()
    torch.manual_seed(0)
    raw = load_config(args.config)
    env, cfg = AgriSwarmEnv(raw), PPOConfig.from_dict(raw["ppo"])
    obs, _ = env.reset(seed=args.seed)
    n_actor, n_critic = len(actor_input(obs[AGENTS[0]])), len(critic_input(env.state()))
    ln = Learner((Actor(n_actor), Actor(n_actor)), Critic(n_critic), cfg)

    start, flights = time.perf_counter(), []
    for k in range(args.flights or cfg.flights):
        obs, _ = env.reset(seed=args.seed + k)
        flights.append(record_flight(env, obs, ln.actors, ln.critic, make_policies("value", env)))
    flown = time.perf_counter()
    steps, choice = sum(len(f.rewards) for f in flights), torch.cat([f.choice for f in flights])
    print(f"{len(flights)} uçuş, {steps} adım, {flown - start:.1f} sn")
    print(f"critic: ({steps}, {n_critic}) -> ({steps},)   actor A: ({choice[:, 0].sum()}, {n_actor}) -> (.., 8)   "
          f"actor B: ({choice[:, 1].sum()}, {n_actor}) -> (.., 8)")  # fmt: skip

    f = flights[0]
    adv, target = gae(f.rewards, f.values, cfg.gamma, cfg.lam)
    stats = ln.update(flights)
    print(f"güncelleme {time.perf_counter() - flown:.1f} sn; hedef ölçeği: ortalama {ln.scale.mean:.1f}, sapma {ln.scale.std:.1f}")
    print("son tur: " + "  ".join(f"{k} {v:.4f}" for k, v in stats.items()))

    print("\nilk uçuşta A'nın en iyi ve en kötü üç kararı:")
    with torch.no_grad():
        new = masked_policy(ln.actors[0](f.obs(0)), f.masks[:, 0]).log_prob(f.actions[:, 0])
    order = [t for t in adv.argsort(descending=True).tolist() if f.choice[t, 0]]
    for t in order[:3] + order[-3:]:
        before, after = f.log_probs[t, 0].exp(), new[t].exp()
        print(f"  adım {t:>4} {Action(int(f.actions[t, 0])).name:<7} avantaj {adv[t]:8.2f}  olasılık {before:.3f} -> {after:.3f}"
              f"  oran {after / before:.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
