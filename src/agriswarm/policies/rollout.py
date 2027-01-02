"""Öğrenme verisi (T11): actor'ların uçtuğu tam bir uçuşun kaydı.

Kayıt hep iki drone da inince biter; bu yüzden ayrıca ``done`` tutulmaz ve uçuşlar karışmaz (D-059).
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv
from agriswarm.policies.networks import Actor, Critic, actor_input, critic_input, masked_policy


@dataclass(frozen=True)
class FlightData:
    """T adımlık bir uçuş. İkinci boyut drone'dur: 0 A, 1 B. Ödül ve değer ortaktır."""

    states: torch.Tensor  # (T, critic girdisi); ilk iki parçası A'nın ve B'nin gözlemi
    masks: torch.Tensor  # (T, 2, 8) bool: o anda açık uçuş eylemleri
    actions: torch.Tensor  # (T, 2)
    log_probs: torch.Tensor  # (T, 2): seçilen eylemin, seçildiği andaki log-olasılığı
    rewards: torch.Tensor  # (T,)
    values: torch.Tensor  # (T,): critic'in o andaki çıktısı
    obs_size: int

    def obs(self, drone: int) -> torch.Tensor:
        """(T, actor girdisi). Kopya değildir: gözlemler ``states`` içinde bir kez tutulur."""
        return self.states[:, drone * self.obs_size : (drone + 1) * self.obs_size]

    @property
    def choice(self) -> torch.Tensor:
        """(T, 2) bool: birden çok eylem açık mıydı? Yalnız bu adımlar actor'ı eğitir (D-026)."""
        return self.masks.sum(-1) > 1


@torch.no_grad()
def record_flight(env: AgriSwarmEnv, obs: dict, actors: Sequence[Actor], critic: Critic, callers: Sequence | None = None) -> FlightData:
    """``env.reset``'in gözlemlerinden başlayıp uçuşu bitir. Eylemler ``torch``'un seed'iyle örneklenir.

    Çağrı öğrenilmez: ``callers`` verilirse drone başına bir politikanın ``wants_call`` kuralı
    karar verir (``baselines.fly`` ile aynı), verilmezse çağrı yapılmaz.
    """
    if env.flight.t != 0:
        raise ValueError("kayıt uçuşun başından başlamalı")
    drones, views = env.flight.drones, env.info.views
    for p, v, d in zip(callers or (), views, drones):
        p.start(v, d)
    rows = []
    while env.agents:
        state = critic_input(env.state())
        masks = torch.from_numpy(np.stack([obs[a]["action_mask"][0] for a in AGENTS])).bool()
        actions, log_probs, acts = [], [], {}
        for i, a in enumerate(AGENTS):
            pi = masked_policy(actors[i](actor_input(obs[a])), masks[i])  # actor yalnız kendi gözlemini görür
            move = pi.sample()
            actions.append(move)
            log_probs.append(pi.log_prob(move))
            cell = env.call_candidate(i) if callers and obs[a]["action_mask"][1][1] else None
            call = cell is not None and callers[i].wants_call(views[i], drones[i], (cell.id.y, cell.id.x))
            acts[a] = np.array([int(move), int(call)])
        obs, reward, *_ = env.step(acts)
        if reward[AGENTS[0]] != reward[AGENTS[1]]:
            raise ValueError("tek critic ortak ödül ister (reward.shared: true)")
        rows.append((state, masks, torch.stack(actions), torch.stack(log_probs), torch.tensor(reward[AGENTS[0]], dtype=torch.float32)))
    states, *rest = (torch.stack(c) for c in zip(*rows))
    return FlightData(states, *rest, critic(states), len(actor_input(obs[AGENTS[0]])))
