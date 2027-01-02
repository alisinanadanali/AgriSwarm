"""PPO ile öğrenme (T11): kaydedilmiş uçuşlardan bir güncelleme.

    1. critic'in çıktısı gerçek ödül birimine çevrilir, uçuş başına GAE hesaplanır
    2. A ve B'nin actor'ları ayrı ayrı, yalnız kendi gözlemleri ve seçenekli adımlarıyla güncellenir
    3. critic, merkezi durumdan ölçekli hedefi tahmin etmeyi öğrenir
Avantaj ortaktır; merkezi bilgi actor'a yalnız bu sayı üzerinden ulaşır. Uçuş döngüsü T12'dedir.
"""

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from agriswarm.policies.networks import Actor, Critic, masked_policy
from agriswarm.policies.rollout import FlightData

SCALE_MEMORY = 0.9  # hedef ölçeğinde eski güncellemelerin payı; yaklaşık son 10 güncelleme


@dataclass(frozen=True)
class PPOConfig:
    gamma: float
    lam: float
    flights: int  # bir güncellemede kullanılan tam uçuş
    clip: float
    entropy: float
    learning_rate: float
    epochs: int
    minibatches: int
    max_grad_norm: float

    @classmethod
    def from_dict(cls, d: dict) -> "PPOConfig":
        cfg = cls(d["gamma"], d["lambda"], *(d[k] for k in (
            "flights", "clip", "entropy", "learning_rate", "epochs", "minibatches", "max_grad_norm")))  # fmt: skip
        if any(type(v) is not int or v < 1 for v in (cfg.flights, cfg.epochs, cfg.minibatches)):
            raise ValueError("flights, epochs ve minibatches pozitif tamsayı olmalı")
        if not (0 <= cfg.gamma <= 1 and 0 <= cfg.lam <= 1 and 0 < cfg.clip < 1 and cfg.entropy >= 0):
            raise ValueError("gamma ve lambda [0, 1], clip (0, 1) içinde, entropy negatif olmamalı")
        if not (cfg.learning_rate > 0 and cfg.max_grad_norm > 0):
            raise ValueError("learning_rate ve max_grad_norm pozitif olmalı")
        return cfg


def gae(
    rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float, last_value: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tek bir uçuşun (T,) avantajları ve critic hedefleri (avantaj + değer).

    Ödül ortak olduğundan sonuç iki drone için de aynıdır. ``values`` ödülün birimindedir; ölçekli
    critic çıktısı önce geri çevrilir. ``last_value`` son adımdan sonraki değerdir: uçuş gerçekten
    bittiyse 0, yarıda kesildiyse critic'in kesildiği andaki tahmini.
    """
    if rewards.ndim != 1 or rewards.shape != values.shape:
        raise ValueError("rewards ve values aynı uzunlukta tek boyutlu olmalı")
    adv = torch.zeros_like(values)
    next_value, next_adv = last_value, 0.0
    for t in reversed(range(len(rewards))):
        surprise = rewards[t] + gamma * next_value - values[t]  # critic bu adımda ne kadar yanıldı?
        adv[t] = next_adv = surprise + gamma * lam * next_adv
        next_value = values[t]
    return adv, adv + values


class TargetScale:
    """Critic hedeflerinin hareketli ortalaması ve standart sapması (D-060)."""

    def __init__(self):
        self.weight = self.first = self.second = 0.0  # birinci ve ikinci momentin ağırlıklı toplamı

    def update(self, targets: torch.Tensor) -> None:
        x, keep = targets.double(), SCALE_MEMORY
        self.weight = keep * self.weight + (1 - keep)
        self.first = keep * self.first + (1 - keep) * x.mean().item()
        self.second = keep * self.second + (1 - keep) * (x**2).mean().item()

    @property
    def mean(self) -> float:
        return self.first / self.weight if self.weight else 0.0

    @property
    def std(self) -> float:
        return max(self.second / self.weight - self.mean**2, 1e-8) ** 0.5 if self.weight else 1.0

    def scaled(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def real(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean


def policy_loss(log_prob: torch.Tensor, old_log_prob: torch.Tensor, adv: torch.Tensor, clip: float) -> torch.Tensor:
    """Clipped objective'in eksisi. Oran, avantajın istediği yönde sınırı aşınca gradient kesilir."""
    ratio = (log_prob - old_log_prob).exp()
    return -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()


def _rows(parts: Sequence[torch.Tensor], index: torch.Tensor) -> torch.Tensor:
    """``torch.cat(parts)[index]``; bütün uçuşları belleğe ikinci kez kopyalamadan. ``index`` sıralı olmalı."""
    out, start = [], 0
    for p in parts:
        out.append(p[index[(index >= start) & (index < start + len(p))] - start])
        start += len(p)
    return torch.cat(out)


class Learner:
    """Ağlar, her birinin kendi Adam'ı ve hedef ölçeği."""

    def __init__(self, actors: Sequence[Actor], critic: Critic, cfg: PPOConfig):
        self.actors, self.critic, self.cfg, self.scale = tuple(actors), critic, cfg, TargetScale()
        self.optimizers = [torch.optim.Adam(n.parameters(), lr=cfg.learning_rate) for n in (*self.actors, critic)]

    def update(self, flights: Sequence[FlightData]) -> dict[str, float]:
        """Ağları yerinde günceller; son turun ortalama ölçülerini döndürür.

        Uçuşlar bu ağlarla, son güncellemeden sonra kaydedilmiş olmalıdır.
        """
        c = self.cfg
        pairs = [gae(f.rewards, self.scale.real(f.values), c.gamma, c.lam) for f in flights]
        adv, target = (torch.cat(x) for x in zip(*pairs))
        self.scale.update(target)
        stats = {}
        for i, name in enumerate("AB"):
            stats |= {f"{k}_{name}": v for k, v in self._train_actor(i, flights, adv).items()}
        return stats | self._train_critic(flights, self.scale.scaled(target))

    def _train_actor(self, i: int, flights: Sequence[FlightData], adv: torch.Tensor) -> dict[str, float]:
        c, obs = self.cfg, [f.obs(i) for f in flights]
        masks, actions, old = (torch.cat([getattr(f, k)[:, i] for f in flights]) for k in ("masks", "actions", "log_probs"))
        steps = torch.cat([f.choice[:, i] for f in flights]).nonzero().squeeze(-1)  # seçeneksiz adım yok (D-026)
        if len(steps) < 2:
            return {}
        # Avantajın ölçeği tarladan tarlaya değişir; yalnız eğitilen adımlar üzerinden normalize edilir
        adv = (adv - adv[steps].mean()) / (adv[steps].std() + 1e-8)

        def loss(k):
            pi = masked_policy(self.actors[i](_rows(obs, k)), masks[k])
            log_prob, entropy = pi.log_prob(actions[k]), pi.entropy().mean()
            change = (log_prob - old[k]).detach()
            return policy_loss(log_prob, old[k], adv[k], c.clip) - c.entropy * entropy, {
                "entropy": entropy.item(),
                "kl": (change.exp() - 1 - change).mean().item(),  # politika ne kadar değişti
                "clipped": ((change.exp() - 1).abs() > c.clip).float().mean().item(),
            }

        return self._descend(self.actors[i], self.optimizers[i], steps, loss)

    def _train_critic(self, flights: Sequence[FlightData], target: torch.Tensor) -> dict[str, float]:
        states = [f.states for f in flights]

        def loss(k):
            error = ((self.critic(_rows(states, k)) - target[k]) ** 2).mean()
            return error, {"value_loss": error.item()}

        return self._descend(self.critic, self.optimizers[-1], torch.arange(len(target)), loss)

    def _descend(self, net: nn.Module, optimizer: torch.optim.Optimizer, steps: torch.Tensor, loss) -> dict[str, float]:
        """Adımları her turda yeniden karıştırıp parça parça öğren."""
        for _ in range(self.cfg.epochs):
            seen = []
            for part in steps[torch.randperm(len(steps))].chunk(self.cfg.minibatches):
                value, info = loss(part.sort().values)
                optimizer.zero_grad()
                value.backward()
                nn.utils.clip_grad_norm_(net.parameters(), self.cfg.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                seen.append(info)
        return {k: sum(s[k] for s in seen) / len(seen) for k in seen[0]}
