"""Actor ve critic ağları (T10).

Actor yalnız bir drone'un kendi gözlemini okur ve uçuşta kullanılır. Critic merkezi state'i okur,
yalnız eğitimde vardır. İkisi de gizli haritayı görmez.
"""

from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from agriswarm.env.drone import Action
from agriswarm.env.observation import CentralState

OBS_PARTS = ("window", "coarse", "vector")  # action_mask girdi değildir; olasılıklara uygulanır
HIDDEN = 128  # iki gizli katmanın genişliği


def actor_input(obs: Mapping[str, np.ndarray]) -> torch.Tensor:
    """Bir drone'un gözlemi, tek satırda. Boyut tarla ölçüsünden bağımsızdır."""
    return torch.from_numpy(np.concatenate([obs[k].ravel() for k in OBS_PARTS]))


def critic_input(state: CentralState) -> torch.Tensor:
    """Merkezi state, tek satırda: A'nın gözlemi, B'nin gözlemi, tam harita, zaman.

    Tam harita kullanıldığından boyut tarla ölçüsüne bağlıdır.
    """
    actors = [actor_input(a._asdict()) for a in state.actors]
    return torch.cat([*actors, torch.from_numpy(state.maps.ravel()), torch.tensor([state.time], dtype=torch.float32)])


def _mlp(inputs: int, outputs: int, last_gain: float) -> nn.Sequential:
    """İki gizli katmanlı MLP. Küçük ``last_gain``, eğitimsiz ağın çıktılarını sıfıra yakın tutar."""
    layers = [nn.Linear(inputs, HIDDEN), nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, outputs)]
    for layer, gain in zip(layers, (2**0.5, 2**0.5, last_gain)):
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)
    return nn.Sequential(layers[0], nn.Tanh(), layers[1], nn.Tanh(), layers[2])


class Actor(nn.Module):
    """Bir drone'un karar ağı: (..., girdi) -> (..., 8) uçuş eylemi puanı (logit).

    A ve B'nin ağları ayrıdır; her drone için bir ``Actor`` kurulur. Çağrı öğrenilmez (T13).
    """

    def __init__(self, inputs: int):
        super().__init__()
        self.net = _mlp(inputs, len(Action), last_gain=0.01)  # başta hiçbir eylemi kayırmaz

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def masked_policy(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
    """Logitlerden eylem olasılıkları; maskesi 0 olan eylemin olasılığı tam sıfırdır.

    Tek seçenek kaldıysa (inmiş drone) log-olasılık ve entropi 0'dır, actor'a gradient gitmez (D-026).
    """
    return Categorical(logits=logits.masked_fill(~mask.bool(), -torch.inf))


class Critic(nn.Module):
    """Merkezi state'in değeri: (..., girdi) -> (...), buradan uçuş sonuna beklenen ortak getiri.

    Ödül ortak olduğundan iki drone için tek critic vardır. Girdi tam haritayı içerir; bu yüzden
    bir critic yalnız kurulduğu tarla ölçüsünde çalışır. Uçuşta kullanılmaz.
    """

    def __init__(self, inputs: int):
        super().__init__()
        self.net = _mlp(inputs, 1, last_gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
