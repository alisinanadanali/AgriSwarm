"""T11: uçuş kaydı."""

from pathlib import Path

import numpy as np
import pytest
import torch

from agriswarm.config import load_config
from agriswarm.env.drone import Action
from agriswarm.env.observation import VECTOR_FIELDS
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv
from agriswarm.policies.baselines import make_policies
from agriswarm.policies.networks import Actor, Critic, actor_input, masked_policy
from agriswarm.policies.rollout import record_flight

RAW = load_config(Path(__file__).resolve().parents[1] / "configs/debug.yaml")
OBS, STATE = 1228, 3417


def record(seed=1, calls=False, raw=RAW):
    torch.manual_seed(seed)
    env, nets = AgriSwarmEnv(raw), ((Actor(OBS), Actor(OBS)), Critic(STATE))
    seen, step = [], env.step
    first, _ = env.reset(seed=seed)

    def spy(acts):  # ortamın gördüğü eylem ve döndürdüğü her şey
        out = step(acts)
        seen.append((acts, out[0], out[1][AGENTS[0]], env.last_step))
        return out

    env.step = spy
    data = record_flight(env, first, *nets, make_policies("value", env) if calls else None)
    return data, nets, [first] + [s[1] for s in seen[:-1]], seen


def test_shapes():
    d, *_ = record()
    n = len(d.rewards)
    assert d.states.shape == (n, STATE) and d.masks.shape == (n, 2, 8)
    assert d.actions.shape == d.log_probs.shape == d.choice.shape == (n, 2) and d.values.shape == (n,)
    assert not any(x.requires_grad for x in (d.states, d.log_probs, d.values))
    assert all(torch.isfinite(x).all() for x in (d.states, d.log_probs, d.values, d.rewards))


def test_every_row_holds_what_was_seen_done_and_earned():
    d, _, obs, seen = record()
    assert len(obs) == len(seen) == len(d.rewards)
    for t, (o, (acts, _, reward, _)) in enumerate(zip(obs, seen)):
        assert d.rewards[t] == np.float32(reward)
        for i, a in enumerate(AGENTS):
            assert torch.equal(d.obs(i)[t], actor_input(o[a]))
            assert d.masks[t, i].tolist() == o[a]["action_mask"][0].astype(bool).tolist()
            assert d.actions[t, i] == acts[a][0]


def test_networks_reproduce_the_stored_numbers():
    """PPO'nun olasılık oranı, ağ değişmeden önce 1 olmalıdır."""
    d, (actors, critic), *_ = record()
    with torch.no_grad():
        for i, actor in enumerate(actors):
            again = masked_policy(actor(d.obs(i)), d.masks[:, i]).log_prob(d.actions[:, i])
            torch.testing.assert_close(again, d.log_probs[:, i], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(critic(d.states), d.values)


def test_steps_without_a_choice_are_marked():
    for seed in range(1, 20):
        d, _, _, seen = record(seed)
        landed = torch.tensor([[a is None for a in s[3].actions] for s in seen])
        if landed.any():
            break
    assert landed.any() and not d.choice[landed].any()
    assert (d.actions[landed] == Action.RETURN).all()
    assert (d.log_probs[~d.choice] == 0).all()
    assert d.choice.any(0).all()


def test_same_seed_same_flight():
    a, b, c = record(3)[0], record(3)[0], record(4)[0]
    assert torch.equal(a.states, b.states) and torch.equal(a.actions, b.actions)
    assert torch.equal(a.states[0], c.states[0])  # ölçüm yokken bütün tarlalar aynı görünür
    assert not torch.equal(a.states[-1], c.states[-1])


def test_calls_are_automatic_and_reach_only_the_other_drone():
    k = OBS - len(VECTOR_FIELDS) + VECTOR_FIELDS.index("call")
    for seed in range(1, 60):
        d, _, _, seen = record(seed, calls=True)
        sent = [t for t, s in enumerate(seen) if s[0][AGENTS[0]][1]]
        if sent and sent[0] + 1 < len(seen):
            break
    assert sent and not any(s[0][AGENTS[1]][1] for s in seen)  # A inceleyemez; B onu çağırmaz
    assert d.obs(1)[sent[0], k] == 0 and d.obs(1)[sent[0] + 1, k] == 1
    assert (d.obs(0)[:, k] == 0).all()
    assert not any(s[0][a][1] for s in record(seed)[3] for a in AGENTS)  # kural verilmezse çağrı yok


def test_rejects_a_started_flight_and_separate_rewards():
    env = AgriSwarmEnv(RAW)
    obs, _ = env.reset(seed=1)
    obs, *_ = env.step({a: np.array([np.flatnonzero(o["action_mask"][0])[0], 0]) for a, o in obs.items()})
    with pytest.raises(ValueError, match="başından"):
        record_flight(env, obs, (Actor(OBS), Actor(OBS)), Critic(STATE))
    with pytest.raises(ValueError, match="ortak"):
        record(raw={**RAW, "reward": {**RAW["reward"], "shared": False}})
