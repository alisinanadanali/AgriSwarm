"""T11: GAE ve PPO."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from agriswarm.config import load_config
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv
from agriswarm.policies.networks import Actor, Critic, masked_policy
from agriswarm.policies.ppo import Learner, PPOConfig, TargetScale, _rows, gae, policy_loss
from agriswarm.policies.rollout import FlightData, record_flight

ROOT = Path(__file__).resolve().parents[1]
R, V = torch.tensor([1.0, 2.0, -4.0]), torch.tensor([2.0, 3.0, 1.0])


def close(x, y):
    torch.testing.assert_close(x, torch.tensor(y))


# --- GAE ---


def test_hand_computed_flight():
    # sürprizler: 1+3-2 = 2, 2+1-3 = 0, -4+0-1 = -5; geriye doğru yarısı taşınır
    adv, target = gae(R, V, gamma=1.0, lam=0.5)
    close(adv, [0.75, -2.5, -5.0])
    close(target, [2.75, 0.5, -4.0])


def test_gamma_discounts_the_next_value_and_the_next_advantage():
    # sürprizler: 1+1.5-2 = 0.5, 2+0.5-3 = -0.5, -5; taşıma 0.5 * 0.5
    close(gae(R, V, gamma=0.5, lam=0.5)[0], [0.0625, -1.75, -5.0])


def test_a_cut_flight_uses_the_critic_but_a_finished_one_does_not():
    close(gae(R, V, 1.0, 0.5, last_value=6.0)[0], [2.25, 0.5, 1.0])
    close(gae(R, V, 1.0, 0.5, last_value=0.0)[0], [0.75, -2.5, -5.0])


def test_lambda_ends():
    close(gae(R, V, 1.0, 0.0)[0], [2.0, 0.0, -5.0])  # yalnız bir adımlık sürpriz
    close(gae(R, V, 1.0, 1.0)[1], [-1.0, -2.0, -4.0])  # hedef, gerçekleşen kalan ödül


def test_a_perfect_critic_leaves_no_advantage():
    left = R.flip(0).cumsum(0).flip(0)
    close(gae(R, left, 1.0, 0.95)[0], [0.0, 0.0, 0.0])


def test_shapes_must_match():
    for r, v in ((R, V[:2]), (R[None], V[None])):
        with pytest.raises(ValueError):
            gae(r, v, 1.0, 0.95)


def test_reward_after_landing_still_reaches_earlier_steps():
    """Gerçek uçuş: biri inince ortak ödül sürer ve inenin eski adımlarının hedefinde kalır."""
    env, rng = AgriSwarmEnv(load_config(ROOT / "configs/debug.yaml")), np.random.default_rng(0)
    for seed in range(1, 20):
        obs, _ = env.reset(seed=seed)
        rewards, flying = [], []
        while env.agents:
            acts = {a: np.array([rng.choice(np.flatnonzero(o["action_mask"][0])), 0]) for a, o in obs.items()}
            obs, r, *_ = env.step(acts)
            assert r[AGENTS[0]] == r[AGENTS[1]]
            rewards.append(r[AGENTS[0]])
            flying.append([a is not None for a in env.last_step.actions])
        landed = ~np.array(flying).all(1)
        if landed.any():
            break
    assert landed.any()
    k = int(np.flatnonzero(landed)[0])
    after = sum(rewards[k:])
    assert after != 0
    rewards = torch.tensor(rewards, dtype=torch.float32)
    _, target = gae(rewards, torch.zeros(len(rewards)), 1.0, 1.0)
    torch.testing.assert_close(target[0], rewards[:k].sum() + after, atol=1e-3, rtol=1e-5)


# --- ayarlar ve hedef ölçeği ---

RAW = {n: load_config(ROOT / "configs" / f"{n}.yaml") for n in ("debug", "experiment")}
CFG = PPOConfig.from_dict(RAW["debug"]["ppo"])


def test_approved_settings():
    assert CFG == PPOConfig(1.0, 0.95, 16, 0.2, 0.01, 0.0005, 5, 4, 0.5)
    assert PPOConfig.from_dict(RAW["experiment"]["ppo"]) == PPOConfig(1.0, 0.95, 8, 0.2, 0.01, 0.0005, 5, 4, 0.5)


@pytest.mark.parametrize("bad", [{"gamma": 1.1}, {"lambda": -0.1}, {"clip": 0}, {"epochs": 0}, {"flights": 1.5}, {"learning_rate": 0}])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        PPOConfig.from_dict({**RAW["debug"]["ppo"], **bad})


def test_scale_follows_the_targets_and_is_reversible():
    s, x = TargetScale(), torch.tensor([100.0, 300.0, 500.0])
    assert torch.equal(s.real(x), x)  # ilk güncellemeden önce etkisizdir
    s.update(x)
    assert s.mean == pytest.approx(300) and s.std == pytest.approx(x.std(correction=0).item())
    torch.testing.assert_close(s.real(s.scaled(x)), x)
    for _ in range(100):
        s.update(x + 1000)  # politika gelişince hedef kayar; ölçek izler
    assert s.mean == pytest.approx(1300, abs=1)


# --- clipped objective ---


@pytest.mark.parametrize("new, adv, pushes", [
    (0.35, 1.0, False),  # oran 1,4: yeterince arttı
    (0.35, -1.0, True),  # yanlış yöne gitmiş, geri dönebilmeli
    (0.15, -1.0, False),  # oran 0,6: yeterince azaldı
    (0.15, 1.0, True),
    (0.27, 1.0, True),  # oran 1,08: sınırın içinde
])  # fmt: skip
def test_clip_stops_only_the_wanted_direction(new, adv, pushes):
    log_prob = torch.tensor([new]).log().requires_grad_()
    policy_loss(log_prob, torch.tensor([0.25]).log(), torch.tensor([adv]), 0.2).backward()
    assert (log_prob.grad.item() != 0) == pushes
    if pushes:
        assert np.sign(-log_prob.grad.item()) == np.sign(adv)  # avantajın yönünde iter


def test_hand_computed_loss():
    old, new = torch.tensor([0.25, 0.5]).log(), torch.tensor([0.35, 0.4]).log()
    # min(1,4*2, 1,2*2) = 2,4 ve min(0,8*-1, 0,8*-1) = -0,8; ortalamanın eksisi
    close(policy_loss(new, old, torch.tensor([2.0, -1.0]), 0.2), -0.8)


# --- güncelleme ---


def toy(actors, critic, n=64, size=6, options=(3, 3)):
    """Her adım aynı gözlem; A 0. eylemi seçince +1, öteki eylemlerde -1."""
    states, masks = torch.ones(n, 2 * size + 3), torch.zeros(n, 2, 8, dtype=torch.bool)
    for i, k in enumerate(options):
        masks[:, i, :k] = True
    with torch.no_grad():
        pis = [masked_policy(a(states[:, :size]), masks[:, i]) for i, a in enumerate(actors)]
        actions = torch.stack([p.sample() for p in pis], 1)
        logs = torch.stack([p.log_prob(actions[:, i]) for i, p in enumerate(pis)], 1)
        return FlightData(states, masks, actions, logs, 2.0 * (actions[:, 0] == 0) - 1, critic(states), size)


def learner(size=6, state=15, cfg=CFG):
    torch.manual_seed(0)
    return Learner((Actor(size), Actor(size)), Critic(state), cfg)


def weights(net):
    return copy.deepcopy(list(net.state_dict().values()))


def same(net, old):
    return all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), old))


def test_a_rewarded_action_becomes_likely_and_closed_ones_stay_closed():
    ln = learner()
    for _ in range(15):
        ln.update([toy(ln.actors, ln.critic) for _ in range(4)])
    probs = masked_policy(ln.actors[0](torch.ones(6)), torch.arange(8) < 3).probs
    assert probs[0] > 0.8 and (probs[3:] == 0).all()


def test_a_drone_without_choices_is_not_trained():
    ln = learner()
    flight = toy(ln.actors, ln.critic, options=(3, 1))
    a, b, critic = (weights(n) for n in (*ln.actors, ln.critic))
    stats = ln.update([flight])
    assert same(ln.actors[1], b) and not same(ln.actors[0], a) and not same(ln.critic, critic)
    assert "kl_A" in stats and "kl_B" not in stats


def test_forced_steps_change_nothing_for_the_actor():
    """Seçeneksiz bir adımın avantajı ne olursa olsun actor'ın güncellemesi aynıdır."""
    results = []
    for odd in (0.0, 1e4):
        ln = learner()
        flight = toy(ln.actors, ln.critic)
        flight.masks[-1, 0] = torch.arange(8) == 7
        adv = torch.linspace(-1, 1, 64)
        adv[-1] = odd
        torch.manual_seed(1)
        ln._train_actor(0, [flight], adv)
        results.append(weights(ln.actors[0]))
    assert all(torch.equal(x, y) for x, y in zip(*results))


def test_rows_match_plain_indexing():
    parts, k = [torch.randn(n, 2) for n in (3, 5, 4)], torch.tensor([0, 2, 3, 9, 11])
    assert torch.equal(_rows(parts, k), torch.cat(parts)[k])


def test_update_on_real_flights():
    env, ln = AgriSwarmEnv(RAW["debug"]), learner(1228, 3417)
    flights = []
    for seed in range(1, 5):
        obs, _ = env.reset(seed=seed)
        flights.append(record_flight(env, obs, ln.actors, ln.critic))
    old = [weights(n) for n in (*ln.actors, ln.critic)]
    first = ln.update(flights)
    assert not any(same(n, w) for n, w in zip((*ln.actors, ln.critic), old))
    assert all(np.isfinite(v) for v in first.values()) and first["kl_A"] > 0 < first["kl_B"]
    assert all(torch.isfinite(p).all() for n in (*ln.actors, ln.critic) for p in n.parameters())
    target = ln.scale.scaled(torch.cat([gae(f.rewards, f.values, 1.0, 0.95)[1] for f in flights]))
    assert first["value_loss"] < (target**2).mean()  # critic, hep ortalamayı söylemekten iyidir


def test_a_broken_number_stops_the_update():
    ln = learner()
    flight = toy(ln.actors, ln.critic)
    flight.rewards[3] = float("nan")
    with pytest.raises((RuntimeError, ValueError)):
        ln.update([flight])
