"""T10: actor/critic ağları."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from agriswarm.config import load_config
from agriswarm.env.drone import Action
from agriswarm.env.observation import VECTOR_FIELDS
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv
from agriswarm.policies.networks import Actor, Critic, actor_input, critic_input, masked_policy

ROOT = Path(__file__).resolve().parents[1]
RAWS = {n: load_config(ROOT / "configs" / f"{n}.yaml") for n in ("debug", "experiment")}
A, B = AGENTS
ACTOR_SIZE = 1228


def flown(steps=40, name="debug"):
    """Birkaç rastgele adım uçmuş ortam ve son gözlemler."""
    env, rng = AgriSwarmEnv(RAWS[name]), np.random.default_rng(0)
    obs, _ = env.reset(seed=1)
    for _ in range(steps):
        obs, *_ = env.step({a: np.array([rng.choice(np.flatnonzero(m)) for m in o["action_mask"]]) for a, o in obs.items()})
    return env, obs


# --- girdi ---


@pytest.mark.parametrize("name, cells", [("debug", 12 * 16), ("experiment", 60 * 80)])
def test_input_sizes(name, cells):
    env, obs = flown(3, name)
    for x, size in ((actor_input(obs[A]), ACTOR_SIZE), (critic_input(env.state()), 2 * ACTOR_SIZE + 5 * cells + 1)):
        assert x.shape == (size,) and x.dtype == torch.float32 and torch.isfinite(x).all()


def test_every_number_keeps_its_place():
    env, obs = flown()
    x, c, state = actor_input(obs[B]).numpy(), critic_input(env.state()).numpy(), env.state()
    np.testing.assert_array_equal(x[:1014].reshape(6, 13, 13), obs[B]["window"])
    np.testing.assert_array_equal(x[1014:1206].reshape(4, 6, 8), obs[B]["coarse"])
    assert x[1206 + VECTOR_FIELDS.index("battery")] == obs[B]["vector"][VECTOR_FIELDS.index("battery")]
    np.testing.assert_array_equal(c[:1228], actor_input(obs[A]))
    np.testing.assert_array_equal(c[1228:2456], x)
    np.testing.assert_array_equal(c[2456:-1].reshape(state.maps.shape), state.maps)
    assert c[-1] == np.float32(state.time)


def test_hidden_truth_is_in_no_input():
    env, _ = flown()
    inputs = lambda: [*(actor_input(o) for o in env._observe().values()), critic_input(env.state())]  # noqa: E731
    before = inputs()
    env._season.truth = 1 - env._season.truth
    env._season.true_change = env._season.true_change + 0.5
    assert all(torch.equal(x, y) for x, y in zip(before, inputs()))


def test_private_measurements_reach_the_owner_and_the_critic_only():
    env, obs = flown()
    other = copy.deepcopy(env)
    # B'nin bugünkü gizli haritadan aldığı, henüz kimseye bildirilmemiş bir ölçüm
    new = other._season.observe(other.sensor, t=env.flight.t, drone=1, mode=1, y=env.flight.drones[1].pos[0], x=env.flight.drones[1].pos[1])
    other.info.views[1].belief.update(new)
    other.info.central.update(new)
    seen = other._observe()
    assert torch.equal(actor_input(seen[A]), actor_input(obs[A]))
    assert not torch.equal(actor_input(seen[B]), actor_input(obs[B]))
    c0, c1 = critic_input(env.state()), critic_input(other.state())
    assert not torch.equal(c0[2 * ACTOR_SIZE :], c1[2 * ACTOR_SIZE :])


# --- actor ---


def test_actor_scores_every_action_for_one_or_many_observations():
    _, obs = flown()
    actor, x = Actor(ACTOR_SIZE), torch.stack([actor_input(obs[a]) for a in AGENTS])
    out = actor(x)
    assert out.shape == (2, 8) and torch.isfinite(out).all()
    assert actor(x[0]).shape == (8,)
    torch.testing.assert_close(actor(x[0]), out[0])  # toplu hesap, tek tek hesapla aynıdır
    assert sum(p.numel() for p in actor.parameters()) == 1228 * 128 + 128 + 128 * 128 + 128 + 128 * 8 + 8


def test_untrained_actor_prefers_nothing():
    _, obs = flown()
    probs = Actor(ACTOR_SIZE)(actor_input(obs[A])).softmax(-1)
    assert (probs - 1 / 8).abs().max() < 0.02


def test_updating_one_actor_leaves_the_other_alone():
    _, obs = flown()
    a, b = Actor(ACTOR_SIZE), Actor(ACTOR_SIZE)
    before = copy.deepcopy(b.state_dict())
    opt = torch.optim.SGD(a.parameters(), lr=0.1)
    a(actor_input(obs[A]))[0].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in a.parameters())
    old = copy.deepcopy(a.state_dict())
    opt.step()
    assert any(not torch.equal(old[k], v) for k, v in a.state_dict().items())
    assert all(torch.equal(before[k], v) for k, v in b.state_dict().items())


# --- maske ---


def test_masked_actions_get_zero_and_the_rest_keep_their_ratio():
    logits = torch.tensor([[1.0, 2.0, 0.0, 5.0], [0.0, 0.0, 0.0, 0.0]])
    mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=torch.int8)
    p = masked_policy(logits, mask).probs
    assert (p[mask == 0] == 0).all()  # en yüksek logit bile maskeyi aşamaz
    torch.testing.assert_close(p.sum(-1), torch.ones(2))
    torch.testing.assert_close(p[0, 1] / p[0, 0], torch.tensor(1.0).exp())
    torch.testing.assert_close(p[1, 1:], torch.full((3,), 1 / 3))


def test_masking_keeps_gradients_finite():
    _, obs = flown()
    actor = Actor(ACTOR_SIZE)
    pi = masked_policy(actor(actor_input(obs[A])), torch.from_numpy(obs[A]["action_mask"][0]))
    (pi.log_prob(torch.tensor(Action.EAST)) + pi.entropy()).backward()
    assert all(torch.isfinite(p.grad).all() for p in actor.parameters())


def test_a_single_choice_does_not_train_the_actor():
    logits = torch.randn(8, requires_grad=True)
    mask = torch.zeros(8)
    mask[Action.RETURN] = 1
    pi = masked_policy(logits, mask)
    assert pi.sample() == Action.RETURN
    (pi.log_prob(torch.tensor(Action.RETURN)) + pi.entropy()).backward()
    assert (logits.grad == 0).all()


def test_no_valid_action_is_an_error():
    with pytest.raises(ValueError):
        masked_policy(torch.zeros(8), torch.zeros(8))


def test_actors_alone_fly_a_whole_flight():
    """Uçuş için critic ve merkezi state gerekmez; ortam geçersiz eylemi hata ile reddeder."""
    torch.manual_seed(0)
    env, actors = AgriSwarmEnv(RAWS["debug"]), {a: Actor(ACTOR_SIZE) for a in AGENTS}
    obs, _ = env.reset(seed=1)
    env.state = None  # kullanılırsa hata verir
    inspected = {a: 0 for a in AGENTS}
    while env.agents:
        acts = {}
        for a, o in obs.items():
            with torch.no_grad():
                move = masked_policy(actors[a](actor_input(o)), torch.from_numpy(o["action_mask"][0])).sample()
            acts[a] = np.array([int(move), 0])
            inspected[a] += int(move) == Action.INSPECT
        obs, *_ = env.step(acts)
    assert env.flight.done and inspected[A] == 0 < inspected[B]


# --- critic ---


@pytest.mark.parametrize("name, inputs", [("debug", 3417), ("experiment", 26457)])
def test_critic_gives_one_value_per_state(name, inputs):
    env, _ = flown(3, name)
    x = critic_input(env.state())
    critic, batch = Critic(inputs), torch.stack([x, torch.zeros(inputs)])
    values = critic(batch)
    assert critic(x).shape == () and values.shape == (2,) and torch.isfinite(values).all()
    torch.testing.assert_close(critic(x), values[0], atol=1e-5, rtol=1e-4)
    assert sum(p.numel() for p in critic.parameters()) == (inputs + 1) * 128 + 129 * 128 + 129


def test_critic_learns_a_target_with_finite_gradients():
    env, _ = flown()
    x, critic = critic_input(env.state()), Critic(3417)
    opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    errors = []
    for _ in range(20):
        loss = (critic(x) - 5.0) ** 2
        opt.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in critic.parameters())
        opt.step()
        errors.append(loss.item())
    assert errors[-1] < errors[0] / 10


def test_critic_is_tied_to_its_field_size():
    env, _ = flown(0, "experiment")
    with pytest.raises(RuntimeError):
        Critic(3417)(critic_input(env.state()))
