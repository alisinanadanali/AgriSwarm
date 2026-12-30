"""T05: PettingZoo Parallel API ortamı."""

import warnings
from pathlib import Path

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from agriswarm.config import load_config
from agriswarm.env.drone import LANDED, Action, distance, follow, home_tasks
from agriswarm.env.observation import WINDOW_LAYERS
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv

ROOT = Path(__file__).resolve().parents[1]
RAWS = {n: load_config(ROOT / "configs" / f"{n}.yaml") for n in ("debug", "experiment")}
A, B = AGENTS
R, SV, IN, WT, S = Action.RETURN, Action.SURVEY, Action.INSPECT, Action.WAIT, Action.SOUTH


def make(seed=1, name="debug"):
    env = AgriSwarmEnv(RAWS[name])
    env.reset(seed=seed)
    return env


def act(a, b, call_a=0, call_b=0):
    return {A: np.array([a, call_a]), B: np.array([b, call_b])}


def go(env, a, b, call_a=0, call_b=0):
    """Bir adım; None: çekim yapmadan üs ile bir altı arasında oyalan."""
    idle = [S if d.pos[0] == 0 else Action.NORTH for d in env.flight.drones]
    return env.step(act(idle[0] if a is None else a, idle[1] if b is None else b, call_a, call_b))


def drain(env, *drones):
    """Bataryayı yalnız dönüşe yetecek kadar bırak; dönüş böylece açılır."""
    for i in drones:
        d = env.flight.drones[i]
        d.battery = distance(d.pos, d.base)


def sample(rng, obs):
    """Maskeye uyan rastgele eylem."""
    return {a: np.array([rng.choice(np.flatnonzero(m)) for m in o["action_mask"]]) for a, o in obs.items()}


def leaves(x):
    if isinstance(x, dict):
        return [v for k in sorted(x) for v in leaves(x[k])]
    return [v for y in x for v in leaves(y)] if isinstance(x, tuple) else [x]


def same(x, y):
    p, q = leaves(x), leaves(y)
    return len(p) == len(q) and all(np.array_equal(a, b) for a, b in zip(p, q))


def fly_home(env):
    plans = [home_tasks(*env.shape, i, 3) for i in (0, 1)]
    out = []
    while env.agents:
        acts = []
        for i in (0, 1):
            a = follow(env.flight, i, plans[i])
            acts.append(R if a is None else a)
            if a in (SV, IN):
                plans[i] = plans[i][1:]
        out.append(go(env, *acts))
    return out


# --- API ---


def test_pettingzoo_parallel_api():
    np.random.seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        parallel_api_test(AgriSwarmEnv(RAWS["debug"]), num_cycles=1000)


def test_observations_stay_inside_the_declared_space():
    for name in RAWS:
        env = AgriSwarmEnv(RAWS[name])
        obs, infos = env.reset(seed=3)
        rng = np.random.default_rng(0)
        for _ in range(15):
            for a in AGENTS:
                assert env.observation_space(a).contains(obs[a])
            if not env.agents:  # rastgele RETURN uçuşu erken bitirebilir
                obs, infos = env.reset()
                continue
            obs, *_, infos = env.step(sample(rng, obs))
            assert infos == {A: {}, B: {}}


def test_same_seed_and_actions_replay_exactly():
    e1, e2, e3 = AgriSwarmEnv(RAWS["debug"]), AgriSwarmEnv(RAWS["debug"]), make(2)
    (o1, _), (o2, _) = e1.reset(seed=1), e2.reset(seed=1)
    assert not np.array_equal(e1._season.truth, e3._season.truth)
    rng = np.random.default_rng(4)
    while e1.agents:
        acts = sample(rng, o1)
        r1, r2 = e1.step(acts), e2.step(acts)
        assert same(r1[0], r2[0]) and r1[1:] == r2[1:]
        assert same(e1.state(), e2.state())
        o1 = r1[0]


# --- bitiş ---


def test_episode_ends_for_both_when_the_last_drone_lands():
    env = make()
    drain(env, 0)
    _, _, term, trunc, _ = go(env, R, S)
    assert env.flight.drones[0].status == LANDED and env.agents == [A, B]
    assert term == {A: False, B: False}
    battery = env.flight.drones[0].battery
    obs, rew, *_ = go(env, R, SV)
    gain, cfg = np.add(env.last_step.gain, env.last_step.info_gain), env.reward
    assert env.last_step.energy == (0, 1)
    assert rew[A] == rew[B] == pytest.approx(sum(gain) - cfg.energy_weight)  # inen drone da ortak ödülü alır
    move, call = obs[A]["action_mask"]
    assert np.flatnonzero(move).tolist() == [R] and call.tolist() == [1, 0]
    assert env.flight.drones[0].battery == battery
    drain(env, 1)
    while env.agents:
        _, _, term, trunc, _ = go(env, R, R)
        assert trunc == {A: False, B: False}
    assert term == {A: True, B: True} and env.flight.done
    with pytest.raises(ValueError):
        go(env, R, R)


def test_random_flights_end_within_the_battery():
    for seed in range(20):
        env = AgriSwarmEnv(RAWS["debug"])
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        capacity = env.flight.drones[0].battery
        while env.agents:
            obs, *_ = env.step(sample(rng, obs))
            assert env.flight.t <= capacity + 1  # +1: üsteyken RETURN bedavadır
        assert env.flight.t > capacity / 2  # erken dönüş kapalı (Inspection 2 adımda 3 enerji)
        assert all(d.pos == d.base and d.battery >= 0 for d in env.flight.drones)


@pytest.mark.parametrize("name, steps", [("debug", 54), ("experiment", 1138)])
def test_home_flight_covers_everything_and_returns(name, steps):
    env = make(name=name)
    out = fly_home(env)
    assert len(out) == steps
    assert env.info.central.covered.all()
    assert [d.battery for d in env.flight.drones] == [0, 0]


# --- geçersiz eylem ve çakışma ---


def test_invalid_actions_are_rejected_without_changing_the_flight():
    env = make()
    bad = [
        act(Action.NORTH, S),  # grid dışı
        act(Action.EAST, S),  # diğerinin üssü
        act(S, S, call_a=1),  # henüz ölçüm yok
        act(WT, S),  # kendi isteğiyle bekleyemez
        act(9, S),
        {A: np.array([S, 0])},  # eksik drone
    ]
    for a in bad:
        with pytest.raises(ValueError):
            env.step(a)
    assert env.flight.t == 0 and [d.battery for d in env.flight.drones] == [54, 54]


def test_masks_ignore_the_other_drone_and_conflict_is_resolved_in_step():
    env = make()
    obs, *_ = go(env, S, S)
    assert obs[A]["action_mask"][0][Action.EAST] == 1  # B orada durduğu halde açık
    go(env, Action.EAST, IN)
    assert env.last_step.blocked == (0,)
    assert env.flight.drones[0].pos == (1, 7)


# --- çağrı ---


def until_call(env):
    """A sınır boyunca aşağı inip çeker; çağrı açılınca durur."""
    for _ in range(4):
        for a in (S, SV):
            obs, *_ = go(env, a, None)
            if obs[A]["action_mask"][1][1]:
                return obs
    raise AssertionError("çağrı hiç açılmadı")


def test_call_costs_nothing_and_arrives_next_step():
    env = make()
    until_call(env)
    want, battery = env.call_candidate(0), env.flight.drones[0].battery
    obs, *_ = go(env, None, None, call_a=1)
    assert env.flight.drones[0].battery == battery - 1  # yalnız hareket
    got = env.info.views[1].call(env.flight.t)
    assert got.event == want.id and env.last_step.calls == (got, None)
    assert obs[A]["action_mask"][1].tolist() == [1, 0]  # aynı çekim için ikinci çağrı yok


@pytest.mark.parametrize("sign", [1, -1])
def test_unusual_change_in_either_direction_can_be_called(sign):
    env = make()
    go(env, S, None)
    env._season.truth = env._season.truth.copy()
    env._season.truth[1, 6] += sign * 5.0  # abartılı sapma: yön ve yer kesin
    go(env, SV, None)
    k, p = env.call_candidate(0), env.info.views[0].belief.event_prob
    assert p[k.id.y, k.id.x] == max(p[i.id.y, i.id.x] for i in env._last_shot[0])
    assert np.sign(env.info.views[0].belief.w_mean[1, 6]) == sign and p[1, 6] > 0.99
    go(env, None, None, call_a=1)
    assert env.info.views[1].call(env.flight.t).event_prob > 0.99


# --- erken dönüş ---


def test_return_is_closed_until_the_whole_field_is_scanned():
    env = make()
    assert all(env.action_mask(i)[0][R] == 0 for i in (0, 1))
    with pytest.raises(ValueError):
        go(env, R, None)
    env.info.views[0].belief.direct.covered[:, :7] = True
    assert env.action_mask(0)[0][R] == 0  # bir sütun eksik
    env.info.views[0].reported[:, 7] = True  # kalanı diğer drone bildirdi
    assert env.action_mask(0)[0][R] == 0  # öteki yarıda taranmamış yer var (D-042)
    env.info.views[0].reported[:] = True
    assert env.action_mask(0)[0][R] == 1
    assert env.action_mask(1)[0][R] == 0  # B kendi bildiğine göre karar verir


def test_return_opens_when_the_battery_only_allows_it():
    env = make()
    go(env, S, S)
    drain(env, 0)
    assert np.flatnonzero(env.action_mask(0)[0]).tolist() == [R]
    env.flight.drones[0].battery += 1  # bulunduğu yeri tarayabilir
    assert env.action_mask(0)[0][R] == 0 and env.action_mask(0)[0][SV] == 1
    go(env, SV, None)
    assert env.action_mask(0)[0][R] == 1


def test_survey_needs_an_unscanned_cell_but_inspection_does_not():
    env = make()
    go(env, S, S)
    assert env.action_mask(1)[0][SV] == 1
    go(env, None, SV)
    move = env.action_mask(1)[0]
    assert move[SV] == 0 and move[IN] == 1  # B (1, 8): hepsi tarandı
    assert env.action_mask(0)[0][IN] == 0  # A'da sensör yok (D-054)
    go(env, None, Action.SOUTH)
    assert env.action_mask(1)[0][SV] == 1  # (2, 8): satır 3 yeni
    env.info.views[1].reported[3] = True  # diğer drone bildirdi
    assert env.action_mask(1)[0][SV] == 0


def test_waiting_is_never_offered_and_some_action_always_is():
    env = AgriSwarmEnv(RAWS["debug"])
    obs, _ = env.reset(seed=5)
    rng = np.random.default_rng(5)
    while env.agents:
        assert all(o["action_mask"][0][WT] == 0 and o["action_mask"][0].any() for o in obs.values())
        obs, *_ = env.step(sample(rng, obs))


def test_a_drone_may_spend_its_battery_in_the_other_half():
    env = make()
    go(env, S, S)
    go(env, None, S)
    for a in (Action.WEST, SV):
        go(env, None, a)
    assert env.flight.drones[1].pos == (2, 7)


# --- tarla ve uçuş dizisi ---


def test_new_field_starts_after_full_past_flights():
    env = make()
    n = RAWS["debug"]["scenario"]["n_past"]
    assert env._season.flight == n and env.memory.flight == n - 1
    assert env.memory.measured.all() and not env.memory.missed.any()


def test_reset_without_seed_continues_the_same_field():
    env = make()
    go(env, S, S)
    go(env, SV, None)  # A: satır 0-2, sütun 6-8
    drain(env, 0, 1)
    while env.agents:
        go(env, R, R)
    before, seen = env._season.flight, env.info.central
    obs, _ = env.reset()
    assert env._season.flight == before + 1 and env.flight.t == 0
    np.testing.assert_array_equal(env.memory.m, seen.direct.mean)  # iki yoldan aynı süzgeç
    want = np.ones(env.shape, dtype=int)
    want[0:3, 6:9] = 0
    np.testing.assert_array_equal(env.memory.missed, want)
    assert obs[A]["window"][WINDOW_LAYERS.index("missed")].any()  # eksikler actor girdisinde
    assert not env.info.central.covered.any()


def test_reset_rules():
    env = AgriSwarmEnv(RAWS["debug"])
    with pytest.raises(ValueError):
        env.reset()  # ilk tarla seed ister
    first, _ = env.reset(seed=1)
    again, _ = env.reset()  # uçulmadıysa aynı uçuş
    assert same(first, again)
    obs, *_ = go(env, S, S)
    with pytest.raises(ValueError):
        env.reset()  # yarım uçuş
    restarted, _ = env.reset(seed=1)
    assert same(first, restarted)
    with pytest.raises(ValueError):
        env.reset(seed=500_000)  # tanımsız küme


# --- sızıntı ---


def test_hidden_field_does_not_reach_actor_inputs_before_measurement():
    env, twin = make(), make()
    twin._season.truth = 1.0 - twin._season.truth
    a = [go(env, S, S), go(twin, S, S)]
    assert same(a[0][0], a[1][0]) and a[0][1:] == a[1][1:]
    assert same(env.state(), twin.state())
    a = [go(env, SV, None), go(twin, SV, None)]  # yalnız A ölçer
    assert not same(a[0][0][A], a[1][0][A])
    assert same(a[0][0][B], a[1][0][B])
