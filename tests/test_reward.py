"""T06: karar maliyeti, general-sum ödül ve ortam bağlantısı."""

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from agriswarm.config import load_config
from agriswarm.env.belief import BeliefConfig
from agriswarm.env.change import ChangeBelief, ChangeConfig
from agriswarm.env.drone import LANDED, Action, follow, home_tasks
from agriswarm.env.forecast import FlightMemory
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv
from agriswarm.env.reward import (
    ERROR_COST,
    MODEL_RISK,
    SIGNALS,
    VARIANCE,
    RewardConfig,
    alarms,
    cost_map,
    error_cost,
    model_risk,
    rewards,
    team_value,
    unscanned_penalty,
    zone_sums,
)
from agriswarm.env.sensor import INSPECTION, SURVEY, MeasurementId, Observation

ROOT = Path(__file__).resolve().parents[1]
RAW = load_config(ROOT / "configs" / "debug.yaml")
CFG = RewardConfig.from_dict(RAW["reward"])
UNIT = replace(CFG, energy_weight=1.0, shared=False)  # §2 tablosu: alpha = beta = 0,5, lambda = 1
A, B = AGENTS


def test_approved_values():
    for name in ("debug", "experiment"):
        cfg = RewardConfig.from_dict(load_config(ROOT / "configs" / f"{name}.yaml")["reward"])
        assert cfg == RewardConfig(ERROR_COST, True, 0.2, 10, 1, 0.5, 0.5, 0.01, 0.1, 60, 0.05, 5)


# --- S1-S3 ---


@pytest.mark.parametrize(
    "gain, u, w",
    [((8, -1), (7.5, 2), 6), ((6, -3), (4.5, -1), 2), ((2, -3), (0.5, -3), -2)],
    ids=["S1", "S2", "S3"],
)
def test_help_table(gain, u, w):
    energy = (0, 1)  # yalnız B fazladan harcar
    assert rewards(gain, energy, UNIT) == pytest.approx(u)
    assert team_value(gain, energy, energy_price=1) == pytest.approx(w)


def test_shared_mode_gives_one_team_reward():
    a, b = rewards((6, -3), (2, 1), replace(UNIT, shared=True))
    assert a == b == 6 - 3 - 3


# --- maliyet ---


def test_costs_by_hand():
    p = np.array([0.0, 0.05, 0.5, 1.0])
    np.testing.assert_allclose(model_risk(p, CFG), [0, 0.5, 0.5, 0])
    np.testing.assert_array_equal(alarms(p, CFG), [False, False, True, True])  # eşik 1/11
    np.testing.assert_array_equal(error_cost(p, np.ones(4, bool), CFG), [10, 10, 0, 0])
    np.testing.assert_array_equal(error_cost(p, np.zeros(4, bool), CFG), [0, 0, 1, 1])


def test_model_risk_is_the_expected_error_of_its_own_decision():
    p = np.linspace(0, 1, 101)
    expected = p * error_cost(p, np.ones(101, bool), CFG) + (1 - p) * error_cost(p, np.zeros(101, bool), CFG)
    np.testing.assert_allclose(model_risk(p, CFG), expected, atol=1e-12)


def measured(value):
    """Aynı yerde, aynı gürültüyle, farklı değerde 3 x 3 ölçüm."""
    memory = FlightMemory((12, 16), BeliefConfig.from_dict(RAW["belief"]), RAW["belief"]["process_var_per_day"])
    memory.absorb(0, 0.0, [Observation(MeasurementId(0, y, 0, SURVEY, y, x), 0.15, 0.001) for y in range(12) for x in range(16)])
    b = ChangeBelief(memory.forecast(7.0), ChangeConfig.from_dict(RAW["change"]), 1)
    before = copy.deepcopy(b)
    b.update([Observation(MeasurementId(1, 0, 0, SURVEY, y, x), value, 0.0225) for y in (4, 5, 6) for x in (2, 3, 4)])
    return before, b


def test_only_risk_signals_react_to_the_measured_value():
    def gain(value, signal):
        cfg = replace(CFG, signal=signal)
        before, after = measured(value)
        return (cost_map(before, None, cfg) - cost_map(after, None, cfg))[0].sum()

    assert gain(0.15, VARIANCE) == pytest.approx(gain(0.45, VARIANCE)) and gain(0.15, VARIANCE) > 0
    assert gain(0.15, MODEL_RISK) > 0 > gain(0.45, MODEL_RISK)  # sürpriz modelin riskini artırır


@pytest.mark.parametrize("value", [0.75, -0.45])  # kötüleşme ve olağan dışı iyileşme
def test_finding_a_real_event_pays_and_a_false_alarm_costs(value):
    before, after = measured(value)
    event = np.zeros((12, 16), bool)
    event[4:7, 2:5] = True
    gain = (cost_map(before, event, CFG) - cost_map(after, event, CFG))[0]
    np.testing.assert_array_equal(gain[event], 10)
    none = np.zeros_like(event)
    assert (cost_map(before, none, CFG) - cost_map(after, none, CFG))[0].sum() < 0


def test_information_pays_for_first_surveys_and_inspections_and_more_for_stale_cells():
    before, after = measured(0.15)
    info = (cost_map(before, None, replace(CFG, signal=MODEL_RISK)) - cost_map(after, None, replace(CFG, signal=MODEL_RISK)))[1]
    assert (info[4:7, 2:5] > 0).all() and np.count_nonzero(info) == 9
    again = copy.deepcopy(after)
    again.update([Observation(MeasurementId(1, 1, 0, SURVEY, 5, 3), 0.15, 0.0225)])
    assert again.direct.var[5, 3] < after.direct.var[5, 3]  # harita yine de kesinleşir
    np.testing.assert_array_equal(again.direct.novel_var, after.direct.novel_var)  # ama değer getirmez
    again.update([Observation(MeasurementId(1, 2, 0, INSPECTION, 5, 3), 0.15, 0.0025)])
    assert again.direct.novel_var[5, 3] < after.direct.novel_var[5, 3]
    memory = FlightMemory((3, 3), BeliefConfig.from_dict(RAW["belief"]), RAW["belief"]["process_var_per_day"])
    everything = [Observation(MeasurementId(0, 0, 0, SURVEY, y, x), 0.15, 0.0225) for y in range(3) for x in range(3)]
    memory.absorb(0, 0.0, everything)
    memory.absorb(1, 7.0, [replace(o, id=o.id._replace(flight=1)) for o in everything if o.id.x])  # sütun 0 atlandı
    b = ChangeBelief(memory.forecast(14.0), ChangeConfig.from_dict(RAW["change"]), 2)
    start = cost_map(b, None, replace(CFG, signal=MODEL_RISK))[1]
    b.update([replace(o, id=o.id._replace(flight=2)) for o in everything])
    gain = start - cost_map(b, None, replace(CFG, signal=MODEL_RISK))[1]
    assert (gain[:, 0] > gain[:, 1]).all()


def test_information_counts_more_in_true_event_cells_only_in_the_main_signal():
    before, after = measured(0.15)
    event = np.zeros((12, 16), bool)
    event[5, 3] = True

    def info(signal, e):
        cfg = replace(CFG, signal=signal)
        return (cost_map(before, e, cfg) - cost_map(after, e, cfg))[1]

    plain = info(ERROR_COST, np.zeros_like(event))
    np.testing.assert_allclose(info(ERROR_COST, event), np.where(event, 60, 1) * plain)
    np.testing.assert_array_equal(info(MODEL_RISK, event), plain)  # kontrol gizli gerçeği kullanmaz


def test_unscanned_penalty_by_hand():
    covered = np.array([True, False, False, False, False])
    np.testing.assert_allclose(unscanned_penalty(covered, np.array([9, 0, 1, 4, 9]), CFG), [0, 0.05, 0.10, 0.25, 0.25])


def test_bad_config_is_rejected():
    for bad in ({"signal": "x"}, {"shared": 1}, {"cost_miss": 0}, {"alpha": -1}, {"event_weight": -1}, {"unscanned_cost": -1}, {"max_skips": 0}, {"max_skips": 1.5}, {"delta": float("nan")}):
        with pytest.raises(ValueError):
            RewardConfig.from_dict({**RAW["reward"], **bad})


# --- ortam ---


def fly(seed, **reward):
    """Temel uçuş; (ortam, adım kayıtları, ödüller, ilk maliyet haritası, gözlemler)."""
    env = AgriSwarmEnv({**RAW, "reward": {**RAW["reward"], **reward}})
    env.reset(seed=seed)
    start, plans = env._cost.copy(), [home_tasks(*env.shape, i, 3) for i in (0, 1)]
    steps, rew, seen = [], [], []
    while env.agents:
        acts = {}
        for i, name in enumerate(AGENTS):
            a = follow(env.flight, i, plans[i])
            if a == Action.SURVEY:
                plans[i] = plans[i][1:]
            acts[name] = (Action.RETURN if a is None else a, 0)
        obs, r, *_ = env.step(acts)
        steps.append(env.last_step), rew.append((r[A], r[B])), seen.append(obs)
    return env, steps, np.array(rew), start, seen


@pytest.mark.parametrize("signal", SIGNALS)
def test_step_gains_add_up_to_the_whole_flight(signal):
    for seed in range(4):
        env, steps, rew, start, _ = fly(seed, signal=signal)
        parts = np.sum([(s.gain, s.info_gain) for s in steps], axis=0)
        np.testing.assert_allclose(parts, zone_sums(start - env._cost, env.info.zones), atol=1e-9)
        gain = parts.sum(0)
        energy = np.sum([s.energy for s in steps], axis=0)
        assert energy.tolist() == [54, 54]
        np.testing.assert_allclose(rew.sum(0), rewards(gain, energy, env.reward), atol=1e-9)


def test_unscanned_cells_are_charged_once_at_the_end_and_more_after_each_skip():
    """İki drone yalnız birer çekim yapıp döner; ceza son adımda, atlanan uçuşla artarak gelir."""
    env, paid = AgriSwarmEnv(RAW), []
    for f in range(7):
        env.reset(seed=1 if f == 0 else None)
        missed = env.memory.missed.copy()
        for d in env.flight.drones:
            d.battery = 3  # güney, Survey, dönüş
        for a in (Action.SOUTH, Action.SURVEY, Action.RETURN):
            assert env.last_step is None or env.last_step.penalty == (0, 0)
            _, r, *_ = env.step({A: (a, 0), B: (a, 0)})
        assert not env.agents
        left = ~env.info.central.covered
        assert sum(env.last_step.penalty) == pytest.approx(0.05 * np.minimum(missed + 1, 5)[left].sum())
        assert r[A] == r[B] == pytest.approx(-sum(env.last_step.penalty) - 0.01 * sum(env.last_step.energy))
        paid.append(sum(env.last_step.penalty))
    np.testing.assert_allclose(np.array(paid) / paid[0], [1, 2, 3, 4, 5, 5, 5])


def test_rewards_differ_between_drones_only_in_general_sum_mode():
    own = [fly(s, shared=False)[2] for s in range(6)]
    assert any(not np.allclose(r[:, 0], r[:, 1]) for r in own)
    for s in range(6):
        r = fly(s)[2]  # ana ayar: tam ortak (D-042)
        np.testing.assert_array_equal(r[:, 0], r[:, 1])


def test_negative_gains_are_kept():
    assert min(g for s in range(6) for step in fly(s)[1] for g in step.gain) < 0


def test_simultaneous_shots_are_counted_once():
    """Ortak hücreleri aynı adımda çeken iki drone: kazanç, birleşik haritanın tek farkıdır."""
    env = AgriSwarmEnv({**RAW, "reward": {**RAW["reward"], "signal": VARIANCE}})
    env.reset(seed=1)
    env.step({A: (Action.SOUTH, 0), B: (Action.SOUTH, 0)})
    env.step({A: (Action.SURVEY, 0), B: (Action.SURVEY, 0)})
    var, p0 = env.info.central.direct.var, env.info.central.forecast.P0
    assert sum(env.last_step.gain) == pytest.approx((1 - var / p0).sum())
    alone = sum((1 - v.belief.direct.var / p0).sum() for v in env.info.views)
    assert sum(env.last_step.gain) < alone


def test_reward_does_not_leak_into_observations():
    """Gizli olay etiketi ve ödül modu değişir: ödül değişir, gözlem ve maske değişmez."""

    def run(flip, **kw):
        env = AgriSwarmEnv({**RAW, "reward": {**RAW["reward"], **kw}})
        env.reset(seed=1)
        if flip:
            env._season.true_change = np.ones(env.shape)
            env._cost = env._cost_map()
        out, total = [], 0.0
        plans = [home_tasks(*env.shape, i, 3) for i in (0, 1)]
        while env.agents:
            acts = [follow(env.flight, i, plans[i]) for i in (0, 1)]
            for i in (0, 1):
                if acts[i] == Action.SURVEY:
                    plans[i] = plans[i][1:]
            o, r, _, _, info = env.step({n: (Action.RETURN if a is None else a, 0) for n, a in zip(AGENTS, acts)})
            assert info == {A: {}, B: {}}
            total += r[A]
            for n in AGENTS:
                out += [o[n]["window"], o[n]["coarse"], o[n]["vector"], *o[n]["action_mask"]]
            s = env.state()
            out += [s.maps]
        return out, total

    base, total = run(False)
    for other, t in (run(True), run(False, signal=MODEL_RISK), run(False, shared=False)):
        assert t != total
        assert all(np.array_equal(x, y) for x, y in zip(base, other, strict=True))


def test_landed_drone_keeps_its_share():
    env = AgriSwarmEnv({**RAW, "reward": {**RAW["reward"], "signal": VARIANCE}})
    env.reset(seed=1)
    env.flight.drones[0].battery = 0  # üste, yalnız dönebilir
    env.step({A: (Action.RETURN, 0), B: (Action.SOUTH, 0)})
    assert env.flight.drones[0].status == LANDED
    _, r, *_ = env.step({A: (Action.RETURN, 0), B: (Action.SURVEY, 0)})
    assert r[A] > 0 and env.last_step.energy == (0, 1)
