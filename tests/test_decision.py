"""T09: sabit eşik ve beklenen değer politikaları."""

import copy
from pathlib import Path

import numpy as np
import pytest

from agriswarm.config import load_config
from agriswarm.env.belief import BeliefConfig
from agriswarm.env.change import ChangeBelief, ChangeConfig
from agriswarm.env.drone import LANDED, Action
from agriswarm.env.forecast import FlightMemory
from agriswarm.env.observation import Call
from agriswarm.env.parallel_env import AgriSwarmEnv
from agriswarm.env.reward import RewardConfig, model_risk
from agriswarm.env.sensor import INSPECTION, SURVEY, MeasurementId, Observation
from agriswarm.policies.baselines import fly, make_policies
from agriswarm.policies.decision import measurement_value, surprise

RAW = load_config(Path(__file__).resolve().parents[1] / "configs" / "debug.yaml")
CFG = RewardConfig.from_dict(RAW["reward"])
SURVEY_VAR, INSPECT_VAR = 0.15**2, 0.05**2
SHAPE = (12, 16)


def survey(center, value, t=0, drone=0, flight=1):
    return [Observation(MeasurementId(flight, t, drone, SURVEY, y, x), value, SURVEY_VAR)
            for y in range(center[0] - 1, center[0] + 2) for x in range(center[1] - 1, center[1] + 2)]  # fmt: skip


def belief(*shots, history=0.15):
    """Geçen uçuşta her yer ``history`` ölçüldü; bugün ``shots``."""
    memory = FlightMemory(SHAPE, BeliefConfig.from_dict(RAW["belief"]), RAW["belief"]["process_var_per_day"])
    memory.absorb(0, 0.0, [Observation(MeasurementId(0, 0, 0, SURVEY, y, x), history, 0.005) for y in range(12) for x in range(16)])
    b = ChangeBelief(memory.forecast(7.0), ChangeConfig.from_dict(RAW["change"]), 1)
    for s in shots:
        b.update(s)
    return b


def everywhere():
    return tuple(a.ravel() for a in np.mgrid[:12, :16])


# --- ölçüm sonrası olasılık ---


def test_prob_after_averages_back_to_the_current_probability():
    b = belief(survey((5, 5), 0.5), survey((5, 8), 0.2, t=1))
    weight, p = b.prob_after(*everywhere(), INSPECT_VAR, CFG.delta)
    np.testing.assert_allclose(weight.sum(1), 1)
    np.testing.assert_allclose((weight * p).sum(1), b.prob_change_beyond(CFG.delta).ravel(), atol=2e-3)


@pytest.mark.parametrize("cell", [(5, 5), (4, 6), (5, 7)])  # ölçülmüş iki hücre ve ölçülmemiş komşu
@pytest.mark.parametrize("value", [0.1, 0.35, 0.8])
def test_prob_after_equals_the_real_update(cell, value):
    b = belief(survey((5, 5), 0.45))
    ys, xs = (np.array([c]) for c in cell)
    f, noise = b.forecast, INSPECT_VAR
    _, p = b.prob_after(ys, xs, noise, CFG.delta, nodes=4001)
    s = np.sqrt(b._uv[:, cell[0], cell[1]] + noise)
    um = b._um[:, cell[0], cell[1]]
    grid = np.linspace((um - 6 * s).min(), (um + 6 * s).max(), 4001)
    expected = p[0][np.argmin(abs(grid - (value - f.mu0[cell])))]
    b.update([Observation(MeasurementId(1, 9, 0, INSPECTION, *cell), value, noise)])
    assert b.prob_change_beyond(CFG.delta)[cell] == pytest.approx(expected, abs=5e-3)


def test_a_measurement_is_never_worth_less_than_nothing():
    b = belief(survey((5, 5), 0.5), survey((8, 10), -0.1, t=1))
    for noise in (SURVEY_VAR, INSPECT_VAR):
        weight, p = b.prob_after(*everywhere(), noise, CFG.delta)
        drop = model_risk(b.prob_change_beyond(CFG.delta).ravel(), CFG) - (weight * model_risk(p, CFG)).sum(1)
        assert drop.min() > -5e-3
        assert (measurement_value(b, *everywhere(), noise, CFG) > 0).all()


def test_value_is_higher_where_an_event_is_likely_and_falls_after_an_inspection():
    b = belief(survey((5, 5), 0.6), survey((5, 11), 0.15, t=1))
    at = lambda y, x: float(measurement_value(b, np.array([y]), np.array([x]), INSPECT_VAR, CFG)[0])  # noqa: E731
    before = at(5, 5)
    assert before > 5 * at(5, 11)
    b.update([Observation(MeasurementId(1, 2, 0, INSPECTION, 5, 5), 0.6, INSPECT_VAR)])
    assert at(5, 5) < before / 2


def test_floor_only_skips_cells_that_cannot_pass_it():
    b = belief(survey((5, 5), 0.5))
    full = measurement_value(b, *everywhere(), INSPECT_VAR, CFG)
    cut = measurement_value(b, *everywhere(), INSPECT_VAR, CFG, floor=1.0)
    np.testing.assert_allclose(cut[cut > 0], full[cut > 0])
    assert (full[cut == 0] <= 1.0).all() and (cut > 0).any()


# --- politikalar ---


def ready(name, shots=(), pos=(5, 5), drone=0, inspectors=(1,)):
    env = AgriSwarmEnv({**RAW, "drone": {**RAW["drone"], "inspectors": inspectors}})
    env.reset(seed=1)
    view, own = env.info.views[drone], env.flight.drones[drone]
    view.belief = belief()
    own.pos = pos
    p = make_policies(name, env)[drone]
    p.start(view, own)  # enerji bedeli uçuş başında, ölçümden önce hesaplanır
    for shot in shots:
        view.belief.update(shot)
    return p, view, own


def test_surprise_is_the_day_innovation():
    b = belief()
    inn = b.update(survey((5, 5), 0.5))
    z = surprise(b)
    np.testing.assert_allclose([z[i.id.y, i.id.x] for i in inn], [i.z_day for i in inn])
    assert np.count_nonzero(z) == 9


def test_threshold_inspects_the_worst_cell_and_its_neighbours():
    shot = survey((5, 5), 0.15)
    shot[0] = Observation(shot[0].id, 0.9, SURVEY_VAR)  # (4, 4)
    p, view, own = ready("threshold", [shot])
    assert p._plan(view, own) == []  # yalnız Survey'in hemen ardından bakar
    p.last = (own.pos, Action.SURVEY)
    assert p._plan(view, own) == [(4, 4), (4, 3), (3, 4), (4, 5), (5, 4)]
    calm, view, own = ready("threshold", [survey((5, 5), 0.2)])
    calm.last = (own.pos, Action.SURVEY)
    assert calm._plan(view, own) == []


def test_value_policy_inspects_only_measured_cells_worth_the_energy():
    p, view, own = ready("value", [survey((5, 5), 0.6)])
    cell = p._plan(view, own)
    assert cell and view.belief.count[cell[0]] == 1
    p, view, own = ready("value", [survey((5, 5), 0.15)])
    assert p._plan(view, own) == []
    p, view, own = ready("value")  # taranmamış yeri planlı Survey görecek
    assert p._plan(view, own) == []


def called(pos, value):
    """B, ``pos``'tayken (5, 5) için çağrı alır."""
    p, view, own = ready("value", pos=pos, drone=1)
    shot = tuple(survey((5, 5), value))
    view.receive(Call(shot[4].id, 0, 5.0, 0.99, 22, shot), 3)
    view.other = view.other._replace(t=0)
    return p, p._answer(view, own), p.answers[-1], view, own


def test_help_is_accepted_nearby_and_refused_far_away_or_without_a_reason():
    p, plan, a, view, own = called((5, 7), 0.5)
    assert a.go and plan == list(a.cells) and a.value > a.work + a.travel and a.distance == 2
    assert p._answer(view, own) == [] and len(p.answers) == 1  # aynı çağrıya bir kez cevap verir
    _, plan, far, *_ = called((11, 15), 0.5)
    assert not far.go and plan == [] and far.value == pytest.approx(a.value) and far.travel > a.travel
    _, plan, calm, *_ = called((5, 7), 0.15)
    assert not calm.go and calm.cells == () and plan == []


def test_the_drone_without_the_sensor_calls_for_every_cell_worth_a_look():
    p, view, own = ready("value", [survey((5, 5), 0.6)])
    mask = np.ones(len(Action))
    assert p.wants_call(view, own, (5, 5)) and p._next(view, own, mask) != Action.INSPECT and p.plan == []
    calm, view, own = ready("value", [survey((5, 5), 0.15)])
    assert not calm.wants_call(view, own, (5, 5))
    b, view, own = ready("value", [survey((5, 5), 0.6)], drone=1)
    own.battery = 1  # kendisi yapamaz, ama A'nın sensörü yok
    assert not b.wants_call(view, own, (5, 5))


def test_identical_drones_call_only_for_what_they_will_not_inspect_themselves():
    p, view, own = ready("value", [survey((5, 5), 0.6)], inspectors=(0, 1))
    assert not p.wants_call(view, own, (5, 5))  # kendisi inceleyecek
    own.battery = 1  # eve ancak döner
    assert p.wants_call(view, own, (5, 5))
    view.other = view.other._replace(status=LANDED)
    assert not p.wants_call(view, own, (5, 5))
    p, view, own = ready("value", [survey((5, 5), 0.15)], inspectors=(0, 1))
    own.battery = 1
    assert not p.wants_call(view, own, (5, 5))


def test_energy_price_grows_with_unscanned_cells_left_behind():
    env = AgriSwarmEnv(RAW)
    env.reset(seed=1)
    p = make_policies("value", env)[0]
    view = env.info.views[0]
    fresh = p._energy_price(view)
    stale = copy.deepcopy(view)
    stale.missed[:] = 2
    assert stale.missed.any() and p._energy_price(stale) == pytest.approx(fresh + 9 * 2 * CFG.unscanned_cost / 4)


@pytest.mark.parametrize("policy", ["threshold", "value"])
def test_flights_obey_the_mask_and_land(policy):
    """Geçersiz eylemde ortam hata verirdi."""
    env, inspected = AgriSwarmEnv(RAW), 0
    for seed in range(12):
        env.reset(seed=seed)
        crew = make_policies(policy, env)
        for flight in range(2):
            if flight:
                env.reset()
            fly(env, crew)
            assert all(d.status == LANDED for d in env.flight.drones)
            assert not crew[0].inspected  # A'da sensör yok
            inspected += len(crew[1].inspected)
    assert inspected > 0
