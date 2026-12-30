"""T07: random, sabit şerit ve varyans odaklı baseline'lar."""

from pathlib import Path

import numpy as np
import pytest

from agriswarm.config import load_config
from agriswarm.env.drone import LANDED, WORKING, Action
from agriswarm.env.parallel_env import AgriSwarmEnv
from agriswarm.env.sensor import SURVEY
from agriswarm.policies.baselines import POLICIES, fly, make_policies

ROOT = Path(__file__).resolve().parents[1]
RAWS = {n: load_config(ROOT / "configs" / f"{n}.yaml") for n in ("debug", "experiment")}


def run(policy, seed=1, name="debug", policy_seed=0):
    env = AgriSwarmEnv(RAWS[name])
    env.reset(seed=seed)
    steps, total = fly(env, make_policies(policy, env, policy_seed))
    return env, steps, total


@pytest.mark.parametrize("policy", POLICIES)
def test_flights_finish_at_base_and_replay_exactly(policy):
    for seed in range(4):
        env, steps, total = run(policy, seed)
        assert all(d.status == LANDED and d.pos == d.base and d.battery >= 0 for d in env.flight.drones)
        assert all((policy == "value" or s.calls == (None, None)) and Action.WAIT not in s.actions for s in steps)
        assert len(steps) <= 55
        _, again, total2 = run(policy, seed)
        assert [s.actions for s in steps] == [s.actions for s in again]
        np.testing.assert_array_equal(total, total2)


def test_random_depends_on_its_seed():
    a, b = run("random", policy_seed=0)[1], run("random", policy_seed=1)[1]
    assert [s.actions for s in a] != [s.actions for s in b]


@pytest.mark.parametrize("name, steps", [("debug", 54), ("experiment", 1138)])
def test_strip_is_the_home_flight(name, steps):
    env, records, _ = run("strip", name=name)
    assert len(records) == steps and env.info.central.covered.all()
    assert [d.battery for d in env.flight.drones] == [0, 0]


def test_full_flights_need_no_help_and_never_repeat_a_full_shot():
    for policy in ("strip", "variance"):
        env, steps, _ = run(policy, seed=3)
        for i, v in enumerate(env.info.views):
            assert not v.belief.covered[env.info.zones != i].any()
        shots = [(i, a) for s in steps for i, a in enumerate(s.actions) if a == Action.SURVEY]
        assert len(shots) == len({(o.id.drone, o.id.t) for o in env._observations if o.id.mode == SURVEY})
        assert all(s.new_cells > 0 for s in steps if Action.SURVEY in s.actions)


@pytest.mark.parametrize("policy", ["strip", "variance"])
def test_a_drone_whose_half_is_done_sweeps_the_other_half(policy):
    env = AgriSwarmEnv(RAWS["debug"])
    env.reset(seed=1)
    env.info.views[0].reported[:, :8] = True  # A: sol yarı bitmiş sanıyor
    fly(env, make_policies(policy, env))
    a, b = (v.belief.covered for v in env.info.views)
    assert a[:, 8:].any() and env.info.central.covered[:, 8:].all()
    assert all(d.status == LANDED for d in env.flight.drones)


def test_strip_closes_a_gap_on_the_next_flight():
    env = AgriSwarmEnv(RAWS["debug"])
    env.reset(seed=1)
    for d in env.flight.drones:
        d.battery -= 12  # yardıma harcanmış gibi
    fly(env, make_policies("strip", env))
    gap = ~env.info.central.covered
    assert gap.any()
    env.reset()
    np.testing.assert_array_equal(env.memory.missed > 0, gap)
    fly(env, make_policies("strip", env))
    assert env.info.central.covered.all()


def test_variance_policy_prefers_the_more_uncertain_of_two_equal_trips():
    env = AgriSwarmEnv(RAWS["debug"])
    env.reset(seed=1)
    p = make_policies("variance", env)[0]
    view, own = env.info.views[0], env.flight.drones[0]
    p.start(view, own)
    own.pos = (4, 6)
    near = [t for t in p.tasks if (t.y, t.x) in ((1, 6), (7, 6))]
    assert len(near) == 2
    for t in near:
        view.belief.direct.var[:] = 0.005
        view.belief.direct.var[t.y - 1 : t.y + 2, t.x - 1 : t.x + 2] = 0.05
        assert p._choose(near, view, own) == t


def test_variance_policy_takes_over_what_the_other_left_behind():
    """B yakındayken sağdaki iş B'nindir; B uzaklaşınca veya inince A'nın olur (T08d)."""
    env = AgriSwarmEnv(RAWS["debug"])
    env.reset(seed=1)
    a = make_policies("variance", env)[0]
    own, view = env.flight.drones[0], env.info.views[0]
    own.pos = (4, 7)
    a.start(view, own)
    right = lambda pos, status=WORKING: any(  # noqa: E731
        t.x >= 8 for t in a._open(replace_other(view, pos, status), own)
    )
    assert not right((4, 8))
    assert right((4, 0))
    assert right((4, 8), LANDED)


def replace_other(view, pos, status):
    view.other = view.other._replace(pos=pos, status=status)
    return view


def test_policies_do_not_react_to_hidden_values():
    """Ölçüme bakmayan politikaların rotası gizli haritadan bağımsızdır."""
    for policy in ("strip", "variance"):
        a, b = AgriSwarmEnv(RAWS["debug"]), AgriSwarmEnv(RAWS["debug"])
        a.reset(seed=1), b.reset(seed=1)
        b._season.truth = 1.0 - b._season.truth
        x, y = fly(a, make_policies(policy, a))[0], fly(b, make_policies(policy, b))[0]
        assert [s.actions for s in x] == [s.actions for s in y]
