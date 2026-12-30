"""T02a: sensör, gözlem kaydı ve temel belief testleri."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from agriswarm.config import load_config
from agriswarm.env import belief as belief_module
from agriswarm.env.belief import Belief, BeliefConfig
from agriswarm.env.sensor import (
    INSPECTION,
    SURVEY,
    MeasurementId,
    Observation,
    SensorConfig,
    measure,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ["debug.yaml", "experiment.yaml"]


@pytest.fixture
def cfg() -> SensorConfig:
    return SensorConfig.from_dict(load_config(ROOT / "configs" / "debug.yaml")["sensor"])


def shot(stress, cfg, **kw):
    args = dict(seed=42, flight=0, t=0, drone=0, mode=SURVEY, y=5, x=5) | kw
    return measure(stress, cfg, **args)


def obs(value, t=0, var=0.04, mode=INSPECTION, y=1, x=1, flight=0):
    return Observation(MeasurementId(flight, t, 0, mode, y, x), value, var)


# --- sensör ---


@pytest.mark.parametrize("name", CONFIGS)
def test_config_values(name):
    c = SensorConfig.from_dict(load_config(ROOT / "configs" / name)["sensor"])
    assert c.footprint == (3, 1)
    assert c.sigma == (0.15, 0.05)


def test_same_key_same_noise_regardless_of_call_order(cfg):
    s = np.full((12, 16), 0.3)
    a = shot(s, cfg, t=3)
    np.random.seed(0)
    shot(s, cfg, t=1)
    shot(s, cfg, t=2, mode=INSPECTION)
    assert shot(s, cfg, t=3) == a


@pytest.mark.parametrize(
    "change", [{"seed": 43}, {"flight": 1}, {"t": 1}, {"drone": 1}, {"mode": INSPECTION}, {"x": 6}]
)
def test_each_key_part_changes_noise(cfg, change):
    s = np.zeros((12, 16))
    # y=5, x=6 her iki çekimin de ayak izinde kalacak şekilde karşılaştırılır
    base = {o.id[4:]: o.value for o in shot(s, cfg)}
    other = {o.id[4:]: o.value for o in shot(s, cfg, **change)}
    common = base.keys() & other.keys()
    assert common and all(base[c] != other[c] for c in common)


def test_footprints(cfg):
    s = np.zeros((12, 16))
    cells = lambda **kw: {(o.id.y, o.id.x) for o in shot(s, cfg, **kw)}  # noqa: E731
    assert cells() == {(y, x) for y in (4, 5, 6) for x in (4, 5, 6)}
    assert cells(mode=INSPECTION) == {(5, 5)}
    assert cells(y=0, x=0) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert cells(y=11, x=15) == {(10, 14), (10, 15), (11, 14), (11, 15)}


@pytest.mark.parametrize("mode", [SURVEY, INSPECTION])
def test_empirical_noise(cfg, mode):
    """Yansız, doğru sigma; stres 0 iken negatif değer çıkar (kırpma yok)."""
    s = np.zeros((12, 16))
    v = np.array([shot(s, cfg, t=t, mode=mode)[0].value for t in range(4000)])
    assert v.mean() == pytest.approx(0.0, abs=4 * cfg.sigma[mode] / np.sqrt(4000))
    assert v.std() == pytest.approx(cfg.sigma[mode], rel=0.05)
    assert v.min() < 0


def test_cells_in_footprint_are_independent(cfg):
    s = np.zeros((12, 16))
    v = np.array([[o.value for o in shot(s, cfg, t=t)] for t in range(4000)])
    corr = np.corrcoef(v.T) - np.eye(9)
    assert np.abs(corr).max() < 0.08


def test_measurement_depends_only_on_footprint(cfg):
    a = np.zeros((12, 16))
    b = np.ones((12, 16))
    b[4:7, 4:7] = 0.0
    assert shot(a, cfg) == shot(b, cfg)


def test_invalid_shots_and_config(cfg):
    s = np.zeros((12, 16))
    with pytest.raises(ValueError):
        shot(s, cfg, x=16)
    with pytest.raises(ValueError):
        shot(s, cfg, mode=2)
    good = {"footprint": 1, "sigma": 0.05}
    for bad in ({"footprint": 2}, {"footprint": 0}, {"sigma": 0}, {"sigma": float("nan")}):
        with pytest.raises(ValueError):
            SensorConfig.from_dict({"survey": good | bad, "inspection": good})


# --- belief ---


def make_belief(mean=0.2, var=0.04) -> Belief:
    return Belief(3, 3, BeliefConfig(mean, var))


def test_hand_computed_posterior_and_diminishing_gain():
    b = make_belief()
    b.update([obs(0.6, t=0)])
    assert b.mean[1, 1] == pytest.approx(0.4)
    assert b.var[1, 1] == pytest.approx(0.02)
    b.update([obs(0.6, t=1)])
    assert b.mean[1, 1] == pytest.approx(35 / 75)
    assert b.var[1, 1] == pytest.approx(1 / 75)
    gains = [0.04 - 0.02, 0.02 - 1 / 75]
    for t in range(2, 6):
        before = b.var[1, 1]
        b.update([obs(0.6, t=t)])
        gains.append(before - b.var[1, 1])
    assert all(g > 0 for g in gains)
    assert all(x > y for x, y in zip(gains, gains[1:]))


def test_only_measured_cell_changes():
    b = make_belief()
    b.update([obs(0.9, t=4)])
    other = np.ones((3, 3), dtype=bool)
    other[1, 1] = False
    assert (b.mean[other] == 0.2).all() and (b.var[other] == 0.04).all()
    assert (b.count[other] == 0).all() and (b.last_t[other] == -1).all()
    assert b.count[1, 1] == 1 and b.last_t[1, 1] == 4


def test_duplicate_id_adds_nothing():
    b = make_belief()
    assert b.update([obs(0.6)]) == 1
    snap = (b.mean.copy(), b.var.copy(), b.count.copy(), b.last_t.copy())
    assert b.update([obs(0.6), obs(0.6)]) == 0
    for before, after in zip(snap, (b.mean, b.var, b.count, b.last_t)):
        np.testing.assert_array_equal(before, after)
    with pytest.raises(ValueError):
        b.update([obs(0.7)])


def test_order_independent():
    data = [obs(0.6, t=0), obs(0.1, t=1, var=0.0025), obs(0.3, t=2)]
    a, b = make_belief(), make_belief()
    a.update(data)
    b.update(data[::-1])
    np.testing.assert_allclose(a.mean, b.mean)
    np.testing.assert_allclose(a.var, b.var)
    np.testing.assert_array_equal(a.last_t, b.last_t)


def test_covered_only_by_survey():
    b = make_belief()
    b.update([obs(0.6, mode=INSPECTION)])
    assert b.count[1, 1] == 1 and not b.covered.any()
    b.update([obs(0.6, mode=SURVEY)])
    assert b.covered[1, 1] and b.covered.sum() == 1


def test_other_flight_rejected():
    with pytest.raises(ValueError):
        make_belief().update([obs(0.6, flight=1)])


def test_inspection_is_more_precise(cfg):
    s = np.full((12, 16), 0.5)
    out = {}
    for mode in (SURVEY, INSPECTION):
        b = Belief(12, 16, BeliefConfig(0.2, 0.04))
        b.update(shot(s, cfg, mode=mode))
        out[mode] = b.var[5, 5]
    assert out[INSPECTION] < out[SURVEY] < 0.04


def test_belief_module_has_no_field_access():
    assert "field" not in Path(belief_module.__file__).read_text(encoding="utf-8")


@pytest.mark.parametrize("bad", [{"prior_var": 0}, {"prior_var": -1}, {"prior_mean": float("nan")}])
def test_invalid_belief_config(bad):
    with pytest.raises(ValueError):
        BeliefConfig.from_dict({"prior_mean": 0.1, "prior_var": 0.03} | bad)


@pytest.mark.parametrize("name", CONFIGS)
def test_config_prior_matches_reserved_seeds(name):
    """Config'deki öncül, q ve değişim karışımı, ayrılmış seed kümesinden yeniden üretilebilir."""
    spec = importlib.util.spec_from_file_location("cp", ROOT / "scripts" / "compute_prior.py")
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    raw = load_config(ROOT / "configs" / name)
    mean, var, q, event_prob, share = cp.population_stats(raw)
    c = BeliefConfig.from_dict(raw["belief"])
    assert c.prior_mean == pytest.approx(mean, abs=5.1e-5)
    assert c.prior_var == 1.0 > 10 * var  # bilerek geniş (D-047)
    assert float(raw["belief"]["process_var_per_day"]) == pytest.approx(q, abs=5.1e-7)
    assert raw["change"]["event_prob"] == pytest.approx(event_prob, abs=5.1e-5)
    assert raw["change"]["ordinary_share"] == pytest.approx(share, abs=5.1e-5)
