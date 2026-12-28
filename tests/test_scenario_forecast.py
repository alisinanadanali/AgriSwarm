"""T02b: senaryo katmanı, kayıtlı geçmiş ve başlangıç tahmini testleri."""

from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from agriswarm.config import load_config
from agriswarm.env import forecast as forecast_module
from agriswarm.env.belief import Belief, BeliefConfig
from agriswarm.env.field import FieldConfig, generate_field
from agriswarm.env.forecast import Forecast, filter_forecast, last_observation_forecast
from agriswarm.env.scenario import (
    KINDS,
    ONSET,
    PERSISTENT,
    RECOVERY,
    SPLITS,
    TREND,
    History,
    ScenarioConfig,
    generate_parcel,
    record_history,
    split_of,
    strip_route,
    tile_centers,
)
from agriswarm.env.sensor import SURVEY, MeasurementId, Observation, SensorConfig

ROOT = Path(__file__).resolve().parents[1]
RAW = load_config(ROOT / "configs" / "debug.yaml")
FC = FieldConfig.from_dict(RAW["field"])
SC = ScenarioConfig.from_dict(RAW["scenario"])
SENSOR = SensorConfig.from_dict(RAW["sensor"])
PRIOR = BeliefConfig.from_dict(RAW["belief"])
Q = float(RAW["belief"]["process_var_per_day"])
METHODS = [filter_forecast, last_observation_forecast]


def parcel(seed=42, kind=None):
    return generate_parcel(SC, FC, seed, kind)


def tiny(values, days=(0.0, 7.0, 14.0, 21.0), var=0.04):
    """1x1 parsel; values: {uçuş: ölçüm}."""
    obs = tuple(Observation(MeasurementId(f, 0, 0, SURVEY, 0, 0), v, var) for f, v in values.items())
    return History((1, 1), days, obs)


# --- senaryo ---


@pytest.mark.parametrize("name", ["debug.yaml", "experiment.yaml"])
def test_config(name):
    c = ScenarioConfig.from_dict(load_config(ROOT / "configs" / name)["scenario"])
    assert (c.n_past, c.interval_days) == (3, 7.0)
    assert len(c.weights) == 4 and sum(c.weights) == pytest.approx(1.0)


@pytest.mark.parametrize("kind", KINDS)
def test_reproducible_range_and_base(kind):
    a, b = parcel(7, kind), parcel(7, kind)
    np.testing.assert_array_equal(a.truth, b.truth)
    assert record_history(a, SENSOR) == record_history(b, SENSOR)
    assert a.truth.shape == (4, FC.height, FC.width)
    assert a.truth.min() >= 0 and a.truth.max() <= 1
    if kind != RECOVERY:  # iyileşen yama geçmişte taban üstüne eklidir
        np.testing.assert_array_equal(a.truth[0], generate_field(FC, 7).stress)


def test_all_kinds_are_drawn():
    assert {parcel(s).kind for s in range(100)} == set(KINDS)


def test_flights_are_correlated_not_independent():
    other = np.mean([np.abs(parcel(s).truth[0] - parcel(s + 1).truth[0]).mean() for s in range(20)])
    for kind in KINDS:
        same = np.mean([np.abs(parcel(s, kind).true_change).mean() for s in range(20)])
        assert same < 0.5 * other, kind


def test_kind_semantics():
    """Olaylar son aralıktadır; kalıcı türde gerçek değişim küçüktür."""
    lim = SC.natural_change + 1e-12
    for s in range(20):
        assert np.abs(np.diff(parcel(s, PERSISTENT).truth, axis=0)).max() <= lim
        for kind in (ONSET, RECOVERY):
            assert np.abs(np.diff(parcel(s, kind).truth[:-1], axis=0)).max() <= lim
        assert (parcel(s, TREND).truth[-1] - parcel(s, PERSISTENT).truth[-1]).min() >= -1e-12
    onset = [parcel(s, ONSET).true_change.max() for s in range(20)]
    recovery = [parcel(s, RECOVERY).true_change.min() for s in range(20)]
    assert np.median(onset) > 0.2 and np.median(recovery) < -0.1


def test_kinds_are_equally_likely():
    assert SC.weights == (0.25,) * 4
    drawn = [parcel(s).kind for s in range(2000)]
    for k in KINDS:
        assert drawn.count(k) / 2000 == pytest.approx(0.25, abs=0.04)


def test_measurement_is_unbiased():
    """Ölçümde sistematik sapma yok; yalnız onaylı sensör gürültüsü (D-008, D-009) var."""
    r = []
    for s in range(20):
        p = parcel(s)
        r += [o.value - p.truth[o.id.flight, o.id.y, o.id.x] for o in record_history(p, SENSOR).observations]
    assert np.mean(r) == pytest.approx(0.0, abs=4 * 0.15 / np.sqrt(len(r)))
    assert np.std(r) == pytest.approx(0.15, rel=0.03)


def test_splits_disjoint_by_parcel():
    spans = sorted(SPLITS.values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert split_of(42) == "train" and split_of(200_000) == "test" and split_of(900_199) == "prior"
    with pytest.raises(ValueError):
        split_of(500_000)


@pytest.mark.parametrize("n", [3, 8, 12, 16, 40, 60, 80])
def test_tile_centers_cover(n):
    cells = {c + d for c in tile_centers(n, 3) for d in (-1, 0, 1)}
    assert cells == set(range(n))


@pytest.mark.parametrize(
    "bad",
    [
        {"n_past": 0},
        {"interval_days": 0},
        {"natural_change": -1},
        {"patch_amplitude": [0.5, 0.3]},
        {"recovery_fraction": [0.5, 1.5]},
        {"past_route_complete_prob": 1.5},
        {"past_route_fraction": [0.8, 0.5]},
        {"weights": {"onset": 1}},
        {"weights": dict.fromkeys(KINDS, 0)},
    ],
)
def test_invalid_scenario_config(bad):
    with pytest.raises(ValueError):
        ScenarioConfig.from_dict(RAW["scenario"] | bad)


# --- geçmiş kaydı ve sızıntı ---


def full_routes(p):
    return replace(p, route_fraction=np.ones_like(p.route_fraction))


def covered(history):
    seen = np.zeros((3, *history.shape), dtype=bool)
    for o in history.observations:
        seen[o.id.flight, o.id.y, o.id.x] = True
    return seen


def test_complete_routes_cover_field_and_stay_in_zone():
    h = record_history(full_routes(parcel(1)), SENSOR)
    assert covered(h).all()
    assert all((o.id.x >= FC.width // 2) == (o.id.drone == 1) for o in h.observations)


@pytest.mark.parametrize("from_bottom", [False, True])
def test_strip_route_is_continuous(from_bottom):
    r = strip_route(60, 80, 1, 3, from_bottom)
    assert len(set(r)) == len(r) == 20 * 14
    assert r[0][0] == (58 if from_bottom else 1)
    assert max(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(r, r[1:])) == 3


def test_gaps_follow_the_unfinished_route():
    """Yarıda kalan A rotasında ulaşılan üst şeritler var, alt şeritler yok; B etkilenmez."""
    p = full_routes(parcel(1))
    frac, bottom = p.route_fraction.copy(), np.zeros_like(p.route_from_bottom)
    frac[2, 0] = 0.5
    seen = covered(record_history(replace(p, route_fraction=frac, route_from_bottom=bottom), SENSOR))
    half_w, half_h = FC.width // 2, FC.height // 2
    assert seen[2, :half_h, :half_w].all() and not seen[2, half_h:, :half_w].any()
    assert seen[2, :, half_w:].all() and seen[:2].all()


def test_history_is_complete_by_default():
    """D-020: geçmiş uçuşlar temel uçuş gibi tam biter."""
    for name in ("debug.yaml", "experiment.yaml"):
        c = ScenarioConfig.from_dict(load_config(ROOT / "configs" / name)["scenario"])
        assert c.past_route_complete_prob == 1.0
    for kind in KINDS:
        assert all(covered(record_history(parcel(s, kind), SENSOR)).all() for s in range(10))


def test_partial_routes_leave_gaps_in_every_kind():
    cfg = replace(SC, past_route_complete_prob=0.6)
    for kind in KINDS:
        full = [covered(record_history(generate_parcel(cfg, FC, s, kind), SENSOR)).all() for s in range(40)]
        assert 0 < sum(full) < 40


def test_history_exposes_only_allowed_fields():
    assert {f.name for f in fields(History)} == {"shape", "days", "observations"}
    assert {f.name for f in fields(Observation)} == {"id", "value", "noise_var"}
    src = Path(forecast_module.__file__).read_text(encoding="utf-8")
    for hidden in ("Parcel", "truth", "Cluster", "generate_", "route_fraction"):
        assert hidden not in src


@pytest.mark.parametrize("method", METHODS)
def test_today_and_future_do_not_affect_forecast(method):
    p = parcel(3, ONSET)
    truth = p.truth.copy()
    truth[-1] = 1.0 - truth[-1]
    a = method(record_history(p, SENSOR), PRIOR, Q)
    b = method(record_history(replace(p, truth=truth, kind="?"), SENSOR), PRIOR, Q)
    for f in fields(Forecast):
        np.testing.assert_array_equal(getattr(a, f.name), getattr(b, f.name))


def test_history_rejects_todays_measurement():
    with pytest.raises(ValueError):
        tiny({3: 0.5})


# --- tahmin ---


def test_filter_hand_computed():
    """Öncül N(0.2, 0.04), R=0.04, q=0.001, günler 0/7/14/21; ölçüm yalnız 0 ve 2. uçuşta."""
    fc = filter_forecast(tiny({0: 0.6, 2: 0.4}), BeliefConfig(0.2, 0.04), 0.001)
    # 0. uçuş: m=0.4, V=0.02; 14 gün sonra V=0.034
    V = 1 / (1 / 0.034 + 1 / 0.04)
    assert fc.V[0, 0] == pytest.approx(V)
    assert fc.mu0[0, 0] == pytest.approx(V * (0.4 / 0.034 + 0.4 / 0.04))
    assert fc.P0[0, 0] == pytest.approx(V + 0.007)


def test_last_observation_hand_computed():
    fc = last_observation_forecast(tiny({0: 0.6, 1: 0.3}), BeliefConfig(0.2, 0.04), 0.001)
    assert fc.mu0[0, 0] == 0.3
    assert fc.V[0, 0] == pytest.approx(0.04 + 0.007)
    assert fc.P0[0, 0] == pytest.approx(0.04 + 0.014)


@pytest.mark.parametrize("method", METHODS)
def test_uncertainty_grows_with_age(method):
    p0 = [method(tiny({f: 0.5}), PRIOR, 0.001).P0[0, 0] for f in (2, 1, 0)]
    assert p0[0] < p0[1] < p0[2]


@pytest.mark.parametrize("method", METHODS)
def test_same_today_different_history_different_deviation(method):
    y = 0.7
    low = y - method(tiny({0: 0.1, 1: 0.1, 2: 0.1}), PRIOR, Q).mu0[0, 0]
    high = y - method(tiny({0: 0.7, 1: 0.7, 2: 0.7}), PRIOR, Q).mu0[0, 0]
    assert low > high + 0.2


@pytest.mark.parametrize("method", METHODS)
def test_missing_history_returns_to_wide_prior(method):
    fc = method(tiny({}), PRIOR, Q)
    assert not fc.measured.any()
    assert fc.mu0[0, 0] == PRIOR.prior_mean
    assert fc.P0[0, 0] == pytest.approx(PRIOR.prior_var + 7 * Q)
    assert fc.P0[0, 0] > filter_forecast(tiny({2: 0.5}), PRIOR, Q).P0[0, 0]


def test_history_does_not_count_as_todays_survey():
    fc = filter_forecast(record_history(parcel(2, PERSISTENT), SENSOR), PRIOR, Q)
    b = Belief.from_maps(fc.mu0, fc.P0, flight=3)
    assert not b.covered.any() and (b.count == 0).all() and (b.last_t == -1).all()
    b.mean[0, 0] = 9.0  # dondurulmuş beklenti sonraki güncellemeden etkilenmez
    assert fc.mu0[0, 0] != 9.0


@pytest.mark.parametrize("q", [-1.0, float("nan")])
def test_invalid_q(q):
    with pytest.raises(ValueError):
        filter_forecast(tiny({0: 0.5}), PRIOR, q)
