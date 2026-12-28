"""T02c: sürpriz, olay karışımı ve sınırlı komşuluk aktarımı testleri."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from agriswarm.config import load_config
from agriswarm.env import change as change_module
from agriswarm.env.belief import Belief, BeliefConfig
from agriswarm.env.change import ChangeBelief, ChangeConfig, standardized_innovation
from agriswarm.env.field import FieldConfig
from agriswarm.env.forecast import Forecast, filter_forecast
from agriswarm.env.scenario import ONSET, PERSISTENT, ScenarioConfig, generate_parcel, record_history, strip_route
from agriswarm.env.sensor import INSPECTION, SURVEY, MeasurementId, Observation, SensorConfig

ROOT = Path(__file__).resolve().parents[1]
RAW = load_config(ROOT / "configs" / "debug.yaml")
FC, SC = FieldConfig.from_dict(RAW["field"]), ScenarioConfig.from_dict(RAW["scenario"])
SENSOR, PRIOR = SensorConfig.from_dict(RAW["sensor"]), BeliefConfig.from_dict(RAW["belief"])
Q = float(RAW["belief"]["process_var_per_day"])
CFG = ChangeConfig.from_dict(RAW["change"])
GAUSS = replace(CFG, ordinary_share=1.0)  # tek bileşen
FLIGHT = 3


def flat(h=15, w=15, mu=0.2, V=0.006, change=0.001):
    m, v = np.full((h, w), mu), np.full((h, w), V)
    return Forecast(m, v, m.copy(), v + change, np.ones((h, w), dtype=bool))


def obs(y, x, value, var=0.0025, t=0, mode=INSPECTION, drone=0):
    return Observation(MeasurementId(FLIGHT, t, drone, mode, y, x), value, var)


def belief(cfg=CFG, forecast=None):
    return ChangeBelief(forecast or flat(), cfg, FLIGHT)


def surveyed(seed, kind, cfg, fraction=1.0):
    """Debug parselinde bugünkü şerit taramasının ilk kısmı."""
    p = generate_parcel(SC, FC, seed, kind)
    b = ChangeBelief(filter_forecast(record_history(p, SENSOR), PRIOR, Q), cfg, FLIGHT)
    route = strip_route(FC.height, FC.width, 0, 3, False)
    inn = []
    for t, (y, x) in enumerate(route[: int(fraction * len(route))]):
        inn += b.update(p.observe(SENSOR, flight=FLIGHT, t=t, drone=0, mode=SURVEY, y=y, x=x))
    return p, b, inn


# --- config ---


@pytest.mark.parametrize("name", ["debug.yaml", "experiment.yaml"])
def test_config(name):
    c = ChangeConfig.from_dict(load_config(ROOT / "configs" / name)["change"])
    assert (c.corr_length_cells, c.max_neighbors) == (2.0, 16)
    v0, v1 = c.component_vars(0.001)
    assert 0 < v0 < 0.001 < v1
    assert (1 - c.event_prob) * v0 + c.event_prob * v1 == pytest.approx(0.001)


@pytest.mark.parametrize(
    "bad",
    [
        {"corr_length_cells": -1},
        {"corr_length_cells": float("nan")},
        {"max_neighbors": 0},
        {"event_prob": 0},
        {"event_prob": 1},
        {"ordinary_share": 0},
        {"ordinary_share": 1.1},
    ],
)
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        ChangeConfig.from_dict({**RAW["change"], **bad})


# --- sürpriz ---


def test_innovation_hand_computed_and_signed():
    # (0,7 - 0,2) / sqrt(0,04 + 0,0225) = 0,5 / 0,25 = 2
    assert standardized_innovation(0.7, 0.2, 0.04, 0.0225) == pytest.approx(2.0)
    assert standardized_innovation(-0.3, 0.2, 0.04, 0.0225) == pytest.approx(-2.0)


def test_innovation_uses_prediction_before_update():
    b = belief()
    first = b.update([obs(7, 7, 0.7)])[0]
    expected = 0.5 / np.sqrt(0.007 + 0.0025)
    assert first.z == pytest.approx(expected) and first.z_day == pytest.approx(expected)
    # İkinci aynı ölçüm güncel tahmine göre az, dondurulan beklentiye göre hâlâ çok şaşırtıcı
    second = b.update([obs(7, 7, 0.7, t=1)])[0]
    assert abs(second.z) < 0.5 * first.z and second.z_day == pytest.approx(expected)


def test_simultaneous_measurements_share_the_same_reference():
    a, b = obs(7, 7, 0.7), obs(7, 8, 0.7)
    assert [i.z for i in belief().update([a, b])] == [i.z for i in belief().update([b, a])][::-1]


def test_forecast_stays_frozen():
    f = flat()
    b = belief(forecast=f)
    b.update([obs(7, 7, 0.9)])
    assert (f.mu0 == 0.2).all() and np.allclose(f.P0, 0.007)


# --- bağımsız modele geri dönüş ve öncül ---


def test_prior_state_matches_forecast():
    b = belief()
    np.testing.assert_array_equal(b.mean, b.forecast.mu0)
    np.testing.assert_allclose(b.w_var, 0.001)
    np.testing.assert_allclose(b.w_mean, 0)


def test_zero_correlation_single_gaussian_equals_independent_belief():
    p, b, _ = surveyed(42, ONSET, replace(GAUSS, corr_length_cells=0.0))
    ref = Belief.from_maps(b.forecast.mu0, b.forecast.P0, FLIGHT)
    for t, (y, x) in enumerate(strip_route(FC.height, FC.width, 0, 3, False)):
        ref.update(p.observe(SENSOR, flight=FLIGHT, t=t, drone=0, mode=SURVEY, y=y, x=x))
    np.testing.assert_allclose(b.mean, ref.mean, atol=1e-10)
    np.testing.assert_allclose(b.var, ref.var, atol=1e-10)


def test_zero_correlation_leaves_neighbours_untouched():
    b = belief(replace(CFG, corr_length_cells=0.0))
    b.update([obs(7, 7, 0.9)])
    assert b.mean[7, 7] > 0.5
    assert b.mean[7, 8] == 0.2 and b.w_mean[7, 8] == 0


def test_two_component_posterior_hand_computed():
    """Tek hücre: sonuç iki kapalı biçimli Gauss posterior'unun ağırlıklı karışımıdır."""
    b = belief(replace(CFG, corr_length_cells=0.0))
    b.update([obs(7, 7, 0.7)])
    v = CFG.component_vars(0.001)
    S = v + 0.006 + 0.0025
    like = np.array([1 - CFG.event_prob, CFG.event_prob]) * np.exp(-0.25 / (2 * S)) / np.sqrt(S)
    g = like / like.sum()
    assert b.event_prob[7, 7] == pytest.approx(g[1])
    assert b.w_mean[7, 7] == pytest.approx((g * v / S * 0.5).sum())
    assert b.mean[7, 7] == pytest.approx(0.2 + (g * (v + 0.006) / S * 0.5).sum())


# --- olay karışımı (D-013'teki q sorunu) ---


def test_large_jump_is_not_dismissed_but_small_deviation_is():
    big, gauss, small = belief(), belief(GAUSS), belief()
    big.update([obs(7, 7, 0.7)])
    gauss.update([obs(7, 7, 0.7)])
    small.update([obs(7, 7, 0.25)])
    assert big.event_prob[7, 7] > 0.95 and small.event_prob[7, 7] < 2 * CFG.event_prob
    assert big.w_mean[7, 7] > 4 * gauss.w_mean[7, 7]
    assert big.prob_change_above(0.2)[7, 7] > 0.5
    assert gauss.prob_change_above(0.2)[7, 7] < 0.01
    assert small.prob_change_above(0.2)[7, 7] < 0.01


def test_worsening_and_improvement_are_distinguished():
    up, down = belief(), belief(forecast=flat(mu=0.7))
    up.update([obs(7, 7, 0.7)])
    down.update([obs(7, 7, 0.2)])
    np.testing.assert_allclose(up.w_mean, -down.w_mean, atol=1e-12)
    assert down.event_prob[7, 7] == pytest.approx(up.event_prob[7, 7])
    assert down.prob_change_above(0.2)[7, 7] < 0.01


# --- komşuluk ---


def test_neighbour_effect_decays_and_is_bounded():
    b = belief()
    b.update([obs(7, 7, 0.7)])
    row = b.w_mean[7, 7:]
    assert (np.diff(row[:7]) < 0).all() and row[1] > 0.05
    assert (row[7:] == 0).all()  # 3 ilişki uzunluğundan ötesi
    np.testing.assert_allclose(b.w_mean, b.w_mean.T, atol=1e-12)  # yönsüz
    # Komşu, geçmişin ölçüm hatasını devralmaz: varyansı doğrudan ölçülenden büyük
    assert b.var[7, 8] > b.var[7, 7]


def test_noisier_measurement_has_less_effect():
    effect = []
    for var in (0.0025, 0.0225, 0.2):
        b = belief()
        b.update([obs(7, 7, 0.7, var)])
        effect.append((b.w_mean[7, 7], b.w_mean[7, 8]))
    assert (np.diff(np.array(effect), axis=0) < 0).all()


def test_opposite_neighbours_keep_their_own_sign():
    f = flat(mu=0.5)
    b = belief(forecast=f)
    for t in range(4):
        b.update([obs(7, 6, 0.9, t=t), obs(7, 8, 0.1, t=t, drone=1)])
    assert b.mean[7, 6] > 0.75 and b.mean[7, 8] < 0.25


def test_neighbours_do_not_count_as_measured_or_covered():
    b = belief()
    b.update([obs(7, 7, 0.9, 0.0225, mode=SURVEY)])
    assert b.mean[7, 8] != 0.2
    assert b.covered.sum() == 1 and b.count.sum() == 1 and (b.last_t >= 0).sum() == 1


def test_zone_border_has_no_effect():
    """A/B sınırı (7|8) ile bölge içi aynı davranır; drone kimliği de önemsizdir."""
    f = flat(16, 16)
    border, inside = belief(forecast=f), belief(forecast=f)
    border.update([obs(8, 7, 0.7, drone=0)])
    inside.update([obs(8, 6, 0.7, drone=1)])
    np.testing.assert_array_equal(border.w_mean[:, 2:14], inside.w_mean[:, 1:13])


# --- güncelleme tutarlılığı ---


def test_duplicate_adds_nothing():
    b, o = belief(), obs(7, 7, 0.7)
    assert len(b.update([o, o])) == 1
    before = b.mean.copy(), b.var.copy()
    assert b.update([o]) == []
    np.testing.assert_array_equal(b.mean, before[0])
    np.testing.assert_array_equal(b.var, before[1])


def test_conflicting_duplicate_and_wrong_flight_raise():
    b = belief()
    b.update([obs(7, 7, 0.7)])
    with pytest.raises(ValueError):
        b.update([obs(7, 7, 0.6)])
    with pytest.raises(ValueError):
        b.update([Observation(MeasurementId(2, 0, 0, SURVEY, 7, 7), 0.5, 0.02)])


def test_repeated_measurements_equal_one_precise_measurement():
    a, b = belief(), belief()
    a.update([obs(7, 7, 0.6, 0.01, t=0), obs(7, 7, 0.8, 0.01, t=1)])
    b.update([obs(7, 7, 0.7, 0.005)])
    for name in ("mean", "var", "w_mean", "event_prob"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-12)


def test_local_updates_equal_full_batch():
    """Yalnız menzildeki hücreleri yeniden çözmek, hepsini baştan çözmekle aynıdır."""
    p, step, _ = surveyed(3, ONSET, CFG)
    batch = ChangeBelief(step.forecast, CFG, FLIGHT)
    batch.update(step.direct._seen.values())
    for name in ("mean", "var", "w_mean", "w_var", "event_prob"):
        np.testing.assert_allclose(getattr(step, name), getattr(batch, name), atol=1e-10)


def dense_change(b, v):
    """Bütün ölçümlerle tek Gauss kesin çözümü: w ortalaması ve varyansı."""
    f, (h, w) = b.forecast, b.mean.shape
    ys, xs = np.mgrid[0:h, 0:w].reshape(2, -1)
    K = v * np.exp(-((ys[:, None] - ys) ** 2 + (xs[:, None] - xs) ** 2) / (2 * CFG.corr_length_cells**2))
    m = np.flatnonzero(b.count.ravel())
    y, R = np.zeros(h * w), np.zeros(h * w)
    n = np.zeros(h * w)
    for o in b.direct._seen.values():
        i = o.id.y * w + o.id.x
        y[i], R[i], n[i] = y[i] + o.value, o.noise_var, n[i] + 1
    r = (y[m] / n[m]) - f.mu0.ravel()[m]
    S = K[np.ix_(m, m)] + np.diag(f.V.ravel()[m] + R[m] / n[m])
    sol = np.linalg.solve(S, np.c_[r, K[m]])
    return (K[:, m] @ sol[:, 0]).reshape(h, w), (v - np.einsum("im,mi->i", K[:, m], sol[:, 1:])).reshape(h, w)


@pytest.mark.parametrize("neighbors, max_tol, mean_tol", [(16, 0.05, 0.005), (120, 0.002, 0.0005)])
def test_local_solution_against_dense(neighbors, max_tol, mean_tol):
    """Fark komşu sınırından gelir: menzildeki bütün ölçümler alınınca kesin çözüme yakınsar.

    Sınırlar q = 0,000146 için yazıldı; hata değişimin standart sapmasıyla büyüdüğünden onunla ölçeklenir.
    """
    scale = np.sqrt(Q / 0.000146)
    diff = []
    for seed in range(5):
        _, b, _ = surveyed(seed, ONSET, replace(GAUSS, max_neighbors=neighbors))
        mean, var = dense_change(b, Q * SC.interval_days)
        diff.append(np.abs(b.w_mean - mean))
        assert np.abs(b.w_var - var).max() < 0.1 * Q * SC.interval_days
    assert np.max(diff) < max_tol * scale and np.mean(diff) < mean_tol * scale


def test_posterior_is_valid_after_full_survey():
    for kind in (ONSET, PERSISTENT):
        _, b, _ = surveyed(5, kind, CFG)
        assert np.isfinite(b.mean).all() and (b.var > 0).all() and (b.w_var > 0).all()
        assert (b.event_prob >= 0).all() and (b.event_prob <= 1).all()
        p = b.prob_change_above(0.1)
        assert (p >= 0).all() and (p <= 1).all()
        assert (b.prob_change_above(0.3) <= p).all()


# --- yanlış alarm ---


def test_no_change_rarely_looks_like_an_event():
    """Olağan günde sensör gürültüsü seyrek yanlış çağrı üretir."""
    z, p_false = [], []
    for seed in range(20):
        _, b, inn = surveyed(seed, PERSISTENT, CFG)
        z += [i.z for i in inn]
        p_false.append(b.prob_change_above(0.2)[b.count > 0])
    assert np.mean(np.array(z) > 3) < 0.01
    assert np.mean(np.concatenate(p_false) > 0.5) < 0.005


def test_module_does_not_touch_hidden_truth():
    src = Path(change_module.__file__).read_text(encoding="utf-8")
    assert "scenario" not in src and "truth" not in src and "env.field" not in src
