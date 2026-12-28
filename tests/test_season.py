"""T03b: sonu olmayan uçuş dizisi, uçuşlar arası hafıza ve eksikten başlayan rota."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from agriswarm.config import load_config
from agriswarm.env.belief import BeliefConfig
from agriswarm.env.drone import (
    DroneConfig,
    Flight,
    Task,
    bases,
    flight_energy,
    follow,
    gap_first_route,
    home_tasks,
    start_at_gap,
)
from agriswarm.env.field import FieldConfig, generate_field
from agriswarm.env.forecast import FlightMemory, filter_forecast
from agriswarm.env.scenario import KINDS, ONSET, PERSISTENT, RECOVERY, History, ScenarioConfig, Season
from agriswarm.env.sensor import INSPECTION, SURVEY, MeasurementId, Observation, SensorConfig

ROOT = Path(__file__).resolve().parents[1]
RAW = load_config(ROOT / "configs" / "debug.yaml")
FC = FieldConfig.from_dict(RAW["field"])
SC = ScenarioConfig.from_dict(RAW["scenario"])
SENSOR = SensorConfig.from_dict(RAW["sensor"])
PRIOR = BeliefConfig.from_dict(RAW["belief"])
DC = DroneConfig.from_dict(RAW["drone"])
Q = float(RAW["belief"]["process_var_per_day"])
H, W = FC.height, FC.width


def season(seed=1, only=None):
    cfg = SC if only is None else replace(SC, weights=tuple(float(k == only) for k in KINDS))
    return Season(cfg, FC, seed)


def ob(flight, y, x, mode=SURVEY, value=0.3, t=0):
    return Observation(MeasurementId(flight, t, 0, mode, y, x), value, 0.0225)


# --- tarla ---


def test_season_starts_from_base_and_is_reproducible():
    a, b, c = season(3), season(3), season(4)
    np.testing.assert_array_equal(a.truth, generate_field(FC, 3).stress)
    for _ in range(10):
        a.advance(), b.advance(), c.advance()
    np.testing.assert_array_equal(a.truth, b.truth)
    assert not np.array_equal(a.truth, c.truth)
    assert a.day == 10 * SC.interval_days


def test_onsets_keep_occurring():
    s, kinds, worst = season(), [], []
    for _ in range(200):
        old = s.truth
        s.advance()
        kinds.append(s.kind)
        if s.kind == ONSET:
            worst.append((s.truth - old).max())
    for part in (kinds[:100], kinds[100:]):
        assert set(part) == set(KINDS)
    assert np.median(worst) > 0.2


def test_stress_stays_in_range_without_piling_up():
    early, late = [], []
    for seed in range(30):
        s = season(seed)
        for f in range(1, 61):
            s.advance()
            assert 0 <= s.truth.min() and s.truth.max() <= 1
            (early if 10 <= f <= 20 else late if f >= 50 else []).append(s.truth.mean())
    assert np.mean(late) == pytest.approx(np.mean(early), abs=0.03)


def test_kind_effects():
    p = season(5, PERSISTENT)
    p.advance()
    assert np.abs(p.truth - p.base).max() <= SC.natural_change + 1e-12
    r = season(5, RECOVERY)
    r.truth = np.clip(r.base + 0.4, 0, 1)
    before = (r.truth - r.base).mean()
    r.advance()
    assert (r.truth - r.base).mean() < 0.6 * before


def test_observe_reads_today():
    s = season()
    s.advance()
    got = s.observe(SENSOR, t=4, drone=1, mode=SURVEY, y=5, x=5)
    assert len(got) == 9 and {o.id.flight for o in got} == {1}


# --- hafıza ---


def test_memory_matches_batch_filter():
    s = season(8)
    mem, obs, days = FlightMemory((H, W), PRIOR, Q), [], []
    for f in range(4):
        today = [o for x in (1, 4, 9) for o in s.observe(SENSOR, t=x, drone=0, mode=SURVEY, y=1 + 2 * f, x=x)]
        mem.absorb(f, s.day, today)
        obs += today
        days.append(s.day)
        s.advance()
    a = mem.forecast(s.day)
    b = filter_forecast(History((H, W), (*days, s.day), tuple(obs)), PRIOR, Q)
    for name in ("m", "V", "mu0", "P0", "measured"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_missed_counts_flights_since_last_survey():
    mem = FlightMemory((1, 3), PRIOR, Q)
    mem.absorb(0, 0.0, [ob(0, 0, 0), ob(0, 0, 1)])
    assert mem.missed.tolist() == [[0, 0, 1]]
    mem.absorb(1, 7.0, [ob(1, 0, 0), ob(1, 0, 1, mode=INSPECTION)])  # Inspection tarama sayılmaz
    assert mem.missed.tolist() == [[0, 1, 2]]
    mem.absorb(2, 14.0, [ob(2, 0, 2)])
    assert mem.missed.tolist() == [[1, 2, 0]]


def test_memory_rejects_wrong_order():
    mem = FlightMemory((1, 1), PRIOR, Q)
    with pytest.raises(ValueError):
        mem.forecast(0.0)
    with pytest.raises(ValueError):
        mem.absorb(1, 7.0, [])
    mem.absorb(0, 0.0, [])
    with pytest.raises(ValueError):
        mem.absorb(1, 0.0, [])
    with pytest.raises(ValueError):
        mem.forecast(0.0)


def test_forecast_is_a_snapshot():
    mem = FlightMemory((1, 1), PRIOR, Q)
    mem.absorb(0, 0.0, [ob(0, 0, 0)])
    fc = mem.forecast(7.0)
    before = fc.m.copy()
    mem.absorb(1, 7.0, [ob(1, 0, 0, value=0.9)])
    np.testing.assert_array_equal(fc.m, before)


# --- rota başlangıcı ---


def gap(tasks, idx, value=1):
    v = np.zeros((60, 80), dtype=int)
    for i in idx:
        t = tasks[i]
        v[t.y - 1 : t.y + 2, t.x - 1 : t.x + 2] = value
    return v


HOME = home_tasks(60, 80, 1, 3)  # şerit başına 14 çekim


def test_no_gap_keeps_baseline():
    assert start_at_gap(HOME, np.zeros((60, 80)), 3) == HOME


@pytest.mark.parametrize("first, last", [(100, 105), (100, 114), (240, 280)])
def test_starts_at_beginning_of_gap_and_only_start_changes(first, last):
    got = start_at_gap(HOME, gap(HOME, range(first, last)), 3)
    assert got == HOME[first:] + HOME[:first]


def test_densest_gap_wins_over_first_and_age_adds_weight():
    v = gap(HOME, range(20, 24)) + gap(HOME, range(150, 160))
    assert start_at_gap(HOME, v, 3)[0] == HOME[150]
    v = gap(HOME, range(20, 24), value=5) + gap(HOME, range(150, 160))
    assert start_at_gap(HOME, v, 3)[0] == HOME[20]


def test_gap_in_other_zone_is_ignored():
    v = np.zeros((60, 80))
    v[30:40, :40] = 1
    assert start_at_gap(HOME, v, 3) == HOME


# --- zincir ---


@pytest.mark.parametrize("name", ["debug.yaml", "experiment.yaml"])
def test_every_missed_cell_is_scanned_next_flight(name):
    """Eksik bırakan bir uçuştan sonra zincir: her eksik hücre bir sonraki uçuşta taranır."""
    raw = load_config(ROOT / "configs" / name)
    h, w = raw["field"]["height"], raw["field"]["width"]
    home = [home_tasks(h, w, i, 3) for i in (0, 1)]
    missed = np.zeros((h, w), dtype=int)
    totals = []
    for f in range(18):
        fl = Flight(h, w, DC, 3)
        plans = [start_at_gap(t, missed, 3) for t in home]
        if f == 1:  # B 24 enerjilik incelemeyle taramasından feragat eder
            plans[1] = [Task(INSPECTION, home[1][0].y, home[1][0].x)] * 8 + plans[1]
        seen = np.zeros((h, w), dtype=bool)
        while not fl.done:
            for s in fl.step([follow(fl, i, plans[i]) for i in (0, 1)])[0]:
                plans[s.drone].pop(0)
                if s.mode == SURVEY:
                    seen[s.y - 1 : s.y + 2, s.x - 1 : s.x + 2] = True
        assert all(d.pos == d.base and d.battery >= 0 for d in fl.drones)
        assert seen[missed > 0].all()
        missed = np.where(seen, 0, missed + 1)
        totals.append(int(missed.sum()))
    assert totals[0] == 0 and totals[1] > 0 and totals[-1] == 0
    assert (missed[:, : w // 2] == 0).all()


# --- yön seçimi (T07) ---


def test_route_direction_follows_the_gap():
    h, w = 60, 80
    for i in (0, 1):
        tasks, base = home_tasks(h, w, i, 3), bases(w)[i]
        cap = flight_energy(base, tasks, DC)
        route = lambda m: gap_first_route(tasks, m, base, cap, DC, 3)  # noqa: E731
        missed = np.zeros((h, w), dtype=int)
        assert route(missed) == tasks  # eksik yoksa temel uçuş
        missed[54:, i * 40 : (i + 1) * 40] = 1  # rotanın sonu
        r = route(missed)
        assert r == tasks[::-1] and flight_energy(base, r, DC) == cap  # tam tur, ek enerji yok
        missed[:] = 0
        missed[:6, i * 40 : (i + 1) * 40] = 1
        assert route(missed) == tasks
