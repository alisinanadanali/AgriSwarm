"""T03a: hareket, batarya, çakışma ve dönüş testleri."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from agriswarm.config import load_config
from agriswarm.env.drone import (
    LANDED,
    MOVES,
    Action,
    DroneConfig,
    Flight,
    Task,
    bases,
    distance,
    follow,
    home_tasks,
)
from agriswarm.env.scenario import strip_route
from agriswarm.env.sensor import INSPECTION, SURVEY

ROOT = Path(__file__).resolve().parents[1]
CFG = DroneConfig.from_dict(load_config(ROOT / "configs" / "debug.yaml")["drone"])
H, W = 12, 16
N, S, E, W_, SV, IN, WT, RT = Action


def flight(h=H, w=W):
    return Flight(h, w, CFG, 3)


def place(f, i, pos):
    """Drone'u test için bir hücreye koy; bataryaya dokunmaz."""
    f.drones[i].pos = pos


def fly(f, plans):
    """Planları sonuna kadar uçur; (çekimler, engellenme sayısı)."""
    plans = [list(p) for p in plans]
    shots, n_blocked = [], 0
    while not f.done:
        new, blocked = f.step([follow(f, i, plans[i]) for i in (0, 1)])
        for s in new:
            assert plans[s.drone].pop(0) == Task(s.mode, s.y, s.x)
        shots += new
        n_blocked += len(blocked)
    return shots, n_blocked


def covered_by(shots, drone, h, w):
    m = np.zeros((h, w), dtype=bool)
    for s in shots:
        if s.drone == drone and s.mode == SURVEY:
            m[s.y - 1 : s.y + 2, s.x - 1 : s.x + 2] = True
    return m


# --- ayar ve rota ---


@pytest.mark.parametrize("name", ["debug.yaml", "experiment.yaml"])
def test_config_values(name):
    c = DroneConfig.from_dict(load_config(ROOT / "configs" / name)["drone"])
    assert (c.move, c.survey, c.inspection, c.wait, c.inspection_steps) == (1, 1, 3, 1, 2)
    assert c.inspectors == (1,)  # yalnız B (D-054)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_config_rejects(bad):
    with pytest.raises(ValueError):
        DroneConfig.from_dict({"energy": dict(move=bad, survey=1, inspection=3, wait=1), "inspection_steps": 2, "inspectors": [1]})


@pytest.mark.parametrize("bad", [[2], [1, 0], [1, 1]])
def test_config_rejects_unknown_inspectors(bad):
    raw = load_config(ROOT / "configs" / "debug.yaml")["drone"]
    with pytest.raises(ValueError):
        DroneConfig.from_dict({**raw, "inspectors": bad})


def test_routes_mirror_each_other():
    a, b = (home_tasks(60, 80, i, 3) for i in (0, 1))
    assert [(t.y, 79 - t.x) for t in a] == [(t.y, t.x) for t in b]
    assert (a[0].y, a[0].x) == (1, 38) and bases(80) == ((0, 39), (0, 40))


def test_mirroring_is_off_by_default():
    assert strip_route(H, W, 0, 3, False)[0] == (1, 1)
    assert strip_route(H, W, 1, 3, False)[0] == (1, 9)


# --- temel uçuş ---


@pytest.mark.parametrize("h, w, energy", [(12, 16, 54), (60, 80, 1138)])
def test_baseline_covers_zone_and_uses_whole_battery(h, w, energy):
    f = flight(h, w)
    assert [d.battery for d in f.drones] == [energy, energy]
    shots, n_blocked = fly(f, [home_tasks(h, w, i, 3) for i in (0, 1)])
    assert n_blocked == 0 and f.t == energy
    assert [d.battery for d in f.drones] == [0, 0]
    left = np.arange(w) < w // 2
    for i, zone in enumerate((left, ~left)):
        assert (covered_by(shots, i, h, w) == zone).all()


# --- maliyetler ---


@pytest.mark.parametrize("action, energy", [(S, 1), (SV, 1), (WT, 1)])
def test_single_step_costs(action, energy):
    f = flight()
    f.step([action, WT])
    assert f.drones[0].battery == 54 - energy and f.t == 1


def test_inspection_takes_two_steps_and_three_units():
    f = flight()
    assert f.step([WT, IN])[0] == []
    assert f.valid_actions(1) == [IN]
    shots, _ = f.step([WT, IN])
    assert [(s.t, s.drone, s.mode, s.y, s.x) for s in shots] == [(1, 1, INSPECTION, 0, 8)]
    assert f.drones[1].battery == 51
    assert SV in f.valid_actions(1)


def test_only_the_drone_with_the_sensor_inspects():
    f = flight()
    assert IN not in f.valid_actions(0) and IN in f.valid_actions(1)
    with pytest.raises(ValueError):
        f.step([IN, WT])
    both = Flight(H, W, replace(CFG, inspectors=(0, 1)), 3)  # özdeş drone kontrolü
    assert IN in both.valid_actions(0) and IN in both.valid_actions(1)


def test_detour_costs_own_coverage():
    """Her ek harcama, planın sonundan taranmadan kalan yer olarak çıkar."""
    home = [home_tasks(H, W, i, 3) for i in (0, 1)]
    f = flight()
    extra = [Task(INSPECTION, home[1][2].y, home[1][2].x)] * 2  # 6 birim
    shots, _ = fly(f, [home[0], home[1][:3] + extra + home[1][3:]])
    assert f.done and covered_by(shots, 1, H, W).sum() < H * W // 2
    assert covered_by(shots, 0, H, W).sum() == H * W // 2


def test_survey_allowed_in_other_zone():
    f = flight()
    place(f, 0, (5, 12))
    shots, _ = f.step([SV, WT])
    assert (shots[0].drone, shots[0].y, shots[0].x) == (0, 5, 12)


# --- geçerli eylemler ---


def test_grid_edges_and_other_base():
    f = flight()
    assert N not in f.valid_actions(0)
    assert E not in f.valid_actions(0)  # (0, 8) diğer üs
    assert W_ not in f.valid_actions(1)
    place(f, 0, (0, 0))
    assert N not in f.valid_actions(0) and W_ not in f.valid_actions(0)
    place(f, 1, (11, 15))
    assert S not in f.valid_actions(1) and E not in f.valid_actions(1)


@pytest.mark.parametrize(
    "spare, allowed",
    [
        (0, {RT}),
        (1, {N, E, SV, WT, RT}),
        (2, {N, S, E, W_, SV, WT, RT}),
        (3, {N, S, E, W_, SV, IN, WT, RT}),
    ],
)
def test_battery_limits(spare, allowed):
    f = flight()
    place(f, 0, (5, 3))  # üs (0, 7): kuzey ve doğu yaklaştırır
    f.drones[0].battery = 9 + spare
    assert set(f.valid_actions(0)) == allowed - {IN}  # A'da sensör yok
    place(f, 1, (5, 4))  # üs (0, 8)
    f.drones[1].battery = 9 + spare
    assert set(f.valid_actions(1)) == allowed


def test_mask_ignores_other_drone_position():
    f = flight()
    place(f, 0, (5, 5))
    before = f.valid_actions(0)
    place(f, 1, (5, 6))
    assert f.valid_actions(0) == before


def test_invalid_action_changes_nothing():
    f = flight()
    with pytest.raises(ValueError):
        f.step([S, W_])
    assert f.t == 0 and f.drones[0].pos == (0, 7) and f.drones[0].battery == 54
    with pytest.raises(ValueError):
        f.step([None, WT])


# --- çakışma ---


@pytest.mark.parametrize("batteries, blocked", [((40, 41), [1]), ((41, 40), [0]), ((40, 40), [1])])
def test_the_drone_with_less_battery_goes_first(batteries, blocked):
    """Hedef (5, 7) sol yarıda: eşitlikte A geçer, yoksa bataryası az olan (D-045)."""
    f = flight()
    place(f, 0, (5, 6))
    place(f, 1, (5, 8))
    for d, b in zip(f.drones, batteries):
        d.battery = b
    assert f.step((E, W_))[1] == blocked


@pytest.mark.parametrize("y, a, b, acts, blocked", [
    (5, 6, 8, (E, W_), [1]),  # hedef (5, 7) A'nın bölgesi: B bekler
    (5, 7, 9, (E, W_), [0]),  # hedef (5, 8) B'nin bölgesi: A bekler
    (5, 7, 8, (E, W_), [0, 1]),  # yer değiştirme
    (5, 7, 8, (E, SV), [0]),  # duran drone'un hücresi
    (5, 7, 8, (E, E), []),  # boşalan hücreye takip
    (5, 7, 8, (E, RT), []),  # dönen drone hücreyi boşaltır
])
def test_conflicts(y, a, b, acts, blocked):
    f = flight()
    place(f, 0, (y, a))
    place(f, 1, (y, b))
    _, got = f.step(acts)
    assert got == blocked
    assert f.drones[0].pos == (y, a if 0 in blocked else a + 1)
    assert f.drones[0].battery == 53
    assert f.drones[0].pos != f.drones[1].pos or acts[1] == RT


def test_inspecting_drone_blocks_both_steps():
    f = flight()
    place(f, 0, (5, 7))
    place(f, 1, (5, 8))
    assert f.step([E, IN])[1] == [0]
    assert f.step([E, IN])[1] == [0]
    assert f.step([E, S])[1] == []


# --- dönüş ---


def test_return_is_final_and_never_blocked():
    f = flight()
    place(f, 0, (5, 5))
    place(f, 1, (5, 6))  # A'nın dönüş yolunda
    f.drones[0].battery = 7
    assert f.valid_actions(0) == [RT]
    for _ in range(7):
        assert f.valid_actions(0) == [RT]
        assert f.step([RT, WT])[1] == []
    assert f.drones[0].status == LANDED and f.drones[0].battery == 0
    assert f.valid_actions(0) == []


def test_return_does_not_cross_other_base():
    f = flight()
    place(f, 0, (3, 12))
    seen = []
    while f.drones[0].status != LANDED:
        f.step([RT, WT])
        seen.append(f.drones[0].pos)
    assert bases(W)[1] not in seen and len(seen) == 8


def test_landing_at_base_is_free():
    f = flight()
    f.step([RT, RT])
    assert f.done and f.drones[0].battery == 54


@pytest.mark.parametrize("seed", range(60))
def test_random_valid_flights_always_land(seed):
    """Dar alanda rastgele geçerli eylemler: dönüş güvenli, çalışma irtifasında çarpışma yok."""
    rng = np.random.default_rng(seed)
    f = flight(6, 8)
    start = [d.battery for d in f.drones]
    while not f.done:
        acts = []
        for i in (0, 1):
            v = f.valid_actions(i)
            if len(v) > 1 and rng.random() < 0.98:
                v = v[:-1]  # gönüllü dönüş seyrek olsun, batarya sınırı zorlansın
            acts.append(v[rng.integers(len(v))] if v else None)
        old = [d.pos for d in f.drones]
        f.step(acts)
        for d, p in zip(f.drones, old):
            assert 0 <= d.pos[0] < 6 and 0 <= d.pos[1] < 8 and distance(d.pos, p) <= 1
            assert d.battery >= distance(d.pos, d.base)
        if all(d.status == "working" for d in f.drones):
            a, b = (d.pos for d in f.drones)
            assert a != b and (a, b) != (old[1], old[0])
        assert f.t <= max(start) + 1
    assert all(d.status == LANDED and d.pos == d.base for d in f.drones)


def test_module_does_not_touch_hidden_state():
    src = (ROOT / "src/agriswarm/env/drone.py").read_text(encoding="utf-8")
    for hidden in ("generate_", "truth", "measure(", "kind"):
        assert hidden not in src
    assert len(MOVES) == 4
