"""T04: yerel gözlem, yayın, yardım çağrısı ve merkezi state."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from agriswarm.config import load_config
from agriswarm.env.belief import BeliefConfig
from agriswarm.env.change import ChangeConfig
from agriswarm.env.drone import LANDED, Action, DroneConfig, Flight, follow, home_tasks
from agriswarm.env.field import FieldConfig
from agriswarm.env.forecast import FlightMemory
from agriswarm.env.observation import (
    CENTRAL_LAYERS,
    COARSE_LAYERS,
    VECTOR_FIELDS,
    WINDOW_LAYERS,
    ObservationConfig,
    TeamInfo,
    strip_steps,
)
from agriswarm.env.sensor import SensorConfig, measure

ROOT = Path(__file__).resolve().parents[1]
RAWS = {n: load_config(ROOT / "configs" / f"{n}.yaml") for n in ("debug", "experiment")}
FP = 3
E, S, SV, IN, WT = Action.EAST, Action.SOUTH, Action.SURVEY, Action.INSPECT, Action.WAIT
F = {name: i for i, name in enumerate(VECTOR_FIELDS)}
WL = {name: i for i, name in enumerate(WINDOW_LAYERS)}


class World:
    """Elle verilen gizli haritayla bir uçuş."""

    def __init__(self, truth=None, name="debug", missed=None, **obs_cfg):
        raw = RAWS[name]
        fc, belief = FieldConfig.from_dict(raw["field"]), raw["belief"]
        shape = (fc.height, fc.width)
        self.truth = np.full(shape, 0.15) if truth is None else truth
        self.sensor = SensorConfig.from_dict(raw["sensor"])
        self.flight = Flight(*shape, DroneConfig.from_dict(raw["drone"]), FP)
        memory = FlightMemory(shape, BeliefConfig.from_dict(belief), float(belief["process_var_per_day"]))
        memory.absorb(0, 0.0, [])
        cfg = replace(ObservationConfig.from_dict(raw["observation"]), **obs_cfg)
        missed = np.zeros(shape, dtype=int) if missed is None else missed
        self.info = TeamInfo(
            self.flight, 1, memory.forecast(7.0), missed, ChangeConfig.from_dict(raw["change"]), cfg, FP
        )

    def step(self, a, b, calls=(None, None)):
        shots, _ = self.flight.step([a, b])
        obs = [o for s in shots for o in measure(self.truth, self.sensor, seed=5, flight=1, **s._asdict())]
        return self.info.advance(self.flight, shots, obs, calls)

    def obs(self, i):
        return self.info.actor_obs(i, self.flight.drones[i])


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def called(**kw):
    """A sınırda Survey yapar (t=1), çağırır (t=2). Son: t=3 kararı."""
    w = World(**kw)
    w.step(S, WT)
    inn, _ = w.step(SV, WT)
    call = w.info.make_call(0, max(inn, key=lambda i: i.z))
    before = w.obs(1)
    w.step(WT, WT, (call, None))
    return w, call, before


# --- boyut ve içerik ---


def test_shapes_do_not_depend_on_field_size_or_position():
    for name in RAWS:
        w = World(name=name)
        for _ in range(4):
            for i in (0, 1):
                o = w.obs(i)
                assert o.window.shape == (len(WINDOW_LAYERS), 13, 13)
                assert o.coarse.shape == (len(COARSE_LAYERS), 6, 8)
                assert o.vector.shape == (len(VECTOR_FIELDS),)
                assert all(a.dtype == np.float32 and np.isfinite(a).all() for a in o)
            w.step(S, S)
        c = w.info.central_state(w.flight)
        assert c.maps.shape == (len(CENTRAL_LAYERS), *w.truth.shape)


def test_window_is_centred_and_empty_outside_the_field():
    missed = np.zeros((12, 16), dtype=int)
    missed[1, 7] = 3  # A'nın üssünün (0, 7) bir altı
    o = World(missed=missed).obs(0)
    assert o.window[WL["missed"], 7, 6] == pytest.approx(0.75)
    assert (o.window[WL["missed"]] > 0).sum() == 1
    assert not o.window[:, :6].any()  # tarlanın üstü
    assert o.window[WL["in_grid"], 6:].all()
    # (1, 7): 2 x 2'lik bloklarda satır 0, sütun 3
    assert o.coarse[COARSE_LAYERS.index("missed"), 0, 3] == pytest.approx(0.75 / 4)


def test_vector_matches_hand_values():
    w = World()
    w.step(S, S)
    w.step(SV, WT)
    v = w.obs(0).vector
    assert v[F["y"]] == pytest.approx(1 / 11) and v[F["x"]] == pytest.approx(7 / 15)
    assert v[F["battery"]] == pytest.approx(52 / 54)
    assert v[F["home_distance"]] == pytest.approx(1 / 54)
    assert v[F["unscanned"]] == pytest.approx(1 - 9 / 192)
    assert v[F["other_battery"]] == pytest.approx(52 / 54)
    assert v[F["other_dy"]] == 0 and v[F["other_dx"]] == pytest.approx(1 / 15)
    assert v[F["other_working"]] == 1 and not v[F["call"] :].any()


# --- sızıntı ---


def test_hidden_truth_does_not_reach_an_actor_before_it_is_measured():
    """A'nın bölgesi iki dünyada farklı: B'nin girdisi hep aynı, A'nınki ölçünce ayrılır."""
    other = np.full((12, 16), 0.15)
    other[:, :8] = 0.9
    a, b = World(), World(other)
    plans = [home_tasks(12, 16, i, FP) for i in (0, 1)]
    differed = False
    while not a.flight.done:
        assert same(a.obs(1), b.obs(1))
        if not a.info.views[0].belief.covered.any():
            assert same(a.obs(0), b.obs(0))
        differed |= not same(a.obs(0), b.obs(0))
        acts = [follow(a.flight, i, plans[i]) for i in (0, 1)]
        for i in (0, 1):
            if acts[i] in (SV, IN):
                plans[i] = plans[i][1:]
        a.step(*acts), b.step(*acts)
    assert differed
    assert not np.array_equal(a.info.central.mean, b.info.central.mean)


def test_other_drones_undelivered_state_is_not_visible():
    """Diğerinin o anki gerçek durumu değişse de girdi değişmez; yalnız mesaj değiştirir."""
    w = World()
    before = w.obs(0)
    w.flight.drones[1].pos, w.flight.drones[1].battery = (9, 12), 7
    assert same(before, w.obs(0))


def test_central_map_is_not_in_actor_input():
    w = World()
    w.step(S, S)
    before = w.obs(0)
    w.info.central._wm[:] = 9.0
    w.info.central.direct.covered[:] = True
    assert same(before, w.obs(0))


# --- yayın ---


def test_scan_notice_marks_cells_without_adding_knowledge():
    w = World()
    w.step(S, S)
    w.step(WT, SV)  # B (1, 8): x 7-9
    v = w.info.views[0]
    want = np.zeros((12, 16), dtype=bool)
    want[0:3, 7:10] = True
    np.testing.assert_array_equal(v.scanned, want)
    assert not v.belief.covered.any() and not v.belief.count.any()
    np.testing.assert_array_equal(v.belief.mean, v.belief.forecast.mu0)
    np.testing.assert_array_equal(v.belief.var, v.belief.forecast.P0)


def test_inspection_is_not_announced_as_scanned():
    w = World()
    w.step(WT, IN)
    w.step(WT, IN)
    assert w.info.central.count.sum() == 1
    assert not w.info.views[0].scanned.any()


def test_position_and_status_arrive_after_the_delay():
    w = World(delay_steps=3)
    w.step(WT, S)
    for _ in range(2):
        assert w.info.views[0].other.pos == (0, 8)
        w.step(WT, WT)
    assert w.info.views[0].other.pos == (1, 8)

    w = World()
    w.step(WT, Action.RETURN)
    assert w.info.views[0].other.status == LANDED
    assert w.obs(0).vector[F["other_landed"]] == 1


def test_cut_link_leaves_the_other_view_untouched():
    w, _, _ = called(delay_steps=10**6)
    v = w.info.views[1]
    assert not v.scanned.any() and v.call(w.flight.t) is None and v.other.pos == (0, 7)
    assert w.info.central.covered.any()


# --- çağrı ---


def test_call_is_seen_one_step_after_sending():
    w, call, before = called()
    assert before.vector[F["call"]] == 0
    assert w.info.views[1].call(3) == call and (call.event.t, call.t) == (1, 2)
    v = w.obs(1).vector
    y, x = w.flight.drones[1].pos
    assert v[F["call"]] == 1
    assert v[F["call_dy"]] == pytest.approx((call.event.y - y) / 11)
    assert v[F["call_dx"]] == pytest.approx((call.event.x - x) / 15)
    assert v[F["call_z"]] == pytest.approx(call.z)
    assert v[F["call_event_prob"]] == pytest.approx(call.event_prob)
    assert v[F["call_age"]] == pytest.approx(2 / 22)
    assert v[F["call_time_left"]] == pytest.approx(21 / 22)
    assert w.obs(0).vector[F["own_call_time_left"]] == pytest.approx(21 / 22)
    assert w.obs(0).vector[F["call"]] == 0


def test_call_carries_its_shot_and_nothing_else():
    """B'nin haritası, çağrılan çekimi kendisi almış gibi olur; ortak harita değişmez (D-043)."""
    w = World()
    w.step(S, WT)
    w.step(SV, WT)
    w.step(S, WT), w.step(S, WT), w.step(S, WT)
    inn, _ = w.step(SV, WT)  # yalnız bu çekim çağrılacak
    a, b = (v.belief for v in w.info.views)
    call, central = w.info.make_call(0, inn[0]), w.info.central.mean.copy()
    assert {o.id.t for o in call.shot} == {call.event.t} and len(call.shot) == 9
    assert not b.count.any()  # çağrıdan önce hiçbir ölçüm geçmez
    w.step(WT, WT, (call, None))
    want = np.zeros((12, 16), dtype=int)
    want[3:6, 6:9] = 1
    np.testing.assert_array_equal(b.count, want)
    np.testing.assert_array_equal(b.direct.mean[want > 0], a.direct.mean[want > 0])
    np.testing.assert_array_equal(w.info.central.mean, central)
    seen = b.mean.copy()
    w.info.views[1].receive(call, FP)  # aynı çağrı yeniden gelirse sayılmaz
    np.testing.assert_array_equal(b.count, want)
    np.testing.assert_array_equal(b.mean, seen)


def test_replaced_calls_still_deliver_their_measurements():
    w, old, _ = called()
    w.step(S, WT), w.step(S, WT), w.step(S, WT)
    inn, _ = w.step(SV, WT)
    w.step(WT, WT, (w.info.make_call(0, inn[0]), None))
    assert w.info.views[1].call(w.flight.t).event == inn[0].id != old.event
    assert w.info.views[1].belief.count.sum() == 18


def test_a_call_carries_a_single_cell_after_an_inspection():
    w = World()
    w.step(WT, IN)
    _, inn = w.step(WT, IN)
    w.step(WT, WT, (None, w.info.make_call(1, inn[0])))
    b = w.info.views[0].belief
    assert b.count.sum() == 1 and not b.covered.any()


def test_call_expires():
    w, call, _ = called()
    assert call.expires == 2 + 22
    while w.flight.t < call.expires:
        w.step(WT, WT)
    assert w.obs(1).vector[F["call"]] == 1
    w.step(WT, WT)
    assert not w.obs(1).vector[F["call"] : F["call_time_left"] + 1].any()
    assert w.obs(0).vector[F["own_call_time_left"]] == 0


def test_new_call_replaces_the_old_one():
    w, old, _ = called()
    inn, _ = w.step(SV, WT)
    new = w.info.make_call(0, inn[0])
    w.step(WT, WT, (new, None))
    assert w.info.views[1].call(w.flight.t) == new != old


def test_calls_need_an_own_past_measurement_and_the_current_step():
    w = World()
    w.step(S, S)
    a, b = w.step(SV, WT)
    with pytest.raises(ValueError):
        w.info.make_call(1, a[0])  # B, A'nın ölçümü için çağıramaz
    with pytest.raises(ValueError):
        w.info.make_call(0, a[0]._replace(id=a[0].id._replace(t=9)))  # alınmamış ölçüm
    call = w.info.make_call(0, a[0])
    w.step(WT, WT)
    with pytest.raises(ValueError):
        w.step(WT, WT, (call, None))  # geç gönderim


@pytest.mark.parametrize("name, strip", [("debug", 11), ("experiment", 54)])
def test_call_lifetime_covers_a_return_to_the_border(name, strip):
    w = World(name=name)
    assert strip_steps(*w.truth.shape, FP) == strip
    assert w.info.call_valid == 2 * strip


# --- merkezi harita ---


def test_central_map_merges_each_measurement_once():
    w = World()
    w.step(S, S)
    w.step(SV, SV)  # ayak izleri x 6-8 ve 7-9: ortak sütunlar 7, 8
    count = w.info.central.count
    np.testing.assert_array_equal(count[0, 5:11], [0, 1, 2, 2, 1, 0])
    a, b = (v.belief for v in w.info.views)
    np.testing.assert_array_equal(count, a.count + b.count)
    seen = list(a.direct._seen.values())
    assert w.info.central.update(seen) == []  # aynı ölçüm ikinci yoldan gelirse
    np.testing.assert_array_equal(w.info.central.count, a.count + b.count)


def test_central_state_combines_both_actors():
    w = World()
    w.step(S, S)
    w.step(SV, SV)
    s = w.info.central_state(w.flight)
    assert same(s.actors[0], w.obs(0)) and same(s.actors[1], w.obs(1))
    assert s.maps[CENTRAL_LAYERS.index("scanned")].sum() == 3 * 4
    assert s.time == pytest.approx(2 / 54)


# --- doğrulama ---


def test_bad_config_and_order_are_rejected():
    good = RAWS["debug"]["observation"]
    for bad in ({"delay_steps": 0}, {"window_radius": 1.5}, {"coarse_blocks": [0, 8]}):
        with pytest.raises(ValueError):
            ObservationConfig.from_dict({**good, **bad})
    with pytest.raises(ValueError):
        World(coarse_blocks=(5, 8))
    w = World()
    with pytest.raises(ValueError):
        w.info.advance(w.flight, [], [])  # uçuş adımı atılmadı
