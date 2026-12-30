"""T08: uçuş kaydı, replay ve elle yazılmış yardım senaryosu."""

import copy
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from agriswarm.config import load_config
from agriswarm.env.drone import LANDED, Action
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv
from agriswarm.visualization import TEMPLATE, Recorder, episode, layers, maps_at, save

ROOT = Path(__file__).resolve().parents[1]
RAW = load_config(ROOT / "configs" / "debug.yaml")
CALL_SEED = 12  # debug tarlasında gösterim kuralının çağrı ürettiği seed

_spec = importlib.util.spec_from_file_location("demo_help", ROOT / "scripts" / "demo_help.py")
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)


class Spy(Recorder):
    """Kayıttan bağımsız olarak ortamın gerçek halini de saklar."""

    def __init__(self, env, label):
        self.live = []
        super().__init__(env, label)

    def _frame(self):
        super()._frame()
        env = self.env
        self.live.append(([(d.pos, d.battery, d.status) for d in env.flight.drones], [layers(v) for v in env.info.views],
                          [v.other.pos for v in env.info.views]))  # fmt: skip


@pytest.fixture(scope="module")
def flights():
    env = AgriSwarmEnv(RAW)
    return env, [demo.fly(env, CALL_SEED, go) for go in (True, False)]


@pytest.fixture
def spied(monkeypatch):
    made = []
    monkeypatch.setattr(demo, "Recorder", lambda *a: made.append(Spy(*a)) or made[-1])
    env = AgriSwarmEnv(RAW)
    return demo.fly(env, CALL_SEED, True), made[0].live


def times(flight, kind):
    return [e["t"] for e in flight["events"] if e["kind"] == kind]


def test_record_equals_the_flight_at_every_step(spied):
    flight, live = spied
    assert len(live) == flight["steps"] + 1
    for k, (drones, maps, other) in enumerate(live):
        for i, rec in enumerate(flight["drones"]):
            assert (tuple(rec["pos"][k]), rec["battery"][k], rec["status"][k]) == drones[i]
            assert tuple(rec["other"][k]) == other[i]
            got = maps_at(flight, i, k)
            for name in got:
                np.testing.assert_array_equal(got[name], maps[i][name])


def test_recording_does_not_change_the_flight(flights):
    env, (go, _) = flights
    obs, _ = env.reset(seed=CALL_SEED)
    sent = times(go, "sent")
    total = np.zeros(2)
    for t in range(go["steps"]):
        acts = [d["action"][t] for d in go["drones"]]
        obs, reward, *_ = env.step({a: (Action.RETURN if m is None else m, int(i == 0 and t in sent))
                                    for i, (a, m) in enumerate(zip(AGENTS, acts))})  # fmt: skip
        total += [reward[a] for a in AGENTS]
    assert not env.agents
    np.testing.assert_allclose(np.sum(go["observer"]["steps"], axis=0)[:2], total, atol=1e-4)


@pytest.mark.skipif(shutil.which("node") is None, reason="node yok")
def test_html_decoder_matches_python_forwards_and_backwards(flights, tmp_path):
    env, recs = flights
    path = tmp_path / "ep.json"
    save(episode(env, recs, title="t", note="</script><b>", config="debug", seed=CALL_SEED), path)
    html = path.with_suffix(".html").read_text(encoding="utf-8")
    core = re.search(r'<script id="core">(.*?)</script>', html, re.S).group(1)
    data = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1)
    assert json.loads(data) == json.loads(path.read_text(encoding="utf-8"))
    order = [0, 5, 30, 12, recs[0]["steps"], 11]
    js = tmp_path / "run.js"
    js.write_text(core + f"\nconst ep = {data};\nconst s = makeDecoder(ep.flights[0].drones[1]);\n"
                  f"console.log(JSON.stringify({order}.map(k => JSON.parse(JSON.stringify(s(k))))));", encoding="utf-8")  # fmt: skip
    out = json.loads(subprocess.run(["node", str(js)], capture_output=True, text=True, check=True).stdout)
    for k, got in zip(order, out):
        want = maps_at(recs[0], 1, k)
        assert {n: v.tolist() for n, v in want.items()} == got


def test_drone_records_do_not_depend_on_hidden_truth(flights, monkeypatch):
    """Etiket değişince ödül ve gözlemci değişir; drone kayıtları ve olaylar aynı kalır."""
    env, (go, _) = flights
    new_field = AgriSwarmEnv._new_field

    def relabel(self, seed):
        new_field(self, seed)
        self._season.true_change = np.full(self.shape, 0.5)

    monkeypatch.setattr(AgriSwarmEnv, "_new_field", relabel)
    other = demo.fly(AgriSwarmEnv(copy.deepcopy(RAW)), CALL_SEED, True)
    assert other["drones"] == go["drones"] and other["events"] == go["events"]
    assert other["observer"] != go["observer"]
    assert not {"true_stress", "true_change", "is_event", "reward_a"} & set(go["drones"][0])


def test_drone_panel_code_does_not_read_observer_data():
    html = TEMPLATE.read_text(encoding="utf-8")
    body = html[html.index("function drawDrone(") : html.index("function drawObserver(")]
    assert "observer" not in body and "flights" not in body
    assert re.search(r'<details class="card" id="observer">', html)  # başta kapalı


def test_call_is_seen_one_step_after_it_is_sent(flights):
    for flight in flights[1]:
        sent, received = times(flight, "sent"), times(flight, "received")
        assert sent and received == [t + 1 for t in sent] and times(flight, "decision")[0] == received[0]
        a, b = (d["calls"] for d in flight["drones"])
        assert [(c["own"], c["since"]) for c in a] == [(True, t) for t in sent]
        assert [(c["own"], c["since"]) for c in b] == [(False, t) for t in received]


def test_calls_are_unlimited_and_the_newest_replaces_the_old(monkeypatch):
    monkeypatch.setattr(demo, "CALL_PROB", 0.0)
    f = demo.fly(AgriSwarmEnv(RAW), CALL_SEED, False)
    assert len(times(f, "sent")) > 3 and set(times(f, "decision")) <= set(times(f, "received"))
    for d in f["drones"]:
        for k in range(f["steps"] + 1):
            assert sum(c["since"] <= k <= c["until"] for c in d["calls"]) <= 1


def test_the_drones_split_the_field_by_where_they_are(monkeypatch):
    """B yardıma gidince A sağ yarıya da geçer; aynı çekimi iki drone yapmaz (T08d)."""
    monkeypatch.setattr(demo, "CALL_PROB", 0.2)
    half, b_left, a_right = RAW["field"]["width"] // 2, 0, 0

    def shots(d):
        return {tuple(p) for p, a in zip(d["pos"], d["action"]) if a == Action.SURVEY}

    for seed in (5, 6, 10, 18):
        go, stay = ([shots(d) for d in demo.fly(AgriSwarmEnv(RAW), seed, g)["drones"]] for g in (True, False))
        assert not go[0] & go[1] and not stay[0] & stay[1]
        assert all(x < half for _, x in stay[0])  # B yerindeyken A solda kalır
        b_left += sum(x < half for _, x in go[1])
        a_right += sum(x >= half for _, x in go[0])
    assert b_left > 0 and a_right > 0


def test_drones_do_not_lock_head_on():
    """Deney gridi, seed 46: B dönerken A ile aynı satırda karşılaşır (675 adımlık kilit bulunmuştu)."""
    f = demo.fly(AgriSwarmEnv(load_config(ROOT / "configs" / "experiment.yaml")), 46, True)
    assert max(sum(d["blocked"]) for d in f["drones"]) < 20
    assert maps_at(f, 0, f["steps"])["scanned"].mean() > 0.85


def test_the_two_flights_differ_only_after_the_decision(flights):
    go, stay = flights[1]
    t = times(go, "decision")[0]
    assert t == times(stay, "decision")[0]
    for a, b in zip(go["drones"], stay["drones"]):
        assert a["pos"][: t + 1] == b["pos"][: t + 1] and a["action"][:t] == b["action"][:t]
    assert go["drones"][1]["pos"] != stay["drones"][1]["pos"]
    assert Action.INSPECT in go["drones"][1]["action"] and Action.INSPECT not in stay["drones"][1]["action"]
    assert stay["drones"][1]["left"][-1] == 0 < go["drones"][1]["left"][-1]


@pytest.mark.parametrize("part", range(4))
def test_scenario_always_obeys_the_mask_and_lands(part, monkeypatch):
    """Düşük eşikle her tarlada çağrı çıkar; geçersiz eylemde ortam hata verirdi."""
    monkeypatch.setattr(demo, "CALL_PROB", 0.0)
    env = AgriSwarmEnv(RAW)
    for seed in range(100 + part * 10, 110 + part * 10):
        f = demo.fly(env, seed, True)
        assert len(times(f, "sent")) > 1
        for d, base in zip(f["drones"], env.flight.drones):
            assert d["status"][-1] == LANDED and tuple(d["pos"][-1]) == base.base and d["battery"][-1] >= 0


def test_recorder_rejects_a_started_or_unfinished_flight():
    env = AgriSwarmEnv(RAW)
    env.reset(seed=CALL_SEED)
    rec = Recorder(env, "x")
    with pytest.raises(ValueError):
        rec.finish()
    rec.step({a: (Action.SURVEY if env.action_mask(i)[0][Action.SURVEY] else Action.SOUTH, 0) for i, a in enumerate(AGENTS)})
    with pytest.raises(ValueError):
        Recorder(env, "y")
