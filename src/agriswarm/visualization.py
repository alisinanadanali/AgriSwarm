"""Uçuş kaydı ve HTML replay (T08).

``Recorder`` uçuşu bir kez kaydeder; replay yalnız kaydı oynatır, hiçbir şeyi yeniden hesaplamaz.
Haritaların her karesi değil, yalnız değişen hücreleri saklanır; bu yüzden adım atlanmaz.

Kare k, k. karardan hemen önceki durumdur: k = 0 başlangıç, son kare iki drone da inmişken.

Kayıt iki ayrı bölümdür:
    drones[i]  yalnız o drone'un bildiği: kendi durumu, kendi haritası, ulaşmış mesajlar
    observer   GİZLİ gerçek değişim ve ondan hesaplanan ödül; yalnız gözlemci paneli kullanır
``events`` gözlemcinin tuttuğu olay listesidir; gizli harita bilgisi içermez.

Kullanım:
    python -m agriswarm.visualization --episode outputs/help_experiment_s44.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from agriswarm.env.drone import LANDED, WORKING, Action
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv

FORMAT = 4
TEMPLATE = Path(__file__).with_name("replay.html")
# Katman -> tamsayıya çevirme çarpanı. scanned: 0/1.
SCALES = {"stress": 100, "event_prob": 100, "w_std": 1000, "scanned": 1}


def layers(view) -> dict[str, np.ndarray]:
    """Drone'un kendi haritasının kaydedilen, yuvarlanmış hali."""
    b = view.belief
    raw = {"stress": b.mean, "event_prob": b.event_prob, "w_std": np.sqrt(b.w_var), "scanned": view.scanned}
    return {k: np.rint(SCALES[k] * a.astype(float)).astype(int).ravel() for k, a in raw.items()}


class Recorder:
    """``reset`` edilmiş, henüz başlamamış uçuşu ``step`` üzerinden kaydeder."""

    def __init__(self, env: AgriSwarmEnv, label: str):
        if env.flight.t != 0 or not env.agents:
            raise ValueError("kayıt uçuşun başında başlamalı")
        self.env, self.label = env, label
        self.events: list[dict] = []
        self._maps = [layers(v) for v in env.info.views]
        self.drones = [
            dict(pos=[], battery=[], status=[], left=[], other=[], action=[], blocked=[], calls=[],
                 init={k: a.tolist() for k, a in m.items()}, diff={k: [] for k in m})
            for m in self._maps
        ]  # fmt: skip
        self._steps: list[list[float]] = []
        self._frame()

    def event(self, drone: int, kind: str, text: str, pos: tuple[int, int] | None = None) -> None:
        """Şu anki kareye olay yaz."""
        self.events.append(dict(t=self.env.flight.t, drone=drone, kind=kind, text=text, pos=_ints(pos)))

    def _frame(self) -> None:
        info = self.env.info
        for i, (rec, d, v) in enumerate(zip(self.drones, self.env.flight.drones, info.views)):
            rec["pos"].append(_ints(d.pos))
            rec["battery"].append(int(d.battery))
            rec["status"].append(d.status)
            rec["left"].append(int((~v.scanned).sum()))
            rec["other"].append(_ints(v.other.pos))  # son yayın; gerçek konum değil

    def step(self, actions: dict):
        env = self.env
        was = [d.status for d in env.flight.drones]
        out = env.step(actions)
        s, now = env.last_step, env.flight.t
        for i, rec in enumerate(self.drones):
            rec["action"].append(None if s.actions[i] is None else int(s.actions[i]))
            rec["blocked"].append(int(i in s.blocked))
            new = layers(env.info.views[i])
            for k, a in new.items():
                idx = np.flatnonzero(a != self._maps[i][k])
                rec["diff"][k].append(np.stack([idx, a[idx]], 1).ravel().tolist())
            self._maps[i] = new
            if (c := s.calls[i]) is not None:
                where = (c.event.y, c.event.x)
                self._call(i, c, c.t, own=True)
                self.events.append(dict(t=c.t, drone=i, kind="sent", pos=_ints(where), text=(
                    f"çağrı gönderdi: hedef {_at(where)}, z = {_tr(c.z, '+.1f')}, olay olasılığı {_tr(c.event_prob, '.2f')}, "
                    f"son geçerli adım {c.expires}")))  # fmt: skip
        self._frame()
        for i, v in enumerate(env.info.views):
            c = v.call(now)
            if c is not None and not any(k["sent"] == c.t and not k["own"] for k in self.drones[i]["calls"]):
                self._call(i, c, now, own=False)
                self.event(i, "received", f"çağrıyı aldı ({now - c.t} adım gecikme)", (c.event.y, c.event.x))
            d = env.flight.drones[i]
            if was[i] == WORKING != d.status:
                self.event(i, "return", "dönüşe geçti")
            if was[i] != LANDED == d.status:
                self.event(i, "landed", f"indi; bildiği kadarıyla tarlada {self.drones[i]['left'][-1]} hücre taranmadı")
        self._steps.append([*(out[1][a] for a in AGENTS), *s.gain, *s.info_gain, *s.penalty, *s.energy])
        return out

    def _call(self, i: int, c, since: int, own: bool) -> None:
        for old in self.drones[i]["calls"]:  # yenisi eskisinin yerine geçer
            if old["own"] == own:
                old["until"] = min(old["until"], since - 1)
        # until: gösterildiği son kare (yenisi gelince kısalır); expires: çağrının kendi süresi
        where = [int(c.event.y), int(c.event.x)]
        self.drones[i]["calls"].append(dict(own=own, sent=c.t, since=since, until=c.expires, expires=c.expires, pos=where))

    def finish(self) -> dict:
        if self.env.agents:
            raise ValueError("uçuş bitmeden kayıt kapatılamaz")
        season = self.env._season
        order = {"sent": 0, "received": 1}
        return dict(
            label=self.label,
            steps=self.env.flight.t,
            drones=self.drones,
            events=sorted(self.events, key=lambda e: (e["t"], order.get(e["kind"], 2))),
            observer=dict(
                kind=season.kind,
                true_stress=np.rint(100 * season.truth).astype(int).ravel().tolist(),
                true_change=np.rint(100 * season.true_change).astype(int).ravel().tolist(),
                is_event=(np.abs(season.true_change) > self.env.reward.delta).astype(int).ravel().tolist(),
                step_fields=["reward_a", "reward_b", "gain_a", "gain_b", "info_a", "info_b",
                             "penalty_a", "penalty_b", "energy_a", "energy_b"],  # fmt: skip
                steps=[[round(float(x), 6) for x in r] for r in self._steps],
            ),
        )


def _ints(pos) -> list[int] | None:
    return None if pos is None else [int(v) for v in pos]


def _tr(v: float, spec: str) -> str:
    return format(v, spec).replace(".", ",")


def _at(pos) -> str:
    return f"({pos[0]}, {pos[1]})"


def episode(env: AgriSwarmEnv, flights: list[dict], *, title: str, note: str, config: str, seed: int) -> dict:
    """Aynı tarlada kaydedilmiş uçuşlar + replay'in ihtiyaç duyduğu sabitler."""
    return dict(
        format=FORMAT, title=title, note=note, config=config, seed=seed, shape=list(env.shape),
        bases=[_ints(d.base) for d in env.flight.drones], capacity=list(env.info.capacity),
        delta=env.reward.delta, scales=SCALES, actions=[a.name for a in Action], flights=flights,
    )  # fmt: skip


def maps_at(flight: dict, drone: int, frame: int) -> dict[str, np.ndarray]:
    """Kaydı çöz: drone'un ``frame`` karesindeki katmanları (düzleştirilmiş)."""
    rec, out = flight["drones"][drone], {}
    for k, init in rec["init"].items():
        a = np.array(init)
        for d in rec["diff"][k][:frame]:
            a[d[::2]] = d[1::2]
        out[k] = a
    return out


def write_html(ep: dict, path: Path) -> None:
    if ep.get("format") != FORMAT:
        raise ValueError(f"bilinmeyen kayıt biçimi: {ep.get('format')}")
    data = json.dumps(ep, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__EPISODE__", data), encoding="utf-8")


def save(ep: dict, path: Path) -> None:
    """Kaydı ``path``e (json), replay'i yanına (html) yaz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ep, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    write_html(ep, path.with_suffix(".html"))


def main() -> None:
    p = argparse.ArgumentParser(description="Kayıttan HTML replay üret; uçuş yeniden hesaplanmaz.")
    p.add_argument("--episode", required=True, type=Path)
    args = p.parse_args()
    out = args.episode.with_suffix(".html")
    write_html(json.loads(args.episode.read_text(encoding="utf-8")), out)
    print(f"HTML: {out}")


if __name__ == "__main__":
    main()
