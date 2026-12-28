"""T08 inceleme çıktısı: aynı tarla, aynı çağrı, iki uçuş (B gider / B gitmez).

ELLE YAZILMIŞ SENARYODUR, politika değildir ve yardımın değdiğini göstermez. A, son çekimde olay
olasılığı 0,9'u geçtikçe çağırır (sayı sınırı yok) ve rotasına devam eder. B ya her yeni çağrıya
gider (çağrılan hücre ve dört komşusuna Inspection; gidiş ve dönüşte A'nın taranmamış şeridine
Survey) ya da hiç gitmez. "Taradım" yayını A'ya ulaşır ve A orayı atlar. İkisi de kalan zamanda
kendi şerit rotasını uçar.

Kullanım:
    python scripts/demo_help.py --config configs/experiment.yaml --seed 44
"""

import argparse
from pathlib import Path

import numpy as np

from agriswarm.config import load_config
from agriswarm.env.drone import MOVES, Action, Task, distance, home_tasks, steer
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv
from agriswarm.env.sensor import INSPECTION, SURVEY
from agriswarm.policies.baselines import StripPolicy
from agriswarm.visualization import Recorder, episode, save

CALL_PROB = 0.9  # yalnız gösterim eşiği


def around_base(a: Action, own, mask) -> Action:
    """Diğer üssün üzerinden geçilmez: üst satırda yatay yol kapalıysa bir satır aşağıdan dolan."""
    blocked = a in (Action.EAST, Action.WEST) and own.pos[0] == 0 and not mask[a]
    return Action.SOUTH if blocked and mask[Action.SOUTH] else a


class DemoStrip(StripPolicy):
    """Şerit rotası; seçtiği eylem maskeye uymazsa yol veya hedef değiştirir."""

    def act(self, view, own, mask) -> Action:
        a = around_base(super().act(view, own, mask), own, mask)
        if not mask[a]:
            self.target = None
            a = around_base(super().act(view, own, mask), own, mask)
        if not mask[a]:
            a = around_base(self._nearest(view, own), own, mask)
        return a if mask[a] else Action(int(np.flatnonzero(mask)[0]))

    def _nearest(self, view, own) -> Action:
        """Rotadaki hiçbir çekime enerji yetmiyor, ama rota dışı bir merkez taranmamış yer görüyor."""
        h, w = view.scanned.shape
        zone = np.s_[:, view.drone * w // 2 : (view.drone + 1) * w // 2]
        new = np.zeros((h, w), dtype=bool)
        new[zone] = ~view.scanned[zone]
        r = self.footprint // 2
        centers = [(y, x) for y in range(h) for x in range(w) if new[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1].any()]
        return steer(own.pos, Task(SURVEY, *min(centers, key=lambda c: distance(own.pos, c) + distance(c, own.base))))


class DemoHelper(DemoStrip):
    """B: ``go`` ise her yeni çağrıya gider; yolda A'nın taranmamış şeridini Survey ile tarar.

    Bir incelemeyi yarıda bırakmaz; o sırada gelen çağrıların en yenisine sonra bakar.
    """

    def __init__(self, *args, go: bool, log):
        super().__init__(*args)
        self.go, self.log = go, log
        self.other_tasks = home_tasks(*args[1], 1 - args[0], self.footprint)

    def start(self, view, own) -> None:
        super().start(view, own)
        self.plan: list[Task] = []  # yardım işleri: gidiş taraması, inceleme, dönüş taraması
        self.handled, self.inspected, self.last = -1, set(), None
        self.away, self.left_with = False, 0

    def act(self, view, own, mask) -> Action:
        a = self._next(view, own, mask)
        if a in MOVES and self.last == (own.pos, a):  # engellendi: karşı karşıya kalmamak için yana çekil
            side = (Action.SOUTH, Action.NORTH) if a in (Action.EAST, Action.WEST) else (Action.EAST, Action.WEST)
            a = next((s for s in side if mask[s]), a)
        self.last = (own.pos, a)
        return a

    def _next(self, view, own, mask) -> Action:
        if mask.sum() == 1:
            return Action(int(np.flatnonzero(mask)[0]))
        call = view.call(view.other.t + 1)  # son yayın bir adım öncesinindir (D-024)
        if call is not None and call.t > self.handled and not any(t.mode == INSPECTION for t in self.plan):
            self._decide(call, view, own)
        self.plan = [t for t in self.plan if t.mode == INSPECTION or not self._cells(view.scanned, t).all()]
        if self.plan:
            a = self._help(view, own, mask)
            if a is not None:
                return a
            self.log("abort", "yardımı bıraktı: enerji yetmiyor")
            self.plan = []
        a = DemoStrip.act(self, view, own, mask)
        if self.away and a == Action.SURVEY:
            self.away = False
            self.log("resumed", f"kendi rotasına döndü; ayrıldığından beri {self.left_with - own.battery} enerji harcadı", own.pos)
        return a

    def _decide(self, call, view, own) -> None:
        self.handled, target = call.t, (call.event.y, call.event.x)
        far = distance(own.pos, target)
        if not self.go:
            self.log("decision", f"karar: GİTMEZ (senaryo gereği); hedef {far} hücre uzakta", target)
            return
        if target in self.inspected:
            self.log("decision", "karar: GİTMEZ; hedefi zaten inceledi", target)
            return
        if not self.away:
            self.away, self.left_with = True, own.battery
        self.target = None
        h, w = view.scanned.shape
        cells = [(target[0] + dy, target[1] + dx) for dy, dx in ((0, 0), (0, -1), (-1, 0), (0, 1), (1, 0))]
        looks = [Task(INSPECTION, y, x) for y, x in cells if 0 <= y < h and 0 <= x < w and (y, x) not in self.inspected]
        self.plan = self._strip(view, target, own.pos) + looks
        self.log("decision", f"karar: GİDER (senaryo gereği); hedef {far} hücre uzakta", target)

    def _strip(self, view, target, start) -> list[Task]:
        """``start``tan ``target``a giderken A'dan önce varılacak çekimler; tek şerit seçilir.

        A'nın temel rotasını sırayla uçtuğu varsayılır; rota ve son yayınlanan yeri bilinir.
        """
        pos, t, due = view.other.pos, 0, {}
        for k in self.other_tasks:
            if not self._cells(view.scanned, k).all():
                t += distance(pos, (k.y, k.x)) + 1
                pos, due[k] = (k.y, k.x), t
        lo, hi = sorted((target[1], start[1]))
        best, best_score = [], 0
        for y in sorted({k.y for k in due}, key=lambda y: abs(y - target[0])):
            row = sorted((k for k in due if k.y == y and lo <= k.x <= hi), key=lambda k: abs(k.x - start[1]))
            first = [k for n, k in enumerate(row) if distance(start, (k.y, k.x)) + n < due[k]]
            score = len(first) - abs(y - target[0])  # uzak şerit yolu uzatır
            if score > best_score:
                best, best_score = first, score
        return best

    def _help(self, view, own, mask) -> Action | None:
        task = self.plan[0]
        a = around_base(steer(own.pos, task), own, mask)
        if not mask[a]:
            return None
        if a == Action.INSPECT:
            self.inspected.add(own.pos)
            self.plan.pop(0)
            if len([t for t in self.plan if t.mode == INSPECTION]) == 0:
                self.log("done", "çağrı için son hücreyi inceliyor", own.pos)
                self.plan = self._strip(view, (own.pos[0], own.base[1]), own.pos)
        return a


def fly(env: AgriSwarmEnv, seed: int, go: bool) -> dict:
    obs, _ = env.reset(seed=seed)
    rec = Recorder(env, "B gider" if go else "B gitmez")
    args = [(i, env.shape, env.drone, env.sensor) for i in (0, 1)]
    crew = DemoStrip(*args[0]), DemoHelper(*args[1], go=go, log=lambda *e: rec.event(1, *e))
    drones, views = env.flight.drones, env.info.views
    for p, v, d in zip(crew, views, drones):
        p.start(v, d)
    while env.agents:
        masks = [obs[a]["action_mask"] for a in AGENTS]
        send = False
        if masks[0][1][1]:
            c = env.call_candidate(0).id  # A'nın yalnız kendi haritasından
            send = bool(views[0].belief.event_prob[c.y, c.x] > CALL_PROB)
        acts = [p.act(v, d, m[0]) for p, v, d, m in zip(crew, views, drones, masks)]
        obs, *_ = rec.step({AGENTS[0]: (acts[0], int(send)), AGENTS[1]: (acts[1], 0)})
    return rec.finish()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    env = AgriSwarmEnv(load_config(args.config))
    flights = [fly(env, args.seed, go) for go in (True, False)]
    name = Path(args.config).stem
    ep = episode(env, flights, title="Yardım çağrısı", config=name, seed=args.seed,
                 note="Elle yazılmış senaryo, politika değil. Seçilmiş tek örnektir; yardımın değdiğini göstermez.")  # fmt: skip
    for f in flights:
        total = np.sum(f["observer"]["steps"], axis=0)
        print(f"\n{f['label']}: {f['steps']} adım, gizli tür {f['observer']['kind']}, olay {sum(f['observer']['is_event'])} hücre")
        for e in f["events"]:
            print(f"  t={e['t']:>4}  {'AB'[e['drone']]}  {e['text']}")
        print(f"  ödül A / B {total[0]:.1f} / {total[1]:.1f}; taranmayan A / B "
              f"{f['drones'][0]['own_left'][-1]} / {f['drones'][1]['own_left'][-1]}; "
              f"engellenen adım {sum(map(sum, (d['blocked'] for d in f['drones'])))}")  # fmt: skip
    if not any(e["kind"] == "sent" for e in flights[0]["events"]):
        print("\nBu tarlada gösterim kuralı çağrı üretmedi; başka seed deneyin.")
    out = args.out or Path(f"outputs/help_{name}_s{args.seed}.json")
    save(ep, out)
    for q in (out, out.with_suffix(".html")):
        print(f"{q} ({q.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
