"""Öğrenmesiz karşılaştırma politikaları (T07). Buradakiler inceleme ve çağrı yapmaz; yapanlar
``decision.py``'dedir (T09).

Politika yalnız kendi ``LocalView``'unu, kendi ``Drone`` durumunu ve maskesini görür; ortamı,
gizli haritayı veya diğer drone'un gerçek durumunu almaz.
"""

from typing import Sequence

import numpy as np

from agriswarm.env.drone import MOVES, WORKING, Action, Drone, DroneConfig, Task, distance, gap_first_route, home_tasks, steer
from agriswarm.env.observation import LocalView
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv, StepRecord
from agriswarm.env.sensor import SURVEY, SensorConfig


class RandomPolicy:
    """B0: açık uçuş eylemlerinden eşit olasılıkla seçer."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def start(self, view: LocalView, own: Drone) -> None:
        pass

    def wants_call(self, view: LocalView, own: Drone, cell: tuple[int, int]) -> bool:
        return False

    def act(self, view: LocalView, own: Drone, mask: np.ndarray) -> Action:
        return Action(int(self.rng.choice(np.flatnonzero(mask))))


def around_base(a: Action, own: Drone, mask: np.ndarray) -> Action:
    """Diğer üssün üzerinden geçilmez: üst satırda yatay yol kapalıysa bir satır aşağıdan dolan."""
    closed = a in (Action.EAST, Action.WEST) and own.pos[0] == 0 and not mask[a]
    return Action.SOUTH if closed and mask[Action.SOUTH] else a


class _SweepPolicy:
    """Çekim listesinden sıradaki hedefe giden politika. Varsayılan sıra: başladığı yarı, bitince öteki."""

    def __init__(self, drone: int, shape: tuple[int, int], cfg: DroneConfig, sensor: SensorConfig):
        self.drone, self.cfg, self.footprint = drone, cfg, sensor.footprint[SURVEY]
        self.noise_var = sensor.sigma[SURVEY] ** 2
        self.tasks = home_tasks(*shape, drone, self.footprint)
        # Sondan başa: diğerinin en son varacağı yerden başlar
        self.other_tasks = home_tasks(*shape, 1 - drone, self.footprint)[::-1]

    def start(self, view: LocalView, own: Drone) -> None:
        self.target: Task | None = None
        self.last: tuple | None = None  # (konum, eylem): engellenmeyi fark etmek için

    def wants_call(self, view: LocalView, own: Drone, cell: tuple[int, int]) -> bool:
        """Son çekimin en şüpheli hücresi ``cell`` için diğer drone çağrılsın mı?"""
        return False

    def _cells(self, a: np.ndarray, t: Task) -> np.ndarray:
        r = self.footprint // 2
        return a[t.y - r : t.y + r + 1, t.x - r : t.x + r + 1]

    def _open(self, view: LocalView, own: Drone) -> list[Task]:
        """Sıradaki hedefin seçileceği çekimler."""
        return self._fits(self.tasks, view, own) or self._fits(self.other_tasks, view, own)

    def _fits(self, tasks: Sequence[Task], view: LocalView, own: Drone) -> list[Task]:
        """Taranmamış yeri olan ve bataryanın gidip dönmeye yettiği çekimler."""
        c = self.cfg
        cost = lambda t: c.move * (distance(own.pos, (t.y, t.x)) + distance((t.y, t.x), own.base)) + c.survey  # noqa: E731
        return [t for t in tasks if cost(t) <= own.battery and not self._cells(view.scanned, t).all()]

    def act(self, view: LocalView, own: Drone, mask: np.ndarray) -> Action:
        if mask.sum() == 1:
            return Action(int(np.flatnonzero(mask)[0]))
        a = self._next(view, own, mask)
        if a in MOVES and self.last == (own.pos, a):
            # Engellendi: karşı karşıya kalmamak için yana çekil. İki drone ters yöne çekilir.
            side = [Action.SOUTH, Action.NORTH] if a in (Action.EAST, Action.WEST) else [Action.EAST, Action.WEST]
            a = next((s for s in (side[::-1] if view.drone else side) if mask[s]), a)
        self.last = (own.pos, a)
        return a

    def _next(self, view: LocalView, own: Drone, mask: np.ndarray) -> Action:
        """Hedefe doğru adım; engellenme yüzünden hedefe enerji yetmezse hedef yenilenir."""
        a = self._toward(view, own, mask)
        if not mask[a]:
            self.target = None
            a = self._toward(view, own, mask)
        if not mask[a]:
            a = around_base(self._nearest(view, own), own, mask)
        return a if mask[a] else Action(int(np.flatnonzero(mask)[0]))

    def _toward(self, view: LocalView, own: Drone, mask: np.ndarray) -> Action:
        if self.target is None or self._cells(view.scanned, self.target).all():
            tasks = self._open(view, own)
            self.target = self._choose(tasks, view, own) if tasks else None
        return Action.RETURN if self.target is None else around_base(steer(own.pos, self.target), own, mask)

    def _nearest(self, view: LocalView, own: Drone) -> Action:
        """Listedeki hiçbir çekime enerji yetmiyor, ama liste dışı bir merkez taranmamış yer görüyor."""
        r, (h, w) = self.footprint // 2, view.scanned.shape
        new = np.pad(~view.scanned, r)
        sees = np.any([new[i : i + h, j : j + w] for i in range(2 * r + 1) for j in range(2 * r + 1)], axis=0)
        y, x = np.nonzero(sees)
        trip = abs(y - own.pos[0]) + abs(x - own.pos[1]) + abs(y - own.base[0]) + abs(x - own.base[1])
        k = int(np.argmin(trip))
        return steer(own.pos, Task(SURVEY, int(y[k]), int(x[k])))

    def _choose(self, tasks: Sequence[Task], view: LocalView, own: Drone) -> Task:
        raise NotImplementedError


class StripPolicy(_SweepPolicy):
    """B1: temel uçuş. Eksikten başlar, yönünü seçer; taranmış çekimleri atlar."""

    def start(self, view: LocalView, own: Drone) -> None:
        super().start(view, own)
        self.tasks = gap_first_route(
            sorted(self.tasks, key=self._home_order), view.missed, own.base, own.battery, self.cfg, self.footprint
        )

    def __init__(self, *args):
        super().__init__(*args)
        self._home_order = {t: i for i, t in enumerate(self.tasks)}.__getitem__

    def _choose(self, tasks, view, own) -> Task:
        return tasks[0]


class VariancePolicy(_SweepPolicy):
    """B2a: enerji başına belirsizliği en çok azaltacak, henüz taranmamış çekim.

    Doğrudan ölçüm varyansını kullanır; bu varyans ölçülen değere bağlı değildir, politika bu
    yüzden sürprize tepki vermez. Eşitlikte rotadaki ilk çekim seçilir.

    Baştan bütün tarladan seçer. Uçan diğer drone'un son yayınlanan yerine daha yakın çekimler ona
    kalır; diğeri uzaklaşırsa bıraktığı yer kendiliğinden buna geçer.
    """

    def _open(self, view, own) -> list[Task]:
        tasks = self._fits(self.tasks + self.other_tasks, view, own)
        if view.other.status != WORKING:
            return tasks
        mine = lambda t: (distance(own.pos, (t.y, t.x)), self.drone) < (distance(view.other.pos, (t.y, t.x)), 1 - self.drone)  # noqa: E731
        return [t for t in tasks if mine(t)] or tasks

    def _choose(self, tasks, view, own) -> Task:
        var = view.belief.direct.var
        drop = np.where(view.scanned, 0.0, var - 1.0 / (1.0 / var + 1.0 / self.noise_var))
        cost = [self.cfg.move * distance(own.pos, (t.y, t.x)) + self.cfg.survey for t in tasks]
        return tasks[int(np.argmax([self._cells(drop, t).sum() / c for t, c in zip(tasks, cost)]))]


POLICIES = ("random", "strip", "variance", "threshold", "value")


def make_policies(name: str, env: AgriSwarmEnv, seed: int = 0) -> tuple:
    """İki drone için aynı türden politika."""
    if name == "random":
        return tuple(RandomPolicy(int(s)) for s in np.random.SeedSequence(seed).generate_state(2))
    from agriswarm.policies.decision import ThresholdPolicy, ValuePolicy  # döngüsel import olmasın

    if name == "value":
        return tuple(ValuePolicy(i, env.shape, env.drone, env.sensor, env.reward) for i in (0, 1))
    kind = {"threshold": ThresholdPolicy, "strip": StripPolicy, "variance": VariancePolicy}[name]
    return tuple(kind(i, env.shape, env.drone, env.sensor) for i in (0, 1))


def fly(env: AgriSwarmEnv, policies: Sequence) -> tuple[list[StepRecord], np.ndarray]:
    """``reset`` edilmiş uçuşu bitir; (adım kayıtları, drone başına toplam ödül)."""
    drones, views = env.flight.drones, env.info.views
    for p, v, d in zip(policies, views, drones):
        p.start(v, d)
    steps, total = [], np.zeros(2)
    masks = [env.action_mask(i) for i in (0, 1)]
    while env.agents:
        acts = {}
        for i, a in enumerate(AGENTS):
            c = env.call_candidate(i) if masks[i][1][1] else None  # drone'un yalnız kendi haritasından
            call = c is not None and policies[i].wants_call(views[i], drones[i], (c.id.y, c.id.x))
            acts[a] = (policies[i].act(views[i], drones[i], masks[i][0]), int(call))
        obs, reward, *_ = env.step(acts)
        masks = [obs[a]["action_mask"] for a in AGENTS]
        steps.append(env.last_step)
        total += [reward[a] for a in AGENTS]
    return steps, total
