"""Öğrenmesiz karşılaştırma politikaları (T07). Hiçbiri çağrı yapmaz veya yardıma gitmez.

Politika yalnız kendi ``LocalView``'unu, kendi ``Drone`` durumunu ve maskesini görür; ortamı,
gizli haritayı veya diğer drone'un gerçek durumunu almaz.
"""

from typing import Sequence

import numpy as np

from agriswarm.env.drone import Action, Drone, DroneConfig, Task, distance, gap_first_route, home_tasks, steer
from agriswarm.env.observation import LocalView
from agriswarm.env.parallel_env import AGENTS, AgriSwarmEnv, StepRecord
from agriswarm.env.sensor import SURVEY, SensorConfig


class RandomPolicy:
    """B0: açık uçuş eylemlerinden eşit olasılıkla seçer."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def start(self, view: LocalView, own: Drone) -> None:
        pass

    def act(self, view: LocalView, own: Drone, mask: np.ndarray) -> Action:
        return Action(int(self.rng.choice(np.flatnonzero(mask))))


class _ZonePolicy:
    """Kendi bölgesindeki çekim listesinden sıradaki hedefi seçip oraya giden politika."""

    def __init__(self, drone: int, shape: tuple[int, int], cfg: DroneConfig, sensor: SensorConfig):
        self.cfg, self.footprint = cfg, sensor.footprint[SURVEY]
        self.noise_var = sensor.sigma[SURVEY] ** 2
        self.tasks = home_tasks(*shape, drone, self.footprint)

    def start(self, view: LocalView, own: Drone) -> None:
        self.target: Task | None = None

    def _cells(self, a: np.ndarray, t: Task) -> np.ndarray:
        r = self.footprint // 2
        return a[t.y - r : t.y + r + 1, t.x - r : t.x + r + 1]

    def _open(self, view: LocalView, own: Drone) -> list[Task]:
        """Taranmamış yeri olan ve bataryanın gidip dönmeye yettiği çekimler."""
        scanned, c = view.scanned, self.cfg
        cost = lambda t: c.move * (distance(own.pos, (t.y, t.x)) + distance((t.y, t.x), own.base)) + c.survey  # noqa: E731
        return [t for t in self.tasks if cost(t) <= own.battery and not self._cells(scanned, t).all()]

    def act(self, view: LocalView, own: Drone, mask: np.ndarray) -> Action:
        if mask.sum() == 1:
            return Action(int(np.flatnonzero(mask)[0]))
        if self.target is None or self._cells(view.scanned, self.target).all():
            tasks = self._open(view, own)
            self.target = self._choose(tasks, view, own) if tasks else None
        return Action.RETURN if self.target is None else steer(own.pos, self.target)

    def _choose(self, tasks: Sequence[Task], view: LocalView, own: Drone) -> Task:
        raise NotImplementedError


class StripPolicy(_ZonePolicy):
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


class VariancePolicy(_ZonePolicy):
    """B2a: enerji başına belirsizliği en çok azaltacak, henüz taranmamış çekim.

    Doğrudan ölçüm varyansını kullanır; bu varyans ölçülen değere bağlı değildir, politika bu
    yüzden sürprize tepki vermez. Eşitlikte rotadaki ilk çekim seçilir.
    """

    def _choose(self, tasks, view, own) -> Task:
        var = view.belief.direct.var
        drop = np.where(view.scanned, 0.0, var - 1.0 / (1.0 / var + 1.0 / self.noise_var))
        cost = [self.cfg.move * distance(own.pos, (t.y, t.x)) + self.cfg.survey for t in tasks]
        return tasks[int(np.argmax([self._cells(drop, t).sum() / c for t, c in zip(tasks, cost)]))]


POLICIES = ("random", "strip", "variance")


def make_policies(name: str, env: AgriSwarmEnv, seed: int = 0) -> tuple:
    """İki drone için aynı türden politika."""
    if name == "random":
        return tuple(RandomPolicy(int(s)) for s in np.random.SeedSequence(seed).generate_state(2))
    kind = {"strip": StripPolicy, "variance": VariancePolicy}[name]
    return tuple(kind(i, env.shape, env.drone, env.sensor) for i in (0, 1))


def fly(env: AgriSwarmEnv, policies: Sequence) -> tuple[list[StepRecord], np.ndarray]:
    """``reset`` edilmiş uçuşu bitir; (adım kayıtları, drone başına toplam ödül)."""
    drones, views = env.flight.drones, env.info.views
    for p, v, d in zip(policies, views, drones):
        p.start(v, d)
    steps, total = [], np.zeros(2)
    masks = [env.action_mask(i)[0] for i in (0, 1)]
    while env.agents:
        acts = {a: (policies[i].act(views[i], drones[i], masks[i]), 0) for i, a in enumerate(AGENTS)}
        obs, reward, *_ = env.step(acts)
        masks = [obs[a]["action_mask"][0] for a in AGENTS]
        steps.append(env.last_step)
        total += [reward[a] for a in AGENTS]
    return steps, total
