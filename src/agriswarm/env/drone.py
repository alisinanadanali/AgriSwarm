"""Drone hareketi, batarya, çakışma ve dönüş (T03a).

Batarya, temel uçuşa (başladığı yarıyı şeritlerle tara, dön) tam yeter; rezerv ve ek bütçe
yoktur. İnceleme veya yardıma harcanan her birim, tarlada taranmadan kalan yerdir.
Tek sert kısıt dönüştür: geçerli her eylemden sonra, engellenmiş olsa bile, üsse varacak
enerji kalır.

Çalışma irtifasında iki drone aynı hücrede bulunamaz. RETURN geri alınamaz ve drone'a özgü
dönüş irtifasında yapılır; bu yüzden engellenmez.

Modül gizli haritayı bilmez: yalnız hangi çekimlerin tamamlandığını bildirir.
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple, Sequence

import numpy as np

from agriswarm.env.scenario import strip_route
from agriswarm.env.sensor import INSPECTION, SURVEY


class Action(IntEnum):
    NORTH = 0
    SOUTH = 1
    EAST = 2
    WEST = 3
    SURVEY = 4
    INSPECT = 5
    WAIT = 6
    RETURN = 7


MOVES = {Action.NORTH: (-1, 0), Action.SOUTH: (1, 0), Action.EAST: (0, 1), Action.WEST: (0, -1)}
SHOT_ACTION = {SURVEY: Action.SURVEY, INSPECTION: Action.INSPECT}

WORKING, RETURNING, LANDED = "working", "returning", "landed"


@dataclass(frozen=True)
class DroneConfig:
    """Enerji birimleri. Inspection dışındaki her eylem 1 adım sürer."""

    move: int
    survey: int
    inspection: int
    wait: int
    inspection_steps: int
    inspectors: tuple[int, ...]  # Inspection sensörü taşıyan drone'lar (D-054)

    @classmethod
    def from_dict(cls, d: dict) -> "DroneConfig":
        cfg = cls(**d["energy"], inspection_steps=d["inspection_steps"], inspectors=tuple(d["inspectors"]))
        if cfg.inspectors not in ((), (0,), (1,), (0, 1)):
            raise ValueError("inspectors sıralı drone numaraları olmalı")
        for name, v in vars(cfg).items():
            if name == "inspectors":
                continue
            if type(v) is not int or v < 1:
                raise ValueError(f"{name} pozitif tamsayı olmalı")
        return cfg


class Shot(NamedTuple):
    """Tamamlanan çekim; alanlar ``Parcel.observe`` argümanlarıyla aynıdır."""

    t: int
    drone: int
    mode: int
    y: int
    x: int


class Task(NamedTuple):
    """Yapılacak çekim."""

    mode: int
    y: int
    x: int


@dataclass
class Drone:
    base: tuple[int, int]
    pos: tuple[int, int]
    battery: int
    status: str = WORKING
    busy: int = 0  # süren Inspection'ın kalan adımı


def distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def bases(width: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Üst kenarın ortasında, bölge sınırının iki yanında bitişik iki üs."""
    return (0, width // 2 - 1), (0, width // 2)


def home_tasks(height: int, width: int, drone: int, footprint: int) -> list[Task]:
    """Temel uçuş: başladığı yarının şeritleri. İki rota sınıra göre ayna simetriktir."""
    route = strip_route(height, width, drone, footprint, from_bottom=False, mirrored=drone == 0)
    return [Task(SURVEY, y, x) for y, x in route]


def start_at_gap(tasks: Sequence[Task], value: np.ndarray, footprint: int) -> list[Task]:
    """Aynı şerit rotasını, eksikliğin en yoğun olduğu çekimden başlat; sonra başa sar.

    ``value``: hücre başına bakılmaya değerlik; 0 eksik değil (``FlightMemory.missed``).
    Yoğunluk, bir çekimden başlayarak rota boyunca bir şeritlik çekimin toplam değeridir;
    böylece eksik blok ortasından değil başından taranır. Eşitlikte rotadaki ilk çekim seçilir.
    """
    r = footprint // 2
    v = np.array([value[t.y - r : t.y + r + 1, t.x - r : t.x + r + 1].sum() for t in tasks], dtype=float)
    if not v.any():
        return list(tasks)
    strip = len({t.x for t in tasks})
    density = sum(np.roll(v, -i) for i in range(strip))
    k = int(np.argmax(np.where(v > 0, density, -1.0)))
    return [*tasks[k:], *tasks[:k]]


def gap_first_route(
    tasks: Sequence[Task], missed: np.ndarray, base: tuple[int, int], battery: int, cfg: DroneConfig, footprint: int
) -> list[Task]:
    """Eksikten başlayan rota; yön serbesttir (D-021'in yerine).

    İleri ve geri yönden, batarya bitince geride en az ``missed + 1`` toplamı bırakanı seçer.
    Eşitlikte ileri yön kalır.
    """

    def left(route: list[Task]) -> float:
        value, pos, used = np.zeros(missed.shape), base, 0
        for t in route:
            value[_footprint(t, footprint)] = missed[_footprint(t, footprint)] + 1.0
        for t in route:
            used += cfg.move * distance(pos, (t.y, t.x)) + cfg.survey
            if used + cfg.move * distance((t.y, t.x), base) > battery:
                break
            value[_footprint(t, footprint)] = 0
            pos = (t.y, t.x)
        return value.sum()

    return min((start_at_gap(r, missed, footprint) for r in (tasks, tasks[::-1])), key=left)


def _footprint(t: Task, footprint: int) -> tuple[slice, slice]:
    r = footprint // 2
    return np.s_[max(t.y - r, 0) : t.y + r + 1, max(t.x - r, 0) : t.x + r + 1]


def flight_energy(base: tuple[int, int], tasks: Sequence[Task], cfg: DroneConfig) -> int:
    """Üsten çıkıp çekimleri sırayla yapıp dönmenin enerjisi (engellenme yok)."""
    stops = [base, *((t.y, t.x) for t in tasks), base]
    moves = sum(distance(a, b) for a, b in zip(stops, stops[1:]))
    return cfg.move * moves + sum(cfg.survey if t.mode == SURVEY else cfg.inspection for t in tasks)


class Flight:
    """İki drone'un eşzamanlı uçuşu. Batarya temel uçuşun enerjisine eşittir."""

    def __init__(self, height: int, width: int, cfg: DroneConfig, survey_footprint: int):
        self.height, self.width, self.cfg = height, width, cfg
        self.t = 0
        self.drones = tuple(
            Drone(b, b, flight_energy(b, home_tasks(height, width, i, survey_footprint), cfg))
            for i, b in enumerate(bases(width))
        )

    @property
    def done(self) -> bool:
        return all(d.status == LANDED for d in self.drones)

    def valid_actions(self, drone: int) -> list[Action]:
        """Diğer drone'un konumunu kullanmaz; çakışma ``step`` içinde çözülür.

        İnmiş drone için liste boştur.
        """
        d, c = self.drones[drone], self.cfg
        if d.status == LANDED:
            return []
        if d.status == RETURNING:
            return [Action.RETURN]
        if d.busy:
            return [Action.INSPECT]
        spare = d.battery - c.move * distance(d.pos, d.base)  # dönüşten artan
        out = []
        for a, (dy, dx) in MOVES.items():
            y, x = d.pos[0] + dy, d.pos[1] + dx
            if not (0 <= y < self.height and 0 <= x < self.width):
                continue
            if (y, x) == self.drones[1 - drone].base:  # iniş alanı; sabit ve herkesçe bilinir
                continue
            after = d.battery - c.move - c.move * distance((y, x), d.base)
            if after >= 0 and spare >= c.wait:  # ikinci koşul: engellenirse
                out.append(a)
        for a, cost in ((Action.SURVEY, c.survey), (Action.INSPECT, c.inspection), (Action.WAIT, c.wait)):
            if spare >= cost and (a != Action.INSPECT or drone in c.inspectors):
                out.append(a)
        return out + [Action.RETURN]

    def step(self, actions: Sequence[Action | None]) -> tuple[list[Shot], list[int]]:
        """Bir adım ilerlet; (tamamlanan çekimler, engellenen drone'lar). İnmiş drone: None."""
        for i, a in enumerate(actions):
            valid = self.valid_actions(i)
            if (a is None) != (not valid) or (valid and a not in valid):
                raise ValueError(f"drone {i}: geçersiz eylem {a!r}")

        blocked = self._blocked(actions)
        shots = []
        for i, (d, a) in enumerate(zip(self.drones, actions)):
            if a is None:
                continue
            if a in MOVES:
                if i in blocked:
                    d.battery -= self.cfg.wait
                else:
                    d.battery -= self.cfg.move
                    d.pos = _shift(d.pos, a)
            elif a == Action.SURVEY:
                d.battery -= self.cfg.survey
                shots.append(Shot(self.t, i, SURVEY, *d.pos))
            elif a == Action.INSPECT:
                if not d.busy:  # enerji başta düşülür, ölçüm son adımda oluşur
                    d.battery -= self.cfg.inspection
                    d.busy = self.cfg.inspection_steps
                d.busy -= 1
                if not d.busy:
                    shots.append(Shot(self.t, i, INSPECTION, *d.pos))
            elif a == Action.WAIT:
                d.battery -= self.cfg.wait
            else:
                self._return_step(d)
        self.t += 1
        return shots, blocked

    def _blocked(self, actions: Sequence[Action | None]) -> list[int]:
        """Çalışma irtifasında hareketi engellenen drone'lar."""
        # RETURN seçen drone bu adımda çalışma irtifasından ayrılır, hücresi boşalır.
        if any(a is None or a == Action.RETURN for a in actions):
            return []
        now = [d.pos for d in self.drones]
        goal = [_shift(p, a) if a in MOVES else p for p, a in zip(now, actions)]
        if goal[0] == goal[1]:
            for i in (0, 1):
                if actions[i] not in MOVES:  # öteki yerinde duruyor
                    return [1 - i]
            a, b = (d.battery for d in self.drones)  # az enerjisi kalan geçer (D-045)
            first = int(goal[0][1] >= self.width // 2) if a == b else int(b < a)  # eşitse yarı kuralı
            return [1 - first]
        if goal[0] == now[1] and goal[1] == now[0]:  # yer değiştirme: ikisi de geçemez
            return [0, 1]
        return []

    def _return_step(self, d: Drone) -> None:
        """Önce yatay, sonra kendi üs sütununda dikey: diğer üssün üzerinden geçmez."""
        d.status = RETURNING
        (y, x), (by, bx) = d.pos, d.base
        if d.pos != d.base:
            d.battery -= self.cfg.move
            d.pos = (y, x + (1 if bx > x else -1)) if x != bx else (y + (1 if by > y else -1), x)
        if d.pos == d.base:
            d.status = LANDED


def _shift(pos: tuple[int, int], a: Action) -> tuple[int, int]:
    dy, dx = MOVES[a]
    return pos[0] + dy, pos[1] + dx


def steer(pos: tuple[int, int], task: Task) -> Action:
    """Çekime doğru bir adım (önce yatay); oradaysa çekim."""
    if pos[1] != task.x:
        return Action.EAST if task.x > pos[1] else Action.WEST
    if pos[0] != task.y:
        return Action.SOUTH if task.y > pos[0] else Action.NORTH
    return SHOT_ACTION[task.mode]


def follow(flight: Flight, drone: int, tasks: Sequence[Task]) -> Action | None:
    """Sabit planı izle: sıradaki çekime git ve çek. Plan bitince veya enerji yetmeyince dön."""
    valid = flight.valid_actions(drone)
    if len(valid) <= 1:  # inmiş, dönüyor veya Inspection sürüyor
        return valid[0] if valid else None
    if not tasks:
        return Action.RETURN
    a = steer(flight.drones[drone].pos, tasks[0])
    return a if a in valid else Action.RETURN
