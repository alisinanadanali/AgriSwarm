"""Drone'ların bildikleri: yayın, yardım çağrısı ve actor girdisi (T04).

Üç bilgi kümesi ayrıdır:
    LocalView      drone'un kendi ölçümleri + kendisine ULAŞMIŞ mesajlar -> actor_obs
    central        iki drone'un tekil ölçümleri; yalnız eğitim ve değerlendirme
    gizli harita   bu modüle hiç girmez

Zaman: t adımında gönderilen mesaj en erken t + delay_steps kararında görünür. Bir ölçüm,
onu alan drone'a bir sonraki kararda açılır; bu yüzden t'deki ölçümün çağrısı en erken
t+1'de gönderilir ve t+2'de görülür.

Çağrı, onu tetikleyen çekimin ölçümlerini taşır (D-043); alıcı bunları ölçüm kimliğiyle bir kez
kendi haritasına işler. Başka ham ölçüm paylaşılmaz; "taradım" yayını belief'i değiştirmez.
"""

from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np

from agriswarm.env.change import ChangeBelief, ChangeConfig, Innovation
from agriswarm.env.drone import LANDED, RETURNING, WORKING, Drone, Flight, Shot, distance, home_tasks
from agriswarm.env.field import make_zones
from agriswarm.env.forecast import Forecast
from agriswarm.env.sensor import SURVEY, MeasurementId, Observation

STATUSES = (WORKING, RETURNING, LANDED)
WINDOW_LAYERS = ("in_grid", "scanned", "missed", "w_mean", "w_std", "event_prob")
COARSE_LAYERS = ("unscanned", "missed", "max_abs_w", "max_event_prob")
CENTRAL_LAYERS = ("scanned", "missed", "w_mean", "w_std", "event_prob")
VECTOR_FIELDS = (
    "y", "x", "battery", "home_distance", "returning", "landed", "inspecting", "unscanned",
    "other_dy", "other_dx", "other_working", "other_returning", "other_landed", "other_battery",
    "call", "call_dy", "call_dx", "call_z", "call_event_prob", "call_age", "call_time_left",
    "own_call_time_left",
)  # fmt: skip


@dataclass(frozen=True)
class ObservationConfig:
    window_radius: int
    coarse_blocks: tuple[int, int]  # (satır, sütun)
    delay_steps: int
    call_valid_strips: int

    @classmethod
    def from_dict(cls, d: dict) -> "ObservationConfig":
        rows, cols = d["coarse_blocks"]
        cfg = cls(d["window_radius"], (rows, cols), d["delay_steps"], d["call_valid_strips"])
        for v in (cfg.window_radius, rows, cols, cfg.delay_steps, cfg.call_valid_strips):
            if type(v) is not int or v < 1:
                raise ValueError("observation değerleri pozitif tamsayı olmalı")
        return cfg


class Status(NamedTuple):
    """Her adım sonunda yayınlanan durum. ``scan``: o adımda biten Survey'in merkezi."""

    t: int
    pos: tuple[int, int]
    status: str
    scan: tuple[int, int] | None
    battery: int  # geçiş hakkını öngörmek için (D-045)


class Call(NamedTuple):
    """Yardım çağrısı. Kimliği, çağrıya yol açan ölçümün kimliğidir; konum ve zaman oradadır."""

    event: MeasurementId
    t: int  # gönderildiği adım
    z: float  # işaretli sapma; pozitif: beklenenden kötü, negatif: beklenenden iyi
    event_prob: float  # gönderenin haritasındaki olay olasılığı; yönü z söyler
    expires: int  # görülebileceği son karar adımı
    shot: tuple[Observation, ...]  # tetikleyen çekimin ölçümleri


class ActorObs(NamedTuple):
    """Boyutları tarla ölçüsünden bağımsız actor girdisi (float32)."""

    window: np.ndarray  # (WINDOW_LAYERS, 2r+1, 2r+1), merkezde drone
    coarse: np.ndarray  # (COARSE_LAYERS, satır, sütun)
    vector: np.ndarray  # (VECTOR_FIELDS,)


class CentralState(NamedTuple):
    """Yalnız eğitimdeki critic için. Gizli haritayı içermez."""

    actors: tuple[ActorObs, ActorObs]
    maps: np.ndarray  # (CENTRAL_LAYERS, H, W): iki drone'un ölçümleri birlikte
    time: float  # t / batarya kapasitesi


def strip_steps(height: int, width: int, footprint: int) -> int:
    """Temel uçuşta bir şeridin başından sonrakinin başına kadar geçen adım."""
    tasks = home_tasks(height, width, 0, footprint)
    n = len({t.x for t in tasks})
    return n + sum(distance((a.y, a.x), (b.y, b.x)) for a, b in zip(tasks[:n], tasks[1 : n + 1]))


def _mark(mask: np.ndarray, center: tuple[int, int], footprint: int) -> None:
    (y, x), r = center, footprint // 2
    mask[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1] = True


def _squash(missed: np.ndarray) -> np.ndarray:
    """Atlanan uçuş sayısı -> [0, 1); dizi sonsuz olduğundan sayının üst sınırı yok."""
    return missed / (missed + 1.0)


class LocalView:
    """Bir drone'un bildiği her şey."""

    def __init__(self, drone: int, belief: ChangeBelief, missed: np.ndarray, other_base: tuple[int, int], other_battery: int):
        self.drone, self.belief, self.missed = drone, belief, missed
        self.reported = np.zeros(missed.shape, dtype=bool)  # diğerinin bildirdiği taranmış hücreler
        self.other = Status(-1, other_base, WORKING, None, other_battery)  # başlangıç herkesçe bilinir
        self.own_call: Call | None = None
        self._inbox_call: Call | None = None

    @property
    def scanned(self) -> np.ndarray:
        return self.belief.covered | self.reported

    def call(self, now: int) -> Call | None:
        """Diğer drone'un etkin çağrısı; süresi dolduysa yok."""
        return _active(self._inbox_call, now)

    def receive(self, msg: Status | Call, footprint: int) -> None:
        if isinstance(msg, Call):
            self._inbox_call = msg  # yenisi eskisinin yerine geçer
            self.belief.update(msg.shot)  # ölçümler kalır; görülmüş kimlik atlanır
            return
        self.other = msg
        if msg.scan is not None:
            _mark(self.reported, msg.scan, footprint)


def _active(call: Call | None, now: int) -> Call | None:
    return call if call is not None and now <= call.expires else None


class TeamInfo:
    """Bir uçuş boyunca iki yerel görünümü, mesaj hattını ve merkezi haritayı yürütür."""

    def __init__(
        self,
        flight: Flight,
        flight_index: int,
        forecast: Forecast,
        missed: np.ndarray,
        change: ChangeConfig,
        cfg: ObservationConfig,
        survey_footprint: int,
    ):
        shape = (flight.height, flight.width)
        if forecast.mu0.shape != shape or missed.shape != shape:
            raise ValueError("tahmin, eksik haritası ve uçuş aynı ölçüde olmalı")
        if any(n % b for n, b in zip(shape, cfg.coarse_blocks)):
            raise ValueError("tarla, kaba özet bloklarına tam bölünmeli")
        self.cfg, self.footprint = cfg, survey_footprint
        self.capacity = tuple(d.battery for d in flight.drones)
        self.call_valid = cfg.call_valid_strips * strip_steps(*shape, survey_footprint)
        self.zones = make_zones(flight.width, flight.height)
        self.missed = missed.copy()
        new = lambda: ChangeBelief(forecast, change, flight_index)  # noqa: E731
        self.views = tuple(LocalView(i, new(), self.missed, flight.drones[1 - i].base, self.capacity[1 - i]) for i in (0, 1))
        self.central = new()
        self.t = flight.t
        self._queue: list[tuple[int, int, Status | Call]] = []  # (varış, alıcı, mesaj)

    def make_call(self, drone: int, innovation: Innovation) -> Call:
        """Bu adımda gönderilecek çağrı; yalnız gönderenin zaten bildiği ölçüm için."""
        view, e = self.views[drone], innovation.id
        if e.drone != drone or not view.belief.direct.has_seen(e):
            raise ValueError("çağrı yalnız kendi alınmış ölçümü için yapılabilir")
        p = float(view.belief.event_prob[e.y, e.x])
        return Call(e, self.t, innovation.z, p, self.t + self.call_valid, view.belief.direct.shot(e))

    def advance(
        self,
        flight: Flight,
        shots: Sequence[Shot],
        observations: Sequence[Observation],
        calls: Sequence[Call | None] = (None, None),
    ) -> tuple[list[Innovation], list[Innovation]]:
        """``flight.step``'ten hemen sonra: ölçümleri işle, mesajları gönder ve teslim et.

        ``calls``: aynı adımın kararında gönderilen çağrılar. Dönen sürprizler sahibine özeldir.
        """
        t = self.t
        if flight.t != t + 1:
            raise ValueError("advance her uçuş adımından sonra bir kez çağrılmalı")
        for i, call in enumerate(calls):
            if call is not None and (call.event.drone != i or call.t != t):
                raise ValueError("çağrı bu adımda ve kendi göndereni tarafından yapılmalı")

        out = tuple(v.belief.update([o for o in observations if o.id.drone == i]) for i, v in enumerate(self.views))
        self.central.update(observations)

        scans = {s.drone: (s.y, s.x) for s in shots if s.mode == SURVEY}
        for i, d in enumerate(flight.drones):
            self._queue.append((t + self.cfg.delay_steps, 1 - i, Status(t, d.pos, d.status, scans.get(i), d.battery)))
            if calls[i] is not None:
                self.views[i].own_call = calls[i]
                self._queue.append((t + self.cfg.delay_steps, 1 - i, calls[i]))
        self.t = flight.t
        for _, to, msg in (m for m in self._queue if m[0] <= self.t):
            self.views[to].receive(msg, self.footprint)
        self._queue = [m for m in self._queue if m[0] > self.t]
        return out

    def actor_obs(self, drone: int, own: Drone) -> ActorObs:
        """``own`` yalnız drone'un kendi durumudur; diğerinin durumu ancak mesajdan gelir."""
        v, b = self.views[drone], self.views[drone].belief
        h, w = self.zones.shape
        scanned, missed = v.scanned, _squash(v.missed)
        w_mean, event = b.w_mean, b.event_prob

        r = self.cfg.window_radius
        ys, xs = np.arange(own.pos[0] - r, own.pos[0] + r + 1), np.arange(own.pos[1] - r, own.pos[1] + r + 1)
        iy, ix = np.flatnonzero((ys >= 0) & (ys < h)), np.flatnonzero((xs >= 0) & (xs < w))
        layers = (np.ones((h, w)), scanned, missed, w_mean, np.sqrt(b.w_var), event)
        window = np.zeros((len(layers), 2 * r + 1, 2 * r + 1), dtype=np.float32)  # grid dışı: 0
        cells = np.s_[ys[iy[0]] : ys[iy[-1]] + 1, xs[ix[0]] : xs[ix[-1]] + 1]
        for k, a in enumerate(layers):
            window[k, iy[0] : iy[-1] + 1, ix[0] : ix[-1] + 1] = a[cells]

        rows, cols = self.cfg.coarse_blocks
        block = lambda a: a.reshape(rows, h // rows, cols, w // cols)  # noqa: E731
        coarse = np.stack([
            block(~scanned).mean((1, 3)),
            block(missed).mean((1, 3)),
            block(np.abs(w_mean)).max((1, 3)),
            block(event).max((1, 3)),
        ]).astype(np.float32)  # fmt: skip

        cap, size = self.capacity[drone], np.array([max(h - 1, 1), w - 1])
        rel = lambda p: tuple((np.array(p) - own.pos) / size)  # noqa: E731
        call, mine = v.call(self.t), _active(v.own_call, self.t)
        call_part = (0.0,) * 7
        if call is not None:
            call_part = (
                1.0, *rel((call.event.y, call.event.x)), call.z, call.event_prob,
                (self.t - call.event.t) / self.call_valid, (call.expires - self.t) / self.call_valid,
            )  # fmt: skip
        vector = np.array([
            *(np.array(own.pos) / size),
            own.battery / cap,
            distance(own.pos, own.base) / cap,
            own.status == RETURNING, own.status == LANDED, own.busy > 0,
            (~scanned).mean(),
            *rel(v.other.pos), *(v.other.status == s for s in STATUSES),
            v.other.battery / self.capacity[1 - drone],
            *call_part,
            0.0 if mine is None else (mine.expires - self.t) / self.call_valid,
        ], dtype=np.float32)  # fmt: skip
        return ActorObs(window, coarse, vector)

    def central_state(self, flight: Flight) -> CentralState:
        b = self.central
        maps = np.stack([b.covered, _squash(self.missed), b.w_mean, np.sqrt(b.w_var), b.event_prob])
        actors = tuple(self.actor_obs(i, d) for i, d in enumerate(flight.drones))
        return CentralState(actors, maps.astype(np.float32), self.t / max(self.capacity))
