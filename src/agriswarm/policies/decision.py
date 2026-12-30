"""İnceleyen karşılaştırma politikaları (T09): sabit eşik ve beklenen değer. Öğrenme yoktur.

İkisi de temel şerit rotasını uçar, yalnız kendi ``LocalView``'unu kullanır ve incelemeleri bitince
rotasına döner. Inspection sensörü olmayan drone (A, D-054) yalnız tarar; beklenen değer
politikasında incelemeye değer bulduğu yer için ötekini çağırır.

Eşik (B2b): son çekimde |z| eşiği aşan hücreyi ve dört komşusunu inceler; bedele bakmaz (D-051).

Beklenen değer (B2c): incelemenin beklenen takım ödülünü, aynı enerjiyle yapılacak taramanın
değeriyle karşılaştırır (D-052). Gizli olay etiketinin yerine modelin p = P(|w| > delta)'sı geçer:
    değer(h) = info_weight * (1 + (event_weight - 1) * p) * varyans oranındaki azalma
             + risk(p) - E[risk(p')],   p': olası ölçümden sonraki olasılık
    net(h)   = değer(h) - enerji_bedeli * (inceleme + yol)
Komşu hücrelerin riskindeki azalma sayılmaz. Yalnız ölçümü elinde olan hücreler adaydır; taranmamış
yeri planlı Survey zaten görecektir.
"""

from typing import NamedTuple

import numpy as np

from agriswarm.env.change import ChangeBelief
from agriswarm.env.drone import WORKING, Action, Drone, Task, distance, steer
from agriswarm.env.observation import LocalView
from agriswarm.env.reward import RewardConfig, model_risk
from agriswarm.env.sensor import INSPECTION
from agriswarm.policies.baselines import StripPolicy, around_base

Z_LIMIT = 3.0  # D-051
CROSS = ((0, 0), (0, -1), (-1, 0), (0, 1), (1, 0))
HELP_RADIUS = 2  # yardımda, çağrılan hücrenin çevresinde bakılan adaylar


class _InspectingStrip(StripPolicy):
    """Şerit rotası + sıradaki incelemeler. Alt sınıf ``_plan`` ile hücre seçer."""

    @property
    def can_inspect(self) -> bool:
        return self.drone in self.cfg.inspectors

    def start(self, view: LocalView, own: Drone) -> None:
        super().start(view, own)
        self.plan: list[tuple[int, int]] = []
        self.inspected: set[tuple[int, int]] = set()

    def _next(self, view: LocalView, own: Drone, mask: np.ndarray) -> Action:
        if self.can_inspect and not self.plan:
            self.plan = self._plan(view, own)
        if self.plan:
            a = around_base(steer(own.pos, Task(INSPECTION, *self.plan[0])), own, mask)
            if mask[a]:
                if a == Action.INSPECT:
                    self.inspected.add(self.plan.pop(0))
                return a
            self.plan = []  # enerji yetmiyor veya yol kapalı
        return super()._next(view, own, mask)

    def _around(self, view: LocalView, center: tuple[int, int], radius: int) -> list[tuple[int, int]]:
        """Merkezin çevresinde ölçümü elinde olan hücreler."""
        (y, x), (h, w) = center, view.scanned.shape
        ys, xs = range(max(y - radius, 0), min(y + radius + 1, h)), range(max(x - radius, 0), min(x + radius + 1, w))
        return [(i, j) for i in ys for j in xs if view.belief.count[i, j] > 0]

    def _plan(self, view: LocalView, own: Drone) -> list[tuple[int, int]]:
        raise NotImplementedError


class ThresholdPolicy(_InspectingStrip):
    def _plan(self, view, own):
        if self.last != (own.pos, Action.SURVEY):
            return []
        z = surprise(view.belief)
        cells = self._around(view, own.pos, self.footprint // 2)
        worst = max(cells, key=lambda c: abs(z[c]))
        if abs(z[worst]) <= Z_LIMIT:
            return []
        near = [(worst[0] + dy, worst[1] + dx) for dy, dx in CROSS]
        (h, w) = view.scanned.shape
        return [c for c in near if 0 <= c[0] < h and 0 <= c[1] < w and c not in self.inspected]


def surprise(belief: ChangeBelief) -> np.ndarray:
    """Hücrenin bugünkü ölçümlerinin, uçuş başındaki beklentiden standart sapma cinsinden farkı."""
    b, f = belief.direct, belief.forecast
    return (b.mean - f.mu0) / np.sqrt(np.maximum(f.P0 - b.var, 1e-300))


def measurement_value(
    belief: ChangeBelief, ys: np.ndarray, xs: np.ndarray, noise_var: float, cfg: RewardConfig, floor: float = 0.0
) -> np.ndarray:
    """Hücre başına bir ölçümün beklenen ödülü. Üst sınırı ``floor``'u geçmeyen hücrede 0 döner."""
    n, p = belief.direct.novel_var[ys, xs], belief.prob_change_beyond(cfg.delta)[ys, xs]
    info = cfg.info_weight * (1 + (cfg.event_weight - 1) * p) * (n - 1 / (1 / n + 1 / noise_var)) / belief.forecast.P0[ys, xs]
    out, risk = np.zeros(len(ys)), model_risk(p, cfg)
    k = info + risk > floor  # risk en çok kendisi kadar azalabilir
    if k.any():
        weight, after = belief.prob_after(ys[k], xs[k], noise_var, cfg.delta)
        out[k] = info[k] + risk[k] - (weight * model_risk(after, cfg)).sum(1)
    return out


class Answer(NamedTuple):
    """Bir çağrıya verilen cevabın hesabı (inceleme çıktısı için)."""

    t: int
    event: tuple[int, int]
    distance: int
    cells: tuple[tuple[int, int], ...]  # incelenmeye değen hücreler
    value: float
    work: float  # incelemelerin ve aralarındaki yolun bedeli
    travel: float  # gidiş ve dönüşün bedeli
    go: bool


class ValuePolicy(_InspectingStrip):
    def __init__(self, drone, shape, cfg, sensor, reward: RewardConfig):
        super().__init__(drone, shape, cfg, sensor)
        self.reward, self.inspect_var = reward, sensor.sigma[INSPECTION] ** 2

    def start(self, view: LocalView, own: Drone) -> None:
        super().start(view, own)
        self.price = self._energy_price(view)
        self.answers: list[Answer] = []
        self.handled = -1

    def _energy_price(self, view: LocalView) -> float:
        """Bir enerjinin taramadaki karşılığı: uçuş başındaki ortalama hücre değeri ve kesilmeyen ceza."""
        f, r = view.belief.forecast, self.reward
        keys = np.stack([f.V, f.P0, view.missed], axis=-1).reshape(-1, 3)
        _, first, count = np.unique(keys, axis=0, return_index=True, return_counts=True)
        ys, xs = np.unravel_index(first, view.missed.shape)
        value = measurement_value(view.belief, ys, xs, self.noise_var, r)
        value = value + r.unscanned_cost * np.minimum(view.missed[ys, xs] + 1, r.max_skips)
        n, c = self.footprint, self.cfg
        return n**2 * float(np.average(value, weights=count)) / (n * c.move + c.survey) + r.energy_weight

    def _values(self, view: LocalView, cells: list[tuple[int, int]], floor: float) -> np.ndarray:
        ys, xs = np.array(cells).T
        return measurement_value(view.belief, ys, xs, self.inspect_var, self.reward, floor)

    def _plan(self, view, own):
        help_ = self._answer(view, own)
        if help_:
            return help_
        cells = self._around(view, own.pos, self.footprint // 2)
        if not cells:
            return []
        c = self.cfg
        cost = self.price * np.array([c.inspection + c.move * distance(own.pos, k) for k in cells])
        net = self._values(view, cells, float(cost.min())) - cost
        k = int(np.argmax(net))
        return [cells[k]] if net[k] > 0 else []

    def _answer(self, view: LocalView, own: Drone) -> list[tuple[int, int]]:
        """Yeni çağrı: gitmenin beklenen değeri, ertelenen taramayı aşıyorsa incelenecek hücreler."""
        now = view.other.t + 1  # son yayın bir adım öncesinindir (D-024)
        call = view.call(now)
        if call is None or call.t <= self.handled:
            return []
        self.handled, event, c = call.t, (call.event.y, call.event.x), self.cfg
        each = self.price * (c.inspection + c.move)
        cells = [k for k in self._around(view, event, HELP_RADIUS) if k not in self.inspected]
        values = self._values(view, cells, each) if cells else np.zeros(0)
        good, far = values > each, distance(own.pos, event)
        chosen = tuple(k for k, g in zip(cells, good) if g)
        value, work, travel = float(values[good].sum()), each * len(chosen), self.price * 2 * c.move * far
        self.answers.append(Answer(now, event, far, chosen, value, work, travel, value > work + travel))
        return list(chosen) if self.answers[-1].go else []

    def wants_call(self, view, own, cell) -> bool:
        """İnceleme oradaki bir drone için değerli, ama kendisi yapmayacak (sensör, yol veya enerji yüzünden)."""
        if 1 - self.drone not in self.cfg.inspectors or view.other.status != WORKING or self.plan or cell in self.inspected:
            return False
        c, far = self.cfg, distance(own.pos, cell)
        worth = float(self._values(view, [cell], self.price * c.inspection)[0])
        if worth <= self.price * c.inspection:
            return False
        if not self.can_inspect:
            return True
        need = c.inspection + c.move * (far + distance(cell, own.base))
        return worth <= self.price * (c.inspection + c.move * far) or need > own.battery
