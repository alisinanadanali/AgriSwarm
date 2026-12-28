"""Tarihler arası sentetik senaryo ve kayıtlı geçmiş (T02b).

Aynı parselin gizli durumu uçuşlar arasında ilişkili değişir, tek uçuşta sabittir.
Taban harita T01 üreticisinden değişmeden gelir; yeni bileşenler ayrı RNG akışı kullanır.
Senaryolar istatistikseldir, biyolojik süreç modeli değildir.

Geçmiş uçuşlarda her drone kendi bölgesinde şerit rotasını izler. Varsayılan ayarda rotalar
tam biter (D-020); erken biterse ulaşılmayan hücreler kayıtta yoktur.

``Parcel`` tek uçuşluk, olay türü denetlenebilen örnektir. ``Season`` aynı tarlayı sonu olmadan
uçuştan uçuşa ilerletir (T03b).

``Parcel`` ve ``Season`` GİZLİDİR (simülatör ve değerlendirme). Politika tarafı yalnız ölçüm
kaydını görür.
"""

from dataclasses import dataclass

import numpy as np

from agriswarm.env.field import Cluster, FieldConfig, cluster_envelope, generate_field, smooth_noise
from agriswarm.env.sensor import SURVEY, Observation, SensorConfig, measure

PERSISTENT = "persistent"  # kalıcı stres, yalnız küçük doğal oynama
TREND = "trend"  # olağan gelişim: mevcut stres orantılı artar
ONSET = "onset"  # son aralıkta beliren yeni yerel kötüleşme
RECOVERY = "recovery"  # geçmişte var olan ek yama son aralıkta zayıflar
KINDS = (PERSISTENT, TREND, ONSET, RECOVERY)

_SCENARIO_STREAM = 2  # sensör gürültüsünün akışından (1) ayrı
_SEASON_STREAM = 3

# Parsel seed aralıkları [ilk, son). Bir parselin bütün tarihleri tek seed'e bağlıdır;
# bu yüzden aynı parselin tarih pencereleri iki kümeye birden düşemez.
SPLITS = {
    "train": (0, 100_000),
    "validation": (100_000, 200_000),
    "test": (200_000, 300_000),
    "prior": (900_000, 901_000),  # yalnız nüfus öncülü ve q
}


def split_of(parcel_seed: int) -> str:
    for name, (lo, hi) in SPLITS.items():
        if lo <= parcel_seed < hi:
            return name
    raise ValueError(f"parsel seed'i hiçbir kümede değil: {parcel_seed}")


@dataclass(frozen=True)
class ScenarioConfig:
    n_past: int
    interval_days: float
    weights: tuple[float, ...]  # tür olasılıkları, KINDS sırasında, toplam 1
    natural_change: float  # aralık başına doğal oynamanın üst genliği
    trend_per_day: tuple[float, float]  # orantılı günlük artış
    patch_amplitude: tuple[float, float]  # yeni veya iyileşen yamanın tepe katkısı
    recovery_fraction: tuple[float, float]
    past_route_complete_prob: float  # geçmiş rotanın tam bitme olasılığı (uçuş ve drone başına)
    past_route_fraction: tuple[float, float]  # bitmediyse tamamlanan rota oranı

    @classmethod
    def from_dict(cls, d: dict) -> "ScenarioConfig":
        if set(d["weights"]) != set(KINDS):
            raise ValueError(f"weights anahtarları {KINDS} olmalı")
        w = np.array([float(d["weights"][k]) for k in KINDS])
        if (w < 0).any() or not w.sum() > 0:
            raise ValueError("weights negatif olamaz ve toplamı pozitif olmalı")
        pair = lambda k: tuple(float(v) for v in d[k])  # noqa: E731
        cfg = cls(
            n_past=int(d["n_past"]),
            interval_days=float(d["interval_days"]),
            weights=tuple(w / w.sum()),
            natural_change=float(d["natural_change"]),
            trend_per_day=pair("trend_per_day"),
            patch_amplitude=pair("patch_amplitude"),
            recovery_fraction=pair("recovery_fraction"),
            past_route_complete_prob=float(d["past_route_complete_prob"]),
            past_route_fraction=pair("past_route_fraction"),
        )
        if cfg.n_past < 1 or cfg.interval_days <= 0 or cfg.natural_change < 0:
            raise ValueError("n_past >= 1, interval_days > 0, natural_change >= 0 olmalı")
        for name in ("trend_per_day", "patch_amplitude", "recovery_fraction", "past_route_fraction"):
            lo, hi = getattr(cfg, name)
            if not 0 <= lo <= hi or (name != "trend_per_day" and hi > 1):
                raise ValueError(f"{name}: geçersiz aralık")
        if not 0 <= cfg.past_route_complete_prob <= 1:
            raise ValueError("past_route_complete_prob [0, 1] içinde olmalı")
        return cfg


@dataclass(frozen=True)
class Parcel:
    """GİZLİ gerçeklik. Uçuşlar 0..n_past-1 geçmiş, n_past bugündür."""

    seed: int
    kind: str
    days: tuple[float, ...]
    truth: np.ndarray  # (uçuş, H, W), [0, 1]
    route_fraction: np.ndarray  # (geçmiş uçuş, drone): tamamlanan rota oranı
    route_from_bottom: np.ndarray  # (geçmiş uçuş, drone) bool: rotanın başladığı kenar

    @property
    def today(self) -> int:
        return len(self.days) - 1

    @property
    def true_change(self) -> np.ndarray:
        """w = s_d - s_(d-1); yalnız değerlendirme içindir."""
        return self.truth[-1] - self.truth[-2]

    def observe(
        self, cfg: SensorConfig, *, flight: int, t: int, drone: int, mode: int, y: int, x: int
    ) -> list[Observation]:
        """O uçuşun gizli haritasından sensör çekimi."""
        return measure(self.truth[flight], cfg, seed=self.seed, flight=flight, t=t, drone=drone, mode=mode, y=y, x=x)


@dataclass(frozen=True)
class History:
    """Politikaya açık kayıt: bugünden önceki ölçümler ve bilinen tarihler."""

    shape: tuple[int, int]
    days: tuple[float, ...]  # bütün uçuş günleri; son eleman bugün
    observations: tuple[Observation, ...]

    def __post_init__(self) -> None:
        if any(o.id.flight >= self.today for o in self.observations):
            raise ValueError("geçmiş kaydı bugünün veya geleceğin ölçümünü içeremez")

    @property
    def today(self) -> int:
        return len(self.days) - 1


def _patch(rng: np.random.Generator, fc: FieldConfig) -> np.ndarray:
    """Rastgele yerde, T01 ile aynı şekil ailesinden, tepe değeri en fazla 1 olan yama."""
    h, w = fc.height, fc.width
    c = Cluster(
        cx=float(rng.uniform(0, w - 1)),
        cy=float(rng.uniform(0, h - 1)),
        sigma=float(rng.uniform(*fc.sigma_cells)),
        aspect=float(rng.uniform(*fc.aspect_ratio)),
        theta=float(rng.uniform(0, np.pi)),
        peak=1.0,
    )
    wx = fc.warp_amplitude_cells * smooth_noise(rng, h, w, fc.warp_scale_cells)
    wy = fc.warp_amplitude_cells * smooth_noise(rng, h, w, fc.warp_scale_cells)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    return cluster_envelope(xs + wx - c.cx, ys + wy - c.cy, c)


def generate_parcel(cfg: ScenarioConfig, fc: FieldConfig, seed: int, kind: str | None = None) -> Parcel:
    """Tek seed'den bütün tarihleri üret. ``kind`` verilmezse ağırlıklara göre çekilir."""
    # Her bileşenin kendi akışı var; birini değiştirmek diğerlerini kaydırmaz.
    kind_rng, natural_rng, event_rng, route_rng = (
        np.random.default_rng([seed, _SCENARIO_STREAM, i]) for i in range(4)
    )
    drawn = KINDS[int(kind_rng.choice(len(KINDS), p=cfg.weights))]
    kind = drawn if kind is None else kind
    if kind not in KINDS:
        raise ValueError(f"bilinmeyen senaryo: {kind}")

    n, h, w = cfg.n_past + 1, fc.height, fc.width
    today = cfg.n_past
    days = tuple(cfg.interval_days * i for i in range(n))
    base = generate_field(fc, seed).stress

    natural = np.zeros((n, h, w))
    for f in range(1, n):
        step = cfg.natural_change * smooth_noise(natural_rng, h, w, fc.background_scale_cells)
        natural[f] = natural[f - 1] + step

    truth = np.repeat(base[None], n, axis=0)
    if kind == TREND:
        rate = event_rng.uniform(*cfg.trend_per_day)
        truth *= 1.0 + rate * np.array(days)[:, None, None]
    elif kind == ONSET:
        truth[today] += event_rng.uniform(*cfg.patch_amplitude) * _patch(event_rng, fc)
    elif kind == RECOVERY:
        patch = event_rng.uniform(*cfg.patch_amplitude) * _patch(event_rng, fc)
        truth += patch
        truth[today] -= event_rng.uniform(*cfg.recovery_fraction) * patch
    truth = np.clip(truth + natural, 0.0, 1.0)

    shape = (cfg.n_past, 2)
    complete = route_rng.random(shape) < cfg.past_route_complete_prob
    partial = route_rng.uniform(*cfg.past_route_fraction, size=shape)
    fraction = np.where(complete, 1.0, partial)
    from_bottom = route_rng.random(shape) < 0.5
    return Parcel(seed, kind, days, truth, fraction, from_bottom)


def tile_centers(n: int, footprint: int) -> list[int]:
    """[0, n) aralığını boşluksuz kapsayan, tamamı grid içinde çekim merkezleri."""
    if n < footprint:
        raise ValueError("ayak izi alandan büyük")
    r = footprint // 2
    return [min(c, n - 1 - r) for c in range(r, n + r, footprint)]


def strip_route(
    h: int, w: int, drone: int, footprint: int, from_bottom: bool, mirrored: bool = False
) -> list[tuple[int, int]]:
    """Drone'un kendi bölgesindeki (D-006) yatay şerit rotasının (y, x) çekim merkezleri.

    ``mirrored``: rota bölge içinde sağdan başlar.
    """
    half = w // 2
    ys = tile_centers(h, footprint)
    xs = tile_centers(half, footprint)
    if mirrored:
        xs = [half - 1 - x for x in xs]
    xs = [drone * half + x for x in xs]
    if from_bottom:
        ys = ys[::-1]
    return [(y, x) for i, y in enumerate(ys) for x in (xs if i % 2 == 0 else xs[::-1])]


def record_history(parcel: Parcel, sensor: SensorConfig) -> History:
    """Geçmiş uçuşların Survey kaydı; rota nerede bittiyse kayıt da orada biter."""
    h, w = parcel.truth.shape[1:]
    out = []
    for f in range(parcel.today):
        for drone in (0, 1):
            route = strip_route(
                h, w, drone, sensor.footprint[SURVEY], bool(parcel.route_from_bottom[f, drone])
            )
            n_done = int(np.ceil(parcel.route_fraction[f, drone] * len(route)))
            for t, (y, x) in enumerate(route[:n_done]):
                out += parcel.observe(sensor, flight=f, t=t, drone=drone, mode=SURVEY, y=y, x=x)
    return History((h, w), parcel.days, tuple(out))


class Season:
    """GİZLİ gerçeklik: sonu belirsiz uçuş dizisi. Yalnız bugünkü harita tutulur.

    Her aralıkta D-012 ağırlıklarıyla bir tür çekilir; yeni kötüleşme her aralıkta olabilir.
    İyileşme, T01 taban haritasından biriken sapmanın tamamını küçültür; böylece stres uçuş
    sayısıyla sınırsız birikmez.
    """

    def __init__(self, cfg: ScenarioConfig, fc: FieldConfig, seed: int):
        self.cfg, self.fc, self.seed = cfg, fc, seed
        self.flight = 0
        self.kind: str | None = None  # bugüne gelen aralığın türü; ilk uçuşta yok
        self.base = generate_field(fc, seed).stress
        self.truth = self.base.copy()
        self.true_change = np.zeros_like(self.truth)  # w = s_d - s_(d-1); ilk uçuşta 0

    @property
    def day(self) -> float:
        return self.flight * self.cfg.interval_days

    def advance(self) -> None:
        """Bir sonraki uçuş gününe geç."""
        cfg, fc = self.cfg, self.fc
        self.flight += 1
        rng = np.random.default_rng([self.seed, _SEASON_STREAM, self.flight])
        self.kind = KINDS[int(rng.choice(len(KINDS), p=cfg.weights))]
        s = self.truth + cfg.natural_change * smooth_noise(rng, fc.height, fc.width, fc.background_scale_cells)
        if self.kind == TREND:
            s += rng.uniform(*cfg.trend_per_day) * cfg.interval_days * self.truth
        elif self.kind == ONSET:
            s += rng.uniform(*cfg.patch_amplitude) * _patch(rng, fc)
        elif self.kind == RECOVERY:
            s -= rng.uniform(*cfg.recovery_fraction) * (self.truth - self.base)
        old, self.truth = self.truth, np.clip(s, 0.0, 1.0)
        self.true_change = self.truth - old

    def observe(
        self, cfg: SensorConfig, *, t: int, drone: int, mode: int, y: int, x: int
    ) -> list[Observation]:
        """Bugünkü gizli haritadan sensör çekimi."""
        return measure(self.truth, cfg, seed=self.seed, flight=self.flight, t=t, drone=drone, mode=mode, y=y, x=x)
