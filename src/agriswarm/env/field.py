"""Sentetik tarla: gizli gerçek stres haritası ve sorumluluk bölgeleri (T01).

Koordinat kuralı: diziler (height, width) biçimindedir ve [y, x] ile indekslenir.
Tüm uzunluklar hücre birimindedir; ``cell_size_m`` yalnızca raporlama içindir.

Stres modeli (sentetik, fiziksel kalibrasyon değildir):
    (x', y')  = (x + w_x(x, y), y + w_y(x, y))              # domain warping
    E_k       = exp(-0.5 * [(u_k / a_k)^2 + (v_k / b_k)^2])  # eliptik zarf, döndürülmüş
                u_k, v_k: (x' - cx_k, y' - cy_k) vektörünün theta_k yönüne göre bileşenleri
                a_k = sigma_k * sqrt(ar_k), b_k = sigma_k / sqrt(ar_k)
    hot       = max_k peak_k * E_k * max(0, 1 + tau * n_tex)  # yama içi doku
    stress    = clip(max(background, hot), 0, 1)              # 0 sağlıklı, 1 maksimum stres
w_x, w_y, n_tex ve background düzgün (value-noise) alanlardır.
"""

from dataclasses import dataclass

import numpy as np

ZONE_A = 0  # sol yarı
ZONE_B = 1  # sağ yarı


@dataclass(frozen=True)
class FieldConfig:
    width: int
    height: int
    cell_size_m: float
    n_clusters: tuple[int, int]
    peak_severity: tuple[float, float]
    sigma_cells: tuple[float, float]
    aspect_ratio: tuple[float, float]
    warp_amplitude_cells: float
    warp_scale_cells: float
    texture_amplitude: float
    texture_scale_cells: float
    background_max: float
    background_scale_cells: float

    @classmethod
    def from_dict(cls, d: dict) -> "FieldConfig":
        pair_i = lambda k: tuple(int(v) for v in d[k])  # noqa: E731
        pair_f = lambda k: tuple(float(v) for v in d[k])  # noqa: E731
        cfg = cls(
            width=int(d["width"]),
            height=int(d["height"]),
            cell_size_m=float(d["cell_size_m"]),
            n_clusters=pair_i("n_clusters"),
            peak_severity=pair_f("peak_severity"),
            sigma_cells=pair_f("sigma_cells"),
            aspect_ratio=pair_f("aspect_ratio"),
            warp_amplitude_cells=float(d["warp_amplitude_cells"]),
            warp_scale_cells=float(d["warp_scale_cells"]),
            texture_amplitude=float(d["texture_amplitude"]),
            texture_scale_cells=float(d["texture_scale_cells"]),
            background_max=float(d["background_max"]),
            background_scale_cells=float(d["background_scale_cells"]),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.width < 2 or self.height < 1:
            raise ValueError("grid en az 2x1 olmalı")
        if self.width % 2:
            raise ValueError("dikey eşit bölge ayrımı için width çift olmalı")
        if self.cell_size_m <= 0:
            raise ValueError("cell_size_m pozitif olmalı")
        for name in ("n_clusters", "peak_severity", "sigma_cells", "aspect_ratio"):
            lo, hi = getattr(self, name)
            if lo > hi:
                raise ValueError(f"{name}: min > max")
        if self.n_clusters[0] < 0:
            raise ValueError("n_clusters negatif olamaz")
        if not (0.0 <= self.peak_severity[0] and self.peak_severity[1] <= 1.0):
            raise ValueError("peak_severity [0, 1] içinde olmalı")
        if self.sigma_cells[0] <= 0:
            raise ValueError("sigma_cells pozitif olmalı")
        if self.aspect_ratio[0] < 1.0:
            raise ValueError("aspect_ratio >= 1 olmalı")
        if self.warp_amplitude_cells < 0:
            raise ValueError("warp_amplitude_cells negatif olamaz")
        if not 0.0 <= self.texture_amplitude < 1.0:
            raise ValueError("texture_amplitude [0, 1) içinde olmalı")
        if not 0.0 <= self.background_max <= 1.0:
            raise ValueError("background_max [0, 1] içinde olmalı")
        for name in ("warp_scale_cells", "texture_scale_cells", "background_scale_cells"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} pozitif olmalı")

    @property
    def area_ha(self) -> float:
        return self.width * self.height * self.cell_size_m**2 / 10_000


@dataclass(frozen=True)
class Cluster:
    cx: float  # x merkezi (hücre)
    cy: float  # y merkezi (hücre)
    sigma: float  # geometrik ortalama yarıçap (hücre)
    aspect: float  # büyük/küçük eksen oranı (>= 1)
    theta: float  # büyük eksen yönü (radyan, [0, pi))
    peak: float


@dataclass(frozen=True)
class Field:
    stress: np.ndarray  # (H, W) float64, [0, 1] — GİZLİ gerçeklik
    zone: np.ndarray  # (H, W) int8, ZONE_A / ZONE_B
    clusters: tuple[Cluster, ...]
    config: FieldConfig

    def zone_mask(self, zone_id: int) -> np.ndarray:
        return self.zone == zone_id


def make_zones(width: int, height: int) -> np.ndarray:
    """Sabit dikey ayrım: x < width/2 → A, diğerleri → B."""
    zone = np.full((height, width), ZONE_B, dtype=np.int8)
    zone[:, : width // 2] = ZONE_A
    return zone


def smooth_noise(
    rng: np.random.Generator, h: int, w: int, scale: float, octaves: int = 3
) -> np.ndarray:
    """Çok oktavlı value noise, değerler [-1, 1] içinde.

    Her oktavda ``scale`` hücre aralıklı kaba gridde U(-1, 1) değerleri çekilir ve
    smoothstep ağırlıklı bilineer interpolasyonla büyütülür; oktav genliği yarıya iner.
    """
    out = np.zeros((h, w))
    amp, total = 1.0, 0.0
    for o in range(octaves):
        s = max(scale / 2**o, 1.0)
        grid = rng.uniform(-1.0, 1.0, size=(int(np.ceil(h / s)) + 2, int(np.ceil(w / s)) + 2))
        y, x = np.arange(h) / s, np.arange(w) / s
        y0, x0 = y.astype(int), x.astype(int)
        fy, fx = (y - y0)[:, None], (x - x0)[None, :]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        g00, g01 = grid[np.ix_(y0, x0)], grid[np.ix_(y0, x0 + 1)]
        g10, g11 = grid[np.ix_(y0 + 1, x0)], grid[np.ix_(y0 + 1, x0 + 1)]
        out += amp * (
            g00 * (1 - fx) * (1 - fy) + g01 * fx * (1 - fy) + g10 * (1 - fx) * fy + g11 * fx * fy
        )
        total += amp
        amp *= 0.5
    return out / total


def cluster_envelope(dx: np.ndarray, dy: np.ndarray, c: Cluster) -> np.ndarray:
    """Döndürülmüş eliptik Gaussian zarf, (dx, dy) = nokta - merkez. Değer (0, 1]."""
    cos, sin = np.cos(c.theta), np.sin(c.theta)
    u = dx * cos + dy * sin
    v = -dx * sin + dy * cos
    a = c.sigma * np.sqrt(c.aspect)
    b = c.sigma / np.sqrt(c.aspect)
    return np.exp(-0.5 * ((u / a) ** 2 + (v / b) ** 2))


def _background(rng: np.random.Generator, cfg: FieldConfig) -> np.ndarray:
    """[0, background_max] aralığına ölçeklenmiş geniş ölçekli toprak kaynaklı arka plan."""
    n = smooth_noise(rng, cfg.height, cfg.width, cfg.background_scale_cells)
    lo, hi = n.min(), n.max()
    n = (n - lo) / (hi - lo) if hi > lo else np.zeros_like(n)
    return cfg.background_max * n


def generate_field(cfg: FieldConfig, seed: int) -> Field:
    """Seed kontrollü sentetik stres haritası üret. Global RNG durumu kullanılmaz.

    RNG çekim sırası sabittir: arka plan, küme sayısı, küme parametreleri, warp, doku.
    Genlikler 0 olsa da gürültüler çekilir; böylece tek bir bileşen değişince
    diğer bileşenler aynı seed ile aynı kalır.
    """
    rng = np.random.default_rng(seed)
    h, w = cfg.height, cfg.width

    background = _background(rng, cfg)

    k = int(rng.integers(cfg.n_clusters[0], cfg.n_clusters[1] + 1))
    clusters = tuple(
        Cluster(
            cx=float(rng.uniform(0, w - 1)),
            cy=float(rng.uniform(0, h - 1)),
            sigma=float(rng.uniform(*cfg.sigma_cells)),
            aspect=float(rng.uniform(*cfg.aspect_ratio)),
            theta=float(rng.uniform(0, np.pi)),
            peak=float(rng.uniform(*cfg.peak_severity)),
        )
        for _ in range(k)
    )

    warp_x = cfg.warp_amplitude_cells * smooth_noise(rng, h, w, cfg.warp_scale_cells)
    warp_y = cfg.warp_amplitude_cells * smooth_noise(rng, h, w, cfg.warp_scale_cells)
    texture = np.maximum(
        0.0, 1.0 + cfg.texture_amplitude * smooth_noise(rng, h, w, cfg.texture_scale_cells, 2)
    )

    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    xw, yw = xs + warp_x, ys + warp_y
    hot = np.zeros((h, w))
    for c in clusters:
        hot = np.maximum(hot, c.peak * cluster_envelope(xw - c.cx, yw - c.cy, c))
    hot *= texture

    stress = np.clip(np.maximum(background, hot), 0.0, 1.0)
    return Field(stress=stress, zone=make_zones(w, h), clusters=clusters, config=cfg)


def field_summary(field: Field, threshold: float = 0.5) -> dict:
    """Ölçüm/raporlama amaçlı özet (değerlendirme; actor'a verilmez)."""
    s, cfg = field.stress, field.config
    out = {
        "grid": f"{cfg.width}x{cfg.height}",
        "area_ha": cfg.area_ha,
        "n_clusters": len(field.clusters),
        "stress_min": float(s.min()),
        "stress_max": float(s.max()),
        "stress_mean": float(s.mean()),
        f"frac_cells_ge_{threshold}": float((s >= threshold).mean()),
    }
    for name, zid in (("A", ZONE_A), ("B", ZONE_B)):
        m = field.zone_mask(zid)
        out[f"zone_{name}_cells"] = int(m.sum())
        out[f"zone_{name}_stress_sum"] = float(s[m].sum())
        out[f"zone_{name}_frac_ge_{threshold}"] = float((s[m] >= threshold).mean())
    return out
