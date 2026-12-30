"""Bugünkü değişimin tahmini: sürpriz ve sınırlı komşuluk aktarımı (T02c).

Model, dondurulan beklentiden sapma üzerindedir:
    s_d = mu0 + w + e,   e ~ N(0, V) hücreler arası bağımsız (geçmişin hatası)
    w: iki bileşenli karışım. Bir hücrenin yakın çevresi
       (1 - event_prob) olasılıkla olağan (küçük varyans v0),
       event_prob olasılıkla seyrek olaydır (büyük varyans v1).
       Her bileşende Cov(w_i, w_j) = v_k * rho(uzaklık), rho = exp(-uzaklık² / 2l²).
Toplam değişim varyansı P0 - V = q * gün olarak korunur (D-013).

YAKLAŞIKTIR: her hücre yalnız l * CUTOFF içindeki en yakın ``max_neighbors`` ölçülmüş
hücreyle, küçük bir yerel sistemde çözülür; olay hipotezi de hücre başına yereldir.

Yalnız ``Forecast`` ve ``Observation`` kullanır, gizli haritaya erişmez.
Komşudan gelen bilgi ``covered``, ``count`` ve ``last_t`` alanlarını değiştirmez.
"""

from dataclasses import dataclass
from math import erfc
from typing import Iterable, NamedTuple

import numpy as np

from agriswarm.env.belief import Belief
from agriswarm.env.forecast import Forecast
from agriswarm.env.sensor import MeasurementId, Observation

CUTOFF = 3.0  # bu kadar ilişki uzunluğundan ötesi (rho < 0,012) yok sayılır


@dataclass(frozen=True)
class ChangeConfig:
    corr_length_cells: float  # l; 0: hücreler ilişkisiz
    max_neighbors: int  # hücre başına kullanılan en fazla ölçülmüş hücre
    event_prob: float  # seyrek olay bileşeninin öncül olasılığı
    ordinary_share: float  # v0 / (q * gün); 1: tek Gauss (olay bileşeni yok)

    @classmethod
    def from_dict(cls, d: dict) -> "ChangeConfig":
        cfg = cls(
            corr_length_cells=float(d["corr_length_cells"]),
            max_neighbors=int(d["max_neighbors"]),
            event_prob=float(d["event_prob"]),
            ordinary_share=float(d["ordinary_share"]),
        )
        if not (np.isfinite(cfg.corr_length_cells) and cfg.corr_length_cells >= 0):
            raise ValueError("corr_length_cells negatif olamaz ve sonlu olmalı")
        if cfg.max_neighbors < 1:
            raise ValueError("max_neighbors >= 1 olmalı")
        if not (0 < cfg.event_prob < 1 and 0 < cfg.ordinary_share <= 1):
            raise ValueError("event_prob (0, 1), ordinary_share (0, 1] içinde olmalı")
        return cfg

    def component_vars(self, total: float) -> np.ndarray:
        """(v0, v1); ağırlıklı ortalamaları ``total`` olur."""
        p, c = self.event_prob, self.ordinary_share
        return total * np.array([c, (1 - (1 - p) * c) / p])


class Innovation(NamedTuple):
    """Bir ölçümün sürprizi. Pozitif: beklenenden kötü. Hastalık olasılığı değildir."""

    id: MeasurementId
    z: float  # güncellemeden hemen önceki tahmine göre
    z_day: float  # uçuş başında dondurulan beklentiye (mu0, P0) göre


def standardized_innovation(y: float, mean: float, var: float, noise_var: float) -> float:
    return float((y - mean) / np.sqrt(var + noise_var))


def _tail(delta: float, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """P(X > delta), X ~ N(mean, var)."""
    return 0.5 * np.vectorize(erfc, otypes=[float])((delta - mean) / np.sqrt(2 * np.maximum(var, 1e-300)))


class ChangeBelief:
    """Bugünkü uçuşun haritası: s_d (mean, var) ve w (w_mean, w_var, event_prob)."""

    def __init__(self, forecast: Forecast, cfg: ChangeConfig, flight: int):
        self.forecast, self.cfg = forecast, cfg
        # Doğrudan ölçüm kaydı; aynı zamanda bağımsız hücreli T02a kontrolüdür.
        self.direct = Belief.from_maps(forecast.mu0, forecast.P0, flight)
        self._v = cfg.component_vars(float(np.mean(forecast.P0 - forecast.V)))
        r = int(CUTOFF * cfg.corr_length_cells)
        dy, dx = (a.ravel() for a in np.mgrid[-r : r + 1, -r : r + 1])
        d2 = dy**2 + dx**2
        order = np.argsort(d2, kind="stable")
        order = order[d2[order] <= (CUTOFF * cfg.corr_length_cells) ** 2]
        self._offsets = dy[order], dx[order]  # yakından uzağa, ilki hücrenin kendisi

        shape = forecast.mu0.shape
        # Bileşen başına (olağan, olay) posterior: ağırlık, w ortalaması, w varyansı
        self._g = np.stack([np.full(shape, 1 - cfg.event_prob), np.full(shape, cfg.event_prob)])
        self._wm = np.zeros((2, *shape))
        self._wv = np.broadcast_to(self._v[:, None, None], (2, *shape)).copy()
        # Aynı bileşenlerde sapma u = w + e: ortalama, varyans, Cov(w, u); yalnız ``prob_after`` için
        self._um, self._uv, self._cwu = np.zeros((2, *shape)), self._wv + forecast.V, self._wv.copy()
        self.mean, self.var = forecast.mu0.copy(), forecast.P0.copy()

    covered = property(lambda self: self.direct.covered)
    count = property(lambda self: self.direct.count)
    last_t = property(lambda self: self.direct.last_t)
    event_prob = property(lambda self: self._g[1])

    @property
    def w_mean(self) -> np.ndarray:
        return (self._g * self._wm).sum(0)

    @property
    def w_var(self) -> np.ndarray:
        return (self._g * (self._wv + self._wm**2)).sum(0) - self.w_mean**2

    def prob_change_above(self, delta: float) -> np.ndarray:
        """P(w > delta), karışımın kuyruk olasılığı."""
        return (self._g * _tail(delta, self._wm, self._wv)).sum(0)

    def prob_change_beyond(self, delta: float) -> np.ndarray:
        """P(|w| > delta): iki yönde de olağan dışı değişim."""
        return self.prob_change_above(delta) + 1.0 - self.prob_change_above(-delta)

    def prob_after(self, ys, xs, noise_var: float, delta: float, nodes: int = 129) -> tuple[np.ndarray, np.ndarray]:
        """Hücreler bir kez daha ölçülseydi: olası sonuçların (ağırlığı, P(|w| > delta)'sı), (hücre, düğüm).

        Ölçülecek değerin dağılımı iki Gauss'un karışımıdır; tek boyutlu ızgarada toplanır.
        """
        g, wm, wv, um, uv, cwu = (a[:, ys, xs][..., None] for a in (self._g, self._wm, self._wv, self._um, self._uv, self._cwu))
        s2 = uv + noise_var
        lo, hi = (um - 6 * np.sqrt(s2)).min(0), (um + 6 * np.sqrt(s2)).max(0)
        y = lo + (hi - lo) * np.linspace(0, 1, nodes)
        dens = g * np.exp(-((y - um) ** 2) / (2 * s2)) / np.sqrt(s2)
        total = dens.sum(0)
        m, v = wm + cwu / s2 * (y - um), np.broadcast_to(wv - cwu**2 / s2, dens.shape)
        p = (dens * (_tail(delta, m, v) + 1.0 - _tail(-delta, m, v))).sum(0) / np.maximum(total, 1e-300)
        return total / total.sum(1, keepdims=True), p

    def update(self, observations: Iterable[Observation]) -> list[Innovation]:
        """Aynı anda alınan ölçümleri işle; yeni olanların sürprizini döndür.

        Bütün sürprizler gruptan önceki tahmine göre hesaplanır; tekrar gelen ölçüm atlanır.
        """
        observations = list(observations)
        fresh = [o for o in dict.fromkeys(observations) if not self.direct.has_seen(o.id)]
        f = self.forecast
        out = []
        for o in fresh:
            c = (o.id.y, o.id.x)
            z = standardized_innovation(o.value, self.mean[c], self.var[c], o.noise_var)
            out.append(Innovation(o.id, z, standardized_innovation(o.value, f.mu0[c], f.P0[c], o.noise_var)))
        self.direct.update(observations)
        if fresh:
            self._recompute({(o.id.y, o.id.x) for o in fresh})
        return out

    def _recompute(self, changed: set[tuple[int, int]]) -> None:
        """Değişen ölçümlerin menzilindeki hücrelerin posterior'unu yeniden çöz."""
        h, w = self.mean.shape
        oy, ox = self._offsets
        cy, cx = np.array(sorted(changed)).T
        ty, tx = cy[:, None] + oy, cx[:, None] + ox
        ok = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
        near = np.zeros((h, w), dtype=bool)
        near[ty[ok], tx[ok]] = True
        ys, xs = np.nonzero(near)

        # Hücre başına en yakın K ölçülmüş hücre; boş yuvalar etkisiz (kovaryans 0, D 1, r 0)
        ny, nx = ys[:, None] + oy, xs[:, None] + ox
        ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        ny, nx = np.where(ok, ny, 0), np.where(ok, nx, 0)
        ok &= self.count[ny, nx] > 0
        pick = np.argsort(~ok, axis=1, kind="stable")[:, : self.cfg.max_neighbors]
        ok, ny, nx = (np.take_along_axis(a, pick, axis=1) for a in (ok, ny, nx))

        # Aynı hücrenin tekrar ölçümleri V'yi paylaşır: tek özet ölçüm, varyansı V + 1/Λ
        f, b = self.forecast, self.direct
        lam = 1 / b.var[ny, nx] - 1 / f.P0[ny, nx]
        lam = np.where(ok, lam, 1.0)
        dev = (b.mean[ny, nx] - f.mu0[ny, nx]) / b.var[ny, nx] / lam
        r = np.where(ok, dev, 0.0)
        D = np.where(ok, f.V[ny, nx] + 1 / lam, 1.0)

        rho_nn = self._rho(ny[:, :, None] - ny[:, None, :], nx[:, :, None] - nx[:, None, :])
        rho_nn *= ok[:, :, None] & ok[:, None, :]
        dy, dx = ny - ys[:, None], nx - xs[:, None]
        rho_n = self._rho(dy, dx) * ok
        V = f.V[ys, xs]
        e = V[:, None] * (ok & (dy == 0) & (dx == 0))  # geçmişin hatası yalnız kendi hücresinde

        diag = np.arange(D.shape[1])
        ll, wm, wv, um, uv, cwu = (np.empty((2, len(ys))) for _ in range(6))
        for k, v in enumerate(self._v):
            S = v * rho_nn
            S[:, diag, diag] += D
            cw = v * rho_n
            cu = cw + e
            sol = np.linalg.solve(S, np.stack([r, cw, cu], axis=2))
            ll[k] = -0.5 * ((r * sol[:, :, 0]).sum(1) + np.linalg.slogdet(S)[1])
            wm[k], wv[k] = (cw * sol[:, :, 0]).sum(1), v - (cw * sol[:, :, 1]).sum(1)
            um[k], uv[k] = (cu * sol[:, :, 0]).sum(1), v + V - (cu * sol[:, :, 2]).sum(1)
            cwu[k] = v - (cw * sol[:, :, 2]).sum(1)

        p = self.cfg.event_prob
        ll += np.log([[1 - p], [p]])
        g = np.exp(ll - ll.max(0))
        g /= g.sum(0)
        u = (g * um).sum(0)
        self._g[:, ys, xs], self._wm[:, ys, xs], self._wv[:, ys, xs] = g, wm, wv
        self._um[:, ys, xs], self._uv[:, ys, xs], self._cwu[:, ys, xs] = um, uv, cwu
        self.mean[ys, xs] = f.mu0[ys, xs] + u
        self.var[ys, xs] = (g * (uv + um**2)).sum(0) - u**2

    def _rho(self, dy: np.ndarray, dx: np.ndarray) -> np.ndarray:
        d2 = dy**2 + dx**2
        if self.cfg.corr_length_cells == 0:
            return (d2 == 0).astype(float)
        return np.exp(-d2 / (2 * self.cfg.corr_length_cells**2))
