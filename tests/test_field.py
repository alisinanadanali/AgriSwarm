"""T01: sentetik tarla ve bölge maskesi testleri."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from agriswarm.config import load_config
from agriswarm.env.field import (
    ZONE_A,
    ZONE_B,
    Cluster,
    FieldConfig,
    cluster_envelope,
    generate_field,
    smooth_noise,
)

ROOT = Path(__file__).resolve().parents[1]


def cfg_from(name: str) -> FieldConfig:
    return FieldConfig.from_dict(load_config(ROOT / "configs" / name)["field"])


@pytest.fixture(params=["debug.yaml", "experiment.yaml"])
def cfg(request):
    return cfg_from(request.param)


def test_config_values():
    d, e = cfg_from("debug.yaml"), cfg_from("experiment.yaml")
    assert (d.width, d.height) == (16, 12)
    assert (e.width, e.height) == (80, 60)
    assert e.area_ha == pytest.approx(48.0)


def test_same_seed_same_field(cfg):
    a, b = generate_field(cfg, 42), generate_field(cfg, 42)
    np.testing.assert_array_equal(a.stress, b.stress)
    assert a.clusters == b.clusters


def test_different_seeds_differ(cfg):
    maps = [generate_field(cfg, s).stress for s in range(5)]
    for i in range(len(maps)):
        for j in range(i + 1, len(maps)):
            assert not np.array_equal(maps[i], maps[j])


def test_independent_of_global_rng(cfg):
    np.random.seed(0)
    a = generate_field(cfg, 7).stress
    np.random.seed(999)
    np.random.rand(100)
    b = generate_field(cfg, 7).stress
    np.testing.assert_array_equal(a, b)


def test_shape_and_range(cfg):
    for seed in range(10):
        f = generate_field(cfg, seed)
        assert f.stress.shape == (cfg.height, cfg.width)
        assert np.isfinite(f.stress).all()
        assert f.stress.min() >= 0.0 and f.stress.max() <= 1.0


def test_cluster_params_within_config(cfg):
    for seed in range(20):
        f = generate_field(cfg, seed)
        assert cfg.n_clusters[0] <= len(f.clusters) <= cfg.n_clusters[1]
        for c in f.clusters:
            assert 0 <= c.cx <= cfg.width - 1 and 0 <= c.cy <= cfg.height - 1
            assert cfg.sigma_cells[0] <= c.sigma <= cfg.sigma_cells[1]
            assert cfg.aspect_ratio[0] <= c.aspect <= cfg.aspect_ratio[1]
            assert 0 <= c.theta < np.pi
            assert cfg.peak_severity[0] <= c.peak <= cfg.peak_severity[1]


def test_interior_hotspots_visible(cfg):
    """Kenardan uzak her kümenin merkezi civarında belirgin stres bulunur.

    Warp tepe noktasını en fazla warp genliği kadar kaydırır; doku değeri en fazla
    %35 düşürür. Kenara warp genliğinden yakın kümeler grid dışına kayabilir (bilinen sınırlama).
    """
    ys, xs = np.mgrid[0 : cfg.height, 0 : cfg.width]
    margin = cfg.warp_amplitude_cells + 1
    checked = 0
    for seed in range(30):
        f = generate_field(cfg, seed)
        for c in f.clusters:
            if min(c.cx, c.cy, cfg.width - 1 - c.cx, cfg.height - 1 - c.cy) < margin:
                continue
            r = cfg.warp_amplitude_cells + c.sigma + 1
            near = (xs - c.cx) ** 2 + (ys - c.cy) ** 2 <= r * r
            assert f.stress[near].max() >= 0.6 * c.peak
            checked += 1
    assert checked > 0


def test_plain_gaussian_limit_matches_formula():
    """Warp, doku, arka plan kapalı ve aspect=1 iken model izotrop Gaussian'a indirgenir."""
    cfg = replace(
        cfg_from("experiment.yaml"),
        aspect_ratio=(1.0, 1.0),
        warp_amplitude_cells=0.0,
        texture_amplitude=0.0,
        background_max=0.0,
    )
    f = generate_field(cfg, 3)
    ys, xs = np.mgrid[0 : cfg.height, 0 : cfg.width].astype(float)
    ref = np.zeros_like(f.stress)
    for c in f.clusters:
        d2 = (xs - c.cx) ** 2 + (ys - c.cy) ** 2
        ref = np.maximum(ref, c.peak * np.exp(-d2 / (2 * c.sigma**2)))
    np.testing.assert_allclose(f.stress, ref, atol=1e-12)


def test_envelope_is_elongated_along_theta():
    c = Cluster(cx=0, cy=0, sigma=3.0, aspect=3.0, theta=np.pi / 6, peak=1.0)
    d = 4.0
    along = cluster_envelope(np.array(d * np.cos(c.theta)), np.array(d * np.sin(c.theta)), c)
    across = cluster_envelope(np.array(-d * np.sin(c.theta)), np.array(d * np.cos(c.theta)), c)
    assert cluster_envelope(np.array(0.0), np.array(0.0), c) == pytest.approx(1.0)
    assert along > across
    # büyük eksen: a = sigma*sqrt(ar) → exp(-0.5 (d/a)^2)
    assert along == pytest.approx(np.exp(-0.5 * (d / (3 * np.sqrt(3))) ** 2))


def test_smooth_noise_range_and_smoothness():
    rng = np.random.default_rng(0)
    n = smooth_noise(rng, 60, 80, scale=12)
    assert n.min() >= -1 and n.max() <= 1
    iid = np.random.default_rng(0).uniform(-1, 1, (60, 80))
    rough = lambda a: np.abs(np.diff(a, axis=1)).mean()  # noqa: E731
    assert rough(n) < 0.25 * rough(iid)


def test_texture_and_warp_change_map():
    base = cfg_from("experiment.yaml")
    plain = replace(base, warp_amplitude_cells=0.0, texture_amplitude=0.0)
    assert not np.array_equal(generate_field(base, 1).stress, generate_field(plain, 1).stress)
    # RNG çekim sırası sabit: aynı seed'de kümeler değişmez
    assert generate_field(base, 1).clusters == generate_field(plain, 1).clusters


def test_background_only_when_no_clusters(cfg):
    f = generate_field(replace(cfg, n_clusters=(0, 0)), 5)
    assert len(f.clusters) == 0
    assert f.stress.max() <= cfg.background_max + 1e-12
    assert f.stress.max() > 0.9 * cfg.background_max  # arka plan [0, max]'a ölçeklenir


def test_zone_masks(cfg):
    f = generate_field(cfg, 0)
    a, b = f.zone_mask(ZONE_A), f.zone_mask(ZONE_B)
    assert not (a & b).any()
    assert (a | b).all()
    assert a.sum() == b.sum() == cfg.width * cfg.height // 2
    half = cfg.width // 2
    assert a[:, :half].all() and b[:, half:].all()


@pytest.mark.parametrize(
    "override",
    [
        {"width": 15},
        {"n_clusters": [3, 2]},
        {"peak_severity": [0.4, 1.5]},
        {"sigma_cells": [0.0, 2.0]},
        {"aspect_ratio": [0.5, 2.0]},
        {"warp_amplitude_cells": -1},
        {"warp_scale_cells": 0},
        {"texture_amplitude": 1.0},
        {"background_max": -0.1},
        {"cell_size_m": 0},
    ],
)
def test_invalid_config_rejected(override):
    d = load_config(ROOT / "configs" / "debug.yaml")["field"]
    with pytest.raises(ValueError):
        FieldConfig.from_dict({**d, **override})
