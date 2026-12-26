"""YAML konfigürasyon yükleyici."""

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    """YAML dosyasını sözlük olarak oku. Bölüm doğrulaması ilgili modülde yapılır."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: üst düzey YAML bir sözlük olmalı")
    return cfg
