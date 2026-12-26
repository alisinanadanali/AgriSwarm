# İlerleme Günlüğü

## T00 — Ortam kontrolü ve proje sözleşmesi
- Durum: Tamamlandı
- Onaylanan parametreler: D-001, D-002, D-003
- Değiştirilen dosyalar: `pyproject.toml`, `.gitignore`, `README.md`, `requirements-lock.txt`, `src/agriswarm/__init__.py`, `tests/test_import.py`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `git init -b main`
  - `uv venv .venv --python 3.12`
  - `uv pip install --python .venv/Scripts/python.exe -e ".[dev]"`
  - `.venv/Scripts/python.exe -m pytest -v`
- Test sonucu (gerçek): 8 passed (paket import, 6 bağımlılık import, PettingZoo ParallelEnv/parallel_api_test erişimi)
- Kurulu sürümler (venv): torch 2.16.0+cpu, numpy 2.5.5, pettingzoo 1.28.0, gymnasium 1.4.0, matplotlib 3.11.2, pyyaml 6.0.5, pytest 9.2.0
- Açık sorunlar: Venv sürümleri global ortamdakilerden yeni (ör. torch 2.9.1 → 2.16.0); sorun gözlenmedi.
- Sıradaki görev: T01 — Sentetik tarla ve gerçek sağlık haritası
- Git: remote `origin` = github.com/alisinanadanali/AgriSwarm; T00 ilk commit olarak `main` dalına gönderildi.
- Kullanıcı onayı: Onaylandı (commit 1c2a27c, push edildi)

## T01 — Sentetik tarla ve gerçek sağlık haritası
- Durum: Tamamlandı (1. revizyon: stres deseni D-007)
- Onaylanan parametreler: D-004, D-006, D-007 (D-005'in yerine)
- Değiştirilen dosyalar: `configs/debug.yaml`, `configs/experiment.yaml`, `src/agriswarm/config.py`, `src/agriswarm/env/__init__.py`, `src/agriswarm/env/field.py`, `tests/test_field.py`, `scripts/plot_field.py`, `README.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe -m pytest -v`
  - `.venv/Scripts/python.exe scripts/plot_field.py --config configs/experiment.yaml --seed 42`
  - `.venv/Scripts/python.exe scripts/plot_field.py --config configs/debug.yaml --seed 42`
  - Hotspot görünürlüğü için 300 seed'lik ampirik kontrol (geçici script)
- Test sonucu (gerçek): 39 passed (31 T01 + 8 T00)
- Örnek çıktı (experiment, seed 42): 8 küme, stres maks 1.000 (doku nedeniyle kırpılmış), ortalama 0.125, hücrelerin %4.8'i ≥ 0.5; Zone A stres toplamı 236.0, Zone B 363.5
- Ampirik kontrol: 300 seed / 2353 kümede, kenardan > 8 hücre uzak kümelerin merkez civarı maks/peak oranı ≥ 0.789; oran < 0.5 olan 2 küme kenara ≤ 0.6 hücre uzaklıkta.
- Açık sorunlar: D-007'deki bilinen sınırlamalar (a)–(c). Debug doku ölçeği (2 hücre) geçici varsayım.
- Sıradaki görev: T02 — Multispektral sensör ve belief map
- Kullanıcı onayı: Onaylandı (2026-12-27), commit + push
