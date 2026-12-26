# İlerleme Günlüğü

## T00 — Ortam kontrolü ve proje sözleşmesi
- Durum: Tamamlandı — kullanıcı incelemesi bekleniyor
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
- Kullanıcı onayı: Commit/push onaylandı; T01 için "devam" bekleniyor
