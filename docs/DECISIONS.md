# Karar Günlüğü

### D-001 | 2026-12-26 | T00
- Karar: Teknoloji yığını
- Kullanıcının seçimi: Python + NumPy + PyTorch (CPU) + PettingZoo Parallel API + Matplotlib + PyYAML + pytest
- Alternatif: PettingZoo yerine özel minimal multi-agent API
- Gerekçe: Bağımlılıklar mevcut/yaygın; küçük MLP'li MAPPO CPU'da yeterli; PettingZoo `parallel_api_test` ile T05'te API uygunluğu doğrulanabilir.
- Etkilenen config/dosya: `pyproject.toml`
- Geçerlilik / yeniden gözden geçirme koşulu: CPU eğitim süresi T12/T14'te yetersiz kalırsa donanım/ölçek yeniden değerlendirilir.

### D-002 | 2026-12-26 | T00
- Karar: Uygulama ortamı ve paket yönetimi
- Kullanıcının seçimi: Proje içi `.venv` (uv ile oluşturuldu), `pip install -e ".[dev]"` ile editable kurulum; sürümler alt sınırla `pyproject.toml`'da, tam sürümler `requirements-lock.txt`'te. Git deposu yerelde başlatıldı; GitHub'da kullanıcı tarafından repo açıldı; ilk commit T00 sonunda.
- Alternatif: Global Python ortamını kullanmak
- Gerekçe: Global ortamı korur, kurulum tekrarlanabilir olur.
- Etkilenen config/dosya: `pyproject.toml`, `requirements-lock.txt`, `.gitignore`, `README.md`
- Geçerlilik / yeniden gözden geçirme koşulu: Ortam: Windows 11, Python 3.12.2, Intel i5-1235U (12 thread), 7.7 GB RAM, CUDA GPU yok. Donanım değişirse güncellenir. Uzak repoya push her seferinde ayrı onay gerektirir.

### D-003 | 2026-12-26 | T00
- Karar: Proje adı
- Kullanıcının seçimi: AgriSwarm (paket adı `agriswarm`, src layout)
- Alternatif: —
- Gerekçe: Roadmap ile uyumlu.
- Etkilenen config/dosya: `pyproject.toml`, `src/agriswarm/`
- Geçerlilik / yeniden gözden geçirme koşulu: —
