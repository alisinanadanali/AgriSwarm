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

### D-004 | 2026-12-26 | T01
- Karar: Grid ölçüsü, hücre boyutu ve debug ayarı
- Kullanıcının seçimi: Deney 80×60 hücre, 10 m/hücre (800 m × 600 m = 48 ha). Debug 16×12 hücre (aynı 4:3 oran).
- Alternatif: 40×30 (12 ha) deney gridi; 12×8 debug gridi
- Gerekçe: Daha büyük alan aktif algılamanın faydasını belirginleştirir. Tüm hesaplar hücre biriminde; `cell_size_m` yalnızca raporlama/birim çevirisi içindir (fiziksel kalibrasyon iddiası yok). Debug ayarı yalnızca test, elle doğrulama ve smoke run içindir; bilimsel sonuç üretmez.
- Etkilenen config/dosya: `configs/debug.yaml`, `configs/experiment.yaml`
- Geçerlilik / yeniden gözden geçirme koşulu: 4.800 hücre episode uzunluğunu ve critic girdisini büyütür; T03 (görev süresi/batarya), T10 (MLP/CNN) ve T14'te (CPU bütçesi) yeniden değerlendirilir; gerekirse deney gridi küçültülür.

### D-005 | 2026-12-26 | T01 — **D-007 ile değiştirildi**
- Karar: Stres deseni
- Kullanıcının seçimi: Gaussian kümelerin hücre bazında maksimumu + düzgün arka plan, [0, 1]'e kırpılmış. Deney: K = 6–10, σ = 2–6 hücre; debug: K = 2, σ = 1–2 hücre. Tepe şiddeti U[0.4, 1.0], arka plan [0, 0.05] (5×5 kutu filtreli gürültü). Merkezler tüm alanda düzgün dağılımlı; kümeler bölge sınırını aşabilir.
- Alternatif: Düzleştirilmiş rastgele alan (Perlin benzeri) + eşik
- Gerekçe: Yorumlanabilir ve test edilebilir; belirgin hotspot'lar Inspection modunu anlamlı kılar; bölgeler arası doğal iş yükü dengesizliği H2 için faydalı; max birleşimi üst üste binmede taşmayı önler.
- Etkilenen config/dosya: `configs/*.yaml`, `src/agriswarm/env/field.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Sensör modeli (T02) veya genelleme testleri (T14) farklı desen gerektirirse.

### D-006 | 2026-12-26 | T01
- Karar: Sorumluluk bölgeleri
- Kullanıcının seçimi: Sabit dikey ikiye bölme; x < W/2 → Zone A (drone A), diğer → Zone B. Sınır geçişi serbest. Kümeler bölgelere eşit dağıtılmaz; bölge başına stres toplamı raporlanır.
- Alternatif: Yatay bölme; üslere göre Voronoi; bölge başına eşit küme garantisi
- Gerekçe: En basit, açık ayrım; iş yükü farkı rastgele kümelerden doğal olarak çıkar.
- Etkilenen config/dosya: `src/agriswarm/env/field.py` (`make_zones`)
- Geçerlilik / yeniden gözden geçirme koşulu: T03'te üs konumları bölünmeyle çelişirse.

### D-007 | 2026-12-27 | T01 (D-005'in yerine geçer)
- Karar: Daha gerçekçi stres deseni
- Kullanıcının seçimi: Seçenek 3 — eliptik, rastgele yönlü Gaussian kümeler + domain warping + yama içi çarpımsal doku + geniş ölçekli toprak arka planı. Parametreler (deney / debug): aspect_ratio 1–3 / 1–3; theta U[0, π); warp genliği 6 / 2 hücre; warp ölçeği 12 / 4 hücre; doku ±0.35 / ±0.35, doku ölçeği 3 / 2 hücre (debug değeri **geçici varsayım**); arka plan [0, 0.10], ölçeği 25 / 8 hücre. Küme sayısı, σ (artık geometrik ortalama yarıçap) ve tepe şiddeti D-005'teki gibi.
- Alternatif: (1) yalnız eliptik, (2) eliptik + warp, (4) gürültüyle bölünmüş çok loblu yamalar
- Gerekçe: Kullanıcı dairesel desenleri gerçekçi bulmadı. Seçenek 3 dairesellik hissini giderirken her yamanın merkezini ve belirgin tepe şiddetini korur; Inspection hedefleri ve hotspot metrikleri tanımlanabilir kalır. Seçenek 4 tepe şiddeti kontrolünü kaybettirir. Görsel karşılaştırma: aynı seed ile 5 seçenek (geçici taslak, scratchpad).
- Etkilenen config/dosya: `configs/*.yaml`, `src/agriswarm/env/field.py`, `tests/test_field.py`, `scripts/plot_field.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Önceki T01 örnek çıktıları (D-005 modeli) geçersizdir. Bilinen sınırlamalar: (a) kenara warp genliğinden yakın kümeler grid dışına kayabilir (300 seed'de 2353 kümeden 2'si); (b) doku tepe değerini peak × 1.35'e kadar çıkarabilir, 1'e kırpılır; (c) görünen tepe noktası warp nedeniyle kayıtlı merkezden kayar.
