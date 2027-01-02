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

### D-006 | 2026-12-26 | T01 — **sahiplik D-042 ile kalktı; yalnız başlangıç yönü**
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

### D-008 | 2026-12-27 | T02a
- Karar: Ölçüm modeli
- Kullanıcının seçimi: Tek sentetik stres indeksi. Ayak izindeki her hücre ayrı ve bağımsız Gauss gürültüsüyle ölçülür; gözlem [0, 1]'e kırpılmaz.
- Alternatif: Ayak izi ortalamasını veren tek ölçüm
- Gerekçe: Hücre başına ters varyans güncellemesi kesin ve elle doğrulanabilir kalır. Kırpma, Gauss gürültü varsayımını uçlarda bozardı.
- Etkilenen config/dosya: `src/agriswarm/env/sensor.py`, `src/agriswarm/env/belief.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Gerçek kamerada aynı karedeki hatalar ilişkili olabilir; bağımsızlık iyimser bir varsayımdır. Ortalama ölçüm modeli istenirse güncelleme hücreler arası kovaryans gerektirir.

### D-009 | 2026-12-27 | T02a
- Karar: Survey / Inspection farkı
- Kullanıcının seçimi: Survey 3×3 hücre, σ = 0,15; Inspection 1×1 hücre, σ = 0,05
- Alternatif: Survey 5×5 (bölge rotası yaklaşık 797 yerine 475 hareket adımı; debug bölgesine tam bölünmez)
- Gerekçe: Ayak izi başına toplam hassasiyet eşit (400), modlardan biri ham hassasiyetle baştan kazanmaz.
- Etkilenen config/dosya: `configs/*.yaml` (`sensor`)
- Geçerlilik / yeniden gözden geçirme koşulu: Simülasyon varsayımıdır, kalibrasyon değildir. T03'te episode uzunluğu, T14'te CPU bütçesi yetersiz kalırsa 5×5 yeniden değerlendirilir.

### D-010 | 2026-12-27 | T02a
- Karar: Geçmişsiz başlangıç öncülü
- **Varyans kısmı D-047 ile değişti;** ortalama hâlâ buradaki yöntemle hesaplanır.
- Kullanıcının seçimi: Ayrılmış seed kümesinden (900000–900199) havuzlanmış hücre ortalaması ve varyansı. Deney: 0,1313 / 0,0277; debug: 0,1173 / 0,0229.
- Alternatif: Elle seçilmiş geniş öncül
- Gerekçe: Tekrar üretilebilir; değerlendirme haritalarından bilgi taşımaz.
- Etkilenen config/dosya: `configs/*.yaml` (`belief`), `scripts/compute_prior.py`
- Güncelleme (T02b, 2026-12-27): Senaryo katmanı dağılımı değiştirdiği için aşağıdaki koşul gereği aynı seed'lerle yeniden hesaplandı (önceki uçuş tarihindeki durum). Deney: 0,1381 / 0,0303; debug: 0,1282 / 0,0260.
- Geçerlilik / yeniden gözden geçirme koşulu: Bu seed'ler eğitim, doğrulama ve testte kullanılmaz (T14). `field` ayarları veya T02b senaryo katmanı bugünkü dağılımı değiştirirse yeniden hesaplanır. Gerçek dağılım çarpıktır (çoğu hücre düşük, az hücre yüksek stres); Gauss öncül yaklaşıktır.

### D-011 | 2026-12-27 | T02b
- Karar: Geçmiş uzunluğu
- Kullanıcının seçimi: 7 gün arayla 3 geçmiş uçuş + bugün. Eksik geçmiş ayrı bir senaryo değildir; önceki uçuşun rotasından doğar: her drone kendi bölgesinde şerit rotası izler, rota erken bittiyse ulaşılmayan hücreler kayıtta yoktur (kullanıcı düzeltmesi)
- Alternatif: Tek geçmiş uçuş
- Gerekçe: Kalıcı stres ile yeni kötüleşme ayırt edilebilir.
- Etkilenen config/dosya: `configs/*.yaml` (`scenario`), `src/agriswarm/env/scenario.py`
- Geçerlilik / yeniden gözden geçirme koşulu: **D-020 ile kısmen değiştirildi (geçmiş rotalar artık tam biter).** Eski geçici varsayımlar: rota %60 olasılıkla tam biter, bitmezse %50–100'ü tamamlanır (uçuş ve drone başına bağımsız); başlangıç kenarı rastgele üst/alt. T03'te üs konumu ve bütçe belirlenince gözden geçirilir.

### D-012 | 2026-12-27 | T02b
- Karar: Senaryo karışımı
- Kullanıcının seçimi: Dört tür (kalıcı, olağan gelişim, yeni kötüleşme, iyileşme), hepsi eşit katsayıyla: 0,25. Ölçüm paraziti yoktur; ölçümde yalnız D-009 sensör gürültüsü bulunur (kullanıcı düzeltmesi)
- Alternatif: Altı tür (parazit ve eksik geçmiş ayrı tür); olağanlığa göre farklı katsayılar (0,40/0,30/0,15/0,15). İkisi de denendi, kullanıcı vazgeçti
- Gerekçe: Kullanıcı tercihi; türler dengeli örneklenir. Eşit oran gerçek saha sıklığı iddiası değildir. Yanlış alarmlar sıradan sensör gürültüsü üzerinden ölçülür.
- Etkilenen config/dosya: `configs/*.yaml` (`scenario`), `src/agriswarm/env/scenario.py`
- Geçerlilik / yeniden gözden geçirme koşulu: **Geçici varsayımlar:** doğal oynama 0,03; eğilim günde %0,5–1,5; yama genliği 0,3–0,6; iyileşme %50–100; olay ve iyileşme yalnız son aralıkta. T14'ten önce gözden geçirilir.

### D-013 | 2026-12-27 | T02b
- Karar: Bugünün başlangıç tahmini
- Kullanıcının seçimi: `mu0 = m`, `P0 = V + q·Δd` filtresi; son gözlem yöntemi karşılaştırma olarak kalır
- Alternatif: Eğilim terimli filtre
- Gerekçe: Basit ve elle doğrulanabilir; 3 uçuştan eğilim kestirmek gürültülüdür.
- Etkilenen config/dosya: `src/agriswarm/env/forecast.py`, `configs/*.yaml` (`process_var_per_day`)
- Geçerlilik / yeniden gözden geçirme koşulu: `q`, ayrılmış seed'lerdeki ortalama karesel değişimden hesaplandı (deney 0,000056; debug 0,000146). Değişim seyrek ve sıçramalı olduğundan bu `q` olay hücrelerinde belirsizliği belirgin biçimde düşük gösterir; T02c'de ele alınmalıdır.

### D-014 | 2026-12-27 | T02c
- Karar: Sürpriz ölçüsü
- Kullanıcının seçimi: Güncellemeden önce hesaplanan **işaretli** standart yenilik `z`; pozitif yön kötüleşmedir. Uçuş başında dondurulan beklentiye göre sapma (`z_day`) ayrıca tutulur
- Alternatif: Mutlak sapma
- Gerekçe: İyileşme kötüleşme gibi alarm vermez.
- Etkilenen config/dosya: `src/agriswarm/env/change.py`
- Geçerlilik / yeniden gözden geçirme koşulu: `z` olay olasılığı değildir; olay için `P(w > δ)` kullanılır, `δ` T06'da kararlaştırılır.

### D-015 | 2026-12-27 | T02c
- Karar: Değişim modeli
- Kullanıcının seçimi: İki bileşenli karışım (olağan küçük değişim + seyrek büyük olay) ve en yakın 16 ölçülmüş hücreyle yerel aktarım
- Alternatif: Tek `q` ile tek Gauss (`ordinary_share: 1` ile kontrol olarak durur)
- Gerekçe: D-013'teki sorun: tek `q` gerçek olayı sıradan gürültü sayıyordu.
- Etkilenen config/dosya: `src/agriswarm/env/change.py`, `configs/*.yaml` (`change`), `scripts/compute_prior.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Karışım, D-013 ile aynı seed'lerdeki bütün uçuş aralıklarından EM ile hesaplandı (deney: olay olasılığı 0,0312, olağan pay 0,2261; debug: 0,0401 / 0,0882). Toplam varyans `q·Δd` olarak kaldığından `P0` değişmez. Olaylar yalnız son aralıkta üretildiği için bu öncül bugünkü olay sıklığını düşük tutar (yalnız son aralıkta 0,048 / 0,100). `q` veya senaryo değişirse yeniden hesaplanır.

### D-016 | 2026-12-27 | T02c
- Karar: Komşuluk yapısı
- Kullanıcının seçimi: Yönsüz, ilişki uzunluğu 2 hücre; `exp(−uzaklık²/2ℓ²)`, 6 hücreden ötesi yok sayılır
- Alternatif: Ekim sırası boyunca daha uzun etki
- Gerekçe: Sentetik yamalarda sıra yönü yok; kısa etki ihtiyatlıdır.
- Etkilenen config/dosya: `configs/*.yaml` (`change.corr_length_cells`)
- Geçerlilik / yeniden gözden geçirme koşulu: Deney gridindeki yeni kötüleşmenin gerçek ilişkisi daha uzundur (4 hücrede yaklaşık 0,73; model 0,14 varsayar). ℓ = 4 denemesinde görülmeyen olay hücrelerinde yakalama 0,49 → 0,60, çekim başına süre yaklaşık 4 kat. T14'ten önce gözden geçirilir.

### D-017 | 2026-12-28 | T03a
- Karar: Üsler ve temel rota
- Kullanıcının seçimi: Üst kenarın ortasında, sınırın iki yanında bitişik iki üs: A (0, W/2−1), B (0, W/2). Yatay şeritler sınırdan başlar; A'nın rotası B'ninkinin aynasıdır
- Alternatif: Aynalanmamış rota (A 932, B 858 hareket; aradaki mesafe hep 40 hücre)
- Gerekçe: İki drone'un yükü eşit olur; aradaki mesafe temel uçuşta 3–77 hücre arasında değişir.
- Etkilenen config/dosya: `src/agriswarm/env/drone.py`, `src/agriswarm/env/scenario.py` (`strip_route`, `mirrored`)
- Geçerlilik / yeniden gözden geçirme koşulu: Geçmiş kayıtlar aynalanmamış rotayı kullanmayı sürdürür; tam biten rotada taranan hücreler aynıdır. Uygulama ayrıntısı: diğer drone'un üs hücresine girilmez.

### D-018 | 2026-12-28 | T03a — **isteğe bağlı WAIT D-035 ile kalktı**
- Karar: Maliyetler ve batarya
- Kullanıcının seçimi: Hareket, Survey ve Wait 1 adım / 1 enerji; Inspection 2 adım / 3 enerji. Batarya temel uçuşun enerjisine eşittir (deney 1138, debug 54). Rezerv ve serbest ek bütçe yoktur
- Alternatif: %5 rezerv ve %15 ek bütçe
- Gerekçe: Deneyin sorusu, hangi bilginin kendi görevinden feragat etmeye değdiğidir; bedel taranmadan kalan yerdir.
- Etkilenen config/dosya: `configs/*.yaml` (`drone`), `src/agriswarm/env/drone.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Tek sert kısıt dönüştür. Rüzgâr gibi rastgele kayıp yoktur; eklenirse rezerv gerekir. Her adım en az 1 enerji harcadığından ayrı süre sınırı yoktur.

### D-019 | 2026-12-28 | T03a — **erken dönüş D-034 ile kapatıldı; geçiş hakkı D-045 ile değişti**
- Karar: Çakışma ve dönüş
- Kullanıcının seçimi: Çalışma irtifasında aynı hücre yasak. Ortak hedefte bölge sahibi geçer, diğeri bekler (1 adım, 1 enerji). Dönüş, drone'a özgü irtifada yapılır ve engellenmez
- Alternatif: Farklı sabit irtifalar (yasaksız); yasağın dönüşte de geçerli olması (rezerv gerektirir)
- Gerekçe: Rezervsiz bataryada dönüş yolundaki tek bekleme drone'u üsse ulaşamadan bırakabilirdi.
- Etkilenen config/dosya: `src/agriswarm/env/drone.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Uygulama ayrıntıları: dönüş geri alınamaz; duran veya inceleyen drone'un hücresine girmek isteyen bekler; yer değiştirmek isteyen iki drone da bekler. Karşı karşıya ısrar eden iki politika bataryaları dönüş sınırına inene kadar bekleyebilir; yol vermek politikanın işidir.

### D-020 | 2026-12-28 | T03
- Karar: Episode ve uçuş zinciri
- Kullanıcının seçimi: Bir episode bir uçuştur. Zincir: temel uçuş, oyun uçuşu, önce eksik hücrelere giden uçuş. T03, T03a ve T03b olarak bölünür. Geçmiş uçuşlar temel uçuş gibi tam biter (D-011'in rastgele yarım rotası kalkar)
- Alternatif: İki uçuşluk episode (telafi hesabı da öğrenilir, uzunluk iki katına çıkar)
- Gerekçe: Eksikler artık rastgele değil, oyundaki kararlardan doğar; tek uçuş öğrenmeyi kısa tutar.
- Etkilenen config/dosya: `configs/*.yaml` (`past_route_complete_prob: 1.0`), `AgriSwarm_PROJECT_ROADMAP.md` 0.3
- Geçerlilik / yeniden gözden geçirme koşulu: Tek uçuşluk öğrenmede eksik bırakmanın bedeli yalnız bakılmayan hücrelerde kalan riskle görünür (T06).

### D-021 | 2026-12-28 | T03b — **yön kısıtı D-037 ile kalktı**
- Karar: Telafi rotası
- Kullanıcının seçimi: Rota eksikliğin en yoğun olduğu noktadan başlar; yalnız başlangıç noktası değişir, şerit sırası ve yönü aynı kalır, sona gelince başa sarar
- Alternatif: Eksik altta kaldığında rotayı ters yönde uçmak (ek enerji 0); denenmedi
- Gerekçe: Her eksik yer bir sonraki uçuşta ilk sırada taranır.
- Etkilenen config/dosya: `src/agriswarm/env/drone.py` (`start_at_gap`)
- Geçerlilik / yeniden gözden geçirme koşulu: **Uygulama yorumu:** yoğunluk, bir çekimden başlayarak bir şeritlik (deney: 14 çekim) eksik değerinin toplamıdır; böylece eksik blok ortasından değil başından taranır. Başlangıç kaydığında tam tur 0–186 enerji uzar, bu yüzden bir eksik sonraki uçuşlarda yer değiştirerek sürer.

### D-022 | 2026-12-28 | T03b
- Karar: Uçuş dizisi
- Kullanıcının seçimi: Üç uçuşla sınırlı değil, sonu olmayan döngü; yeni anomali her uçuş aralığında çıkabilir. İki drone aynı tarlayı bilginin değerine göre tarar
- Alternatif: Temel, oyun ve telafi olmak üzere üç uçuş
- Gerekçe: Kullanıcının araştırma tanımı.
- Etkilenen config/dosya: `src/agriswarm/env/scenario.py` (`Season`), `src/agriswarm/env/forecast.py` (`FlightMemory`)
- Geçerlilik / yeniden gözden geçirme koşulu: **Geçici varsayımlar:** her aralıkta tek tür, D-012'nin eşit ağırlıkları ve büyüklükleriyle; iyileşme, taban haritadan biriken sapmanın tamamını küçültür (stres birikmesin diye). Episode yine tek uçuştur (D-020). D-010, D-013 ve D-015'in koşulu gereği öncüller kullanıcı onayıyla bu diziden yeniden hesaplandı (200 ayrılmış seed, 10 uçuş ısınma, 5 aralık). Deney: öncül 0,1531 / 0,0349, `q` 0,000180, olay olasılığı 0,0881, olağan pay 0,1024. Debug: 0,1617 / 0,0354, 0,000484, 0,1365, 0,0395. O kararlardaki eski sayılar tarihseldir. Rotayı ters yönde uçmak T07'de karşılaştırma olarak denenecek (D-021).

### D-023 | 2026-12-28 | T04 — **ham ölçüm D-043 ile çağrıda taşınır**
- Karar: Sürekli yayın
- Kullanıcının seçimi: Her drone her adımda konumunu, uçuş durumunu ve o adımda biten Survey'in yerini yayınlar; bir adım gecikmeyle ulaşır. Ham ölçüm, batarya ve belief paylaşılmaz
- Alternatif: Ham ölçümlerin de paylaşılması (çağrıyı büyük ölçüde gereksizleştirir; ileride Ç1 kolu için kullanılabilir)
- Gerekçe: Diğeri taranan yeri atlayabilir, yaklaşanı ve yardımın mesafesini görebilir; ölçülen değer uçuş sonuna kadar yerel kalır.
- Etkilenen config/dosya: `src/agriswarm/env/observation.py`, `configs/*.yaml` (`observation`)
- Geçerlilik / yeniden gözden geçirme koşulu: Atlamanın kazancı küçüktür (deney: elle yazılmış örnekteki 6 çekim 6, bir tam şerit 14, art arda iki şerit 102 enerji). Yayın kayıpsız ve menzilsiz varsayılır. `valid_actions` değişmedi. Inspection "taradım" sayılmaz ve bildirilmez.

### D-024 | 2026-12-28 | T04
- Karar: Yardım çağrısı
- Kullanıcının seçimi: İçerik: olay kimliği, konum, zaman, işaretli `z`, olay olasılığı, son geçerlilik adımı. `t`'de gönderilen en erken `t+1` kararında görünür. Ömür iki şerit süresi (deney 108, debug 22 adım). Drone başına tek etkin çağrı; cevap mesajı yok
- Alternatif: 54 adım ömür ve açık kabul/ret mesajı
- Gerekçe: Temel uçuşta sınıra dönüş en fazla 104 adım (debug 18) sürer; B yakınından geçerken bakabilir.
- Etkilenen config/dosya: `src/agriswarm/env/observation.py`, `configs/*.yaml` (`delay_steps`, `call_valid_strips`)
- Geçerlilik / yeniden gözden geçirme koşulu: Uygulama ayrıntıları: olay kimliği tetikleyen ölçümün kimliğidir; `t`'deki ölçümün çağrısı en erken `t+1`'de gönderilir, `t+2`'de görülür; ömür gönderimden sayılır. `z` güncellemeden hemen önceki tahmine göredir (D-014); çevresi zaten şaşırtıcı çıkmış hücrede küçülür. Çağrıyı ne zaman yapmak gerektiği T09 ve T10/T13'tedir.

### D-025 | 2026-12-28 | T04 — **bölge girdileri D-046 ile kalktı**
- Karar: Actor girdisi
- Kullanıcının seçimi: 13 × 13 hücrelik ayrıntılı pencere, bütün tarla için 6 satır × 8 sütun kaba özet ve sayısal alanlar
- Alternatif: Bütün harita tam çözünürlükte (katman başına 217 yerine 4800 değer)
- Gerekçe: Yarıçap 6, komşu aktarımının menzilidir (D-016); girdi boyutu iki ayarda aynıdır.
- Etkilenen config/dosya: `src/agriswarm/env/observation.py`, `configs/*.yaml` (`window_radius`, `coarse_blocks`)
- Geçerlilik / yeniden gözden geçirme koşulu: **Uygulama seçimleri:** pencerede 7, kaba özette 4 katman ve 21 sayısal alan vardır (toplam 1396 değer). Stres seviyesi değil değişim (`w`) verilir. Atlanan uçuş sayısı `n/(n+1)` ile sıkıştırılır. Merkezi harita critic'e tam çözünürlükte sunulur; küçültme T10'dadır. İlişki uzunluğu değişirse (D-016) yarıçap yeniden bakılır.

### D-026 | 2026-12-28 | T05
- Karar: Bitiş kuralı ve inmiş drone
- Kullanıcının seçimi: Episode iki drone da inince ikisi için aynı anda biter. Erken inen yerde bekler, enerji harcamaz, ortak ödülden payını almayı sürdürür. Süre sınırı (truncation) yoktur
- Alternatif: Her drone'un kendi indiği anda bitmesi
- Gerekçe: Erken inen drone, diğerinin sonradan sağladığı ortak kazancı kaybetmez; yapay bir havada kalma teşviki doğmaz.
- Etkilenen config/dosya: `src/agriswarm/env/parallel_env.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Yerde beklemenin eylemi RETURN'dür (tek geçerli eylem). T10/T11'de inmiş drone'un seçeneksiz adımları actor güncellemesine katılmamalıdır.

### D-027 | 2026-12-28 | T05 — **çağrının yönü D-032 ile değişti**
- Karar: Çağrı eylemi
- Kullanıcının seçimi: Her adımda iki ayrı seçim: uçuş eylemi (8) ve çağrı (gönder / gönderme). Çağrı enerji ve adım harcamaz, ödül getirmez. Konusunu ortam seçer: son çekimde kötüleşme yönündeki en yüksek olay olasılıklı hücre; yoksa çağrı kapalıdır. Ayrı kabul eylemi yoktur
- Alternatif: Bir adım harcayan 9. eylem
- Gerekçe: Bedel yalnız taranmadan kalan yer olarak kalır; hem otomatik bildirimi (V9) hem öğrenilen çağrıyı destekler.
- Etkilenen config/dosya: `src/agriswarm/env/parallel_env.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Uygulama ayrıntıları: kötüleşme yönü `w` ortalamasının pozitif olmasıdır, eşik yoktur; bir çekim için en fazla bir çağrı yapılır (aynı çağrıyı yineleyip ömrünü uzatmak engellenir); inmiş drone çağıramaz.

### D-028 | 2026-12-28 | T05
- Karar: Reset ve uçuş dizisi
- Kullanıcının seçimi: `reset(seed)` yeni tarla ve 3 tam geçmiş uçuş; `reset()` aynı tarlanın bir sonraki uçuşu, tahmin ve eksikler taşınır
- Alternatif: Her episode'da yeni tarla (başlangıçta hiç eksik olmaz)
- Gerekçe: Sonu olmayan dizi (D-022) korunur, episode tek uçuş kalır (D-020).
- Etkilenen config/dosya: `src/agriswarm/env/parallel_env.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Bir tarlada kaç uçuş yapılacağı T12'de sorulur. İlk reset seed ister; yarım uçuştan seed'siz geçilemez; uçulmamış uçuşta `reset()` aynı uçuşu verir.

### D-029 | 2026-12-28 | T06 — **olay D-032 ile çift yönlü oldu; aşağıdaki sayılar yalnız kötüleşme içindir**
- Karar: Olay eşiği ve hata maliyeti
- Kullanıcının seçimi: Olay `w > 0,2`; `C_FN = 10`, `C_FP = 1`. Alarm eşiği bundan çıkar: `p > 1/11`
- Alternatif: `δ = 0,3` (yanlış alarm az, ama olay hücreleri yarıya iner)
- Gerekçe: Tam taranmış 240 uçuşta (60 tarla, doğrulama seed'leri) olay hücrelerinin %98'i yakalanır, uçuş başına 84 yanlış alarm hücresi (%1,8) çıkar. Olağan gelişimde 0,2'yi geçen hücre yoktu. `δ = 0,1`'de model gerçekte olandan 3,6 kat fazla olay bekler.
- Etkilenen config/dosya: `configs/*.yaml` (`reward`), `src/agriswarm/env/reward.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Senaryo büyüklükleri (D-012, D-022) veya değişim modeli (D-015, D-016) değişirse yeniden ölçülür. Oran 10 bir tercihtir, tarımsal maliyet kalibrasyonu değildir.

### D-030 | 2026-12-28 | T06 — **D-033 ile bilgi değeri eklendi**
- Karar: Ödül sinyali
- Kullanıcının seçimi: Ortak haritanın alarmlarının **gerçek** hata maliyetindeki azalma (yol haritası 0.2'nin model riski yerine)
- Alternatif: Modelin kendi riskindeki azalma (`model_risk`); kontrol olarak yazıldı. Eski belirsizlik ödülü (`variance`) de kontroldür
- Gerekçe: Bir tam taramanın ortalama kazancı ikisinde yaklaşık aynıdır (model 80, gerçek 79; 168 uçuş), fakat yeni kötüleşme olan uçuşlarda model 38, gerçek 512; olmayanlarda model 92, gerçek −48. Model riski anomali bulmayı cezalandırır.
- Etkilenen config/dosya: `src/agriswarm/env/reward.py`, `src/agriswarm/env/parallel_env.py`, `src/agriswarm/env/scenario.py` (`Season.true_change`)
- Geçerlilik / yeniden gözden geçirme koşulu: Ödül gizli gerçeği kullanır; gözlem, maske, `infos` ve merkezi state'e girmez, gerçek tarlada hesaplanamaz. Uçuştan uçuşa çok oynar; öğrenme gürültülü çıkarsa T12'de yeniden bakılır.

### D-031 | 2026-12-28 | T06 — **ana ödül D-042/D-044 ile değişti; yalnız kontrol için geçerli**
- Karar: Ödül ağırlıkları
- Kullanıcının seçimi: `α = 0,5`, `β = 0,5`, `λ = 0,01`
- Alternatif: `λ = 0,05` (tam batarya 57 puan; ortalama uçuş kazancını, drone başına yaklaşık 59, neredeyse sıfırlar)
- Gerekçe: `λ = 0,01`'de tam batarya 11,4 puandır; enerji yalnız boşa uçmayı caydırır, yardımın bedeli taranmadan kalan yer olarak kalır.
- Etkilenen config/dosya: `configs/*.yaml` (`reward`)
- Geçerlilik / yeniden gözden geçirme koşulu: `α`/`β` H2 için, `λ` ayrı deneyde değiştirilir. S1–S3 tablosu elle hesap için `λ = 1` kullanır. `W`'nin enerji fiyatı T14'te sabitlenir.

### D-032 | 2026-12-28 | T06
- Karar: Çift yönlü olay (kullanıcının önerisi)
- Kullanıcının seçimi: Stres iki uçuş arasında 0,2'den fazla artarsa **veya azalırsa** olaydır; iki yönde aynı maliyetler. Çağrı, son çekimde olay olasılığı en yüksek hücre içindir; yönü `z`'nin işareti söyler
- Alternatif: İyileşmeyi kaçırmanın bedelini düşürmek (örneğin 5)
- Gerekçe: Tahminden olağan dışı sapmaların hepsi incelemeye değer. Olay içeren uçuşların payı %26'dan %39'a çıkar (186 uçuş, doğrulama seed'leri).
- Etkilenen config/dosya: `src/agriswarm/env/reward.py`, `src/agriswarm/env/change.py` (`prob_change_beyond`), `src/agriswarm/env/parallel_env.py`, `src/agriswarm/env/observation.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Tam taramada kötüleşme hücrelerinin %97'si, iyileşme hücrelerinin yalnız %39'u yakalanır; nedeni incelenmedi. Yanlış alarm uçuş başına 80'den 93 hücreye çıkar. Uygulama ayrıntıları: çağrı seçeneği her yeni çekimden sonra açılır; kaba özetteki `max_w_mean` katmanı `max_abs_w` oldu (D-025).

### D-033 | 2026-12-28 | T06 — **D-036 ile düzeltildi: tekrar Survey bilgi değeri getirmez**
- Karar: Bilgi toplamanın değeri
- Kullanıcının seçimi: Ödüle, haritadaki belirsizlik azalması (hücre varyansının başlangıca oranı) 0,1 ağırlıkla eklenir
- Alternatif: Taranan her yeni hücreye sabit puan
- Gerekçe: D-030'un ödülü sakin uçuşta taramaya değer vermiyordu (uçuşların %74'ünde ödül eksiydi); bu bir tasarım hatasıydı. Çift yönlü olayla %67, bilgi değeriyle %20'ye iner. Bir önceki uçuşta atlanan hücre 0,24, taranmış hücre 0,21, aynı uçuşta ikinci tarama 0,14 kazandırır (ağırlıksız).
- Etkilenen config/dosya: `configs/*.yaml` (`info_weight`), `src/agriswarm/env/reward.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Olağan gelişimde ortalama hâlâ eksidir (−32), çünkü yanlış alarmlar yoğundur. `W` bilgi değerini içermez.

### D-034 | 2026-12-28 | T06 — **açılma koşulu D-035'te netleştirildi**
- Karar: Erken dönüş
- Kullanıcının seçimi: RETURN, drone'un kendi bölgesi bildiği kadarıyla tamamen taranınca veya batarya yalnız dönüşe yetince açılır
- Alternatif: Dönüşü serbest bırakıp yalnız ödülle caydırmak
- Gerekçe: Erken dönmek hiçbir koşulda anlamlı değildir. Bataryayı yardıma harcayıp kendi bölgesinde yer bırakmak serbest kalır; araştırılan karar budur.
- Etkilenen config/dosya: `src/agriswarm/env/parallel_env.py` (`action_mask`)
- Geçerlilik / yeniden gözden geçirme koşulu: Kural ortamdadır; `Flight` fiziksel olarak dönüşü hep kabul eder, `follow` da dönüş önerebilir. T07 politikaları maskeye uymalıdır.

### D-035 | 2026-12-28 | T07
- Karar: WAIT ve dönüşün açılması
- Kullanıcının seçimi: İsteğe bağlı bekleme kalkar. Yalnız çakışmada zorunlu bekleme olur ve 1 enerji harcar; batarya 1138 kalır
- Alternatif: Yarı enerjiyle bekleme; bedava bekleme (süre sınırı gerektirir)
- Gerekçe: WAIT, Survey kadar enerji harcayıp hiçbir şey getirmiyordu (kullanıcının tespiti).
- Etkilenen config/dosya: `src/agriswarm/env/parallel_env.py` (`action_mask`)
- Geçerlilik / yeniden gözden geçirme koşulu: `Action.WAIT` numarası durur ama maskesi hep kapalıdır; `Flight` fiziksel olarak kabul eder. **Uygulama yorumu:** WAIT olmayınca birkaç birim enerjisi artan drone boşuna dolaşmak zorunda kalırdı; bu yüzden RETURN, kendi bölgesinde bataryanın yettiği yeni bir Survey kalmayınca açılır (D-034'ün "batarya yalnız dönüşe yetince" koşulunun genişletilmesi).

### D-036 | 2026-12-28 | T07
- Karar: Tekrar tarama
- Kullanıcının seçimi: Tekrar bakmak yalnız Inspection ile, yeni bilgi getirdiğinde anlamlıdır
- Alternatif: Bilgi ağırlığını düşürmek
- Gerekçe: D-033'ün ödülü tekrar taramayı özendiriyordu: 120 uçuşta her yeri iki kez tarayıp tarlanın %80'inde kalmak takıma 284, tam tarama 259 puan veriyordu.
- Etkilenen config/dosya: `src/agriswarm/env/parallel_env.py`, `src/agriswarm/env/belief.py` (`novel_var`), `src/agriswarm/env/reward.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Uygulama: ayak izinde drone'un taranmamış bildiği yer yoksa Survey kapalıdır; bilgi değeri hücrenin ilk Survey'i ve Inspection'lar için sayılır. Kısmen örtüşen Survey haritayı yine kesinleştirir. Kontrol (80 uçuş): her çekimin yanında Inspection yapmak tarlanın %56'sında kalır ve tam taramadan 73 ± 28 puan az kazandırır.

### D-037 | 2026-12-28 | T07 (D-021'in yön kısıtının yerine)
- Karar: Rota yönü
- Kullanıcının seçimi: Drone ileri ve geri yönü karşılaştırır, geride en az eksik bırakanı seçer; eşitlikte ileri
- Alternatif: Yalnız ileri yön
- Gerekçe: Tek yardımın 186 hücrelik eksiği 15 uçuş yerine sonraki uçuşta kapanır; her uçuşta yardımda ortalama eksik 433'ten 191 hücreye iner (40 uçuş).
- Etkilenen config/dosya: `src/agriswarm/env/drone.py` (`gap_first_route`)
- Geçerlilik / yeniden gözden geçirme koşulu: Eksik, `missed + 1` ile ağırlıklanır. T03b betiği (`plot_season.py`) eski kuralı göstermeyi sürdürür.

### D-038 | 2026-12-28 | T07 — **"kendi bölgesinde kalır" kuralı D-042 ile kalkar (T08d)**
- Karar: Baseline politikaları
- Kullanıcının seçimi: Ana karşılaştırma varyans odaklı politika (tekrar taramaz, kendi bölgesinde kalır); random yalnız alt sınır; sabit şerit temel uçuş. Hiçbiri çağrı yapmaz veya yardıma gitmez (Ç0)
- Alternatif: Varyans politikasının tekrar taramaya izin vermesi (denemede tarlanın %49'unu taradı)
- Gerekçe: Yardımın etkisi ayrı ölçülebilir.
- Etkilenen config/dosya: `src/agriswarm/policies/baselines.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Varyans politikası doğrudan ölçüm varyansını kullanır; bu değere bağlı olmadığından sürprize tepki vermez. Adayları temel uçuşun çekim noktalarıdır.

### D-039 | 2026-12-28 | T08
- Karar: Replay biçimi
- Kullanıcının seçimi: Kayıttan oynayan, tarayıcıda açılan tek HTML dosyası; oynat/durdur, zaman çubuğu, tek adım, "çağrıya git"
- Alternatif: Matplotlib ile GIF (kare atlar, durdurulup incelenemez)
- Gerekçe: Bir adımlık çağrı gecikmesi görünür kalır; yeni bağımlılık gerekmez.
- Etkilenen config/dosya: `src/agriswarm/visualization.py`, `src/agriswarm/replay.html`, `pyproject.toml` (html dosyası pakete girer)
- Geçerlilik / yeniden gözden geçirme koşulu: Harita karesi değil, değişen hücreler saklanır (deney: iki uçuş 2,1 MB). Değerler yuvarlanır: olasılık 0,01, belirsizlik 0,001. **Kullanıcının görsel tercihi:** varsayılan katman stres tahminidir ve yeşil-sarı-kırmızı renklenir; bugün taranmamış yer soluktur; drone, Inspection (büyüteç), Survey (vizör) ve çağrı (radyo dalgası, hedef iğnesi) kendi simgeleriyle çizilir. Yan yana politika karşılaştırması ve estetik T16'dadır.

### D-040 | 2026-12-28 | T08
- Karar: Bilgi katmanları
- Kullanıcının seçimi: A'nın ve B'nin bildiği iki ayrı harita (stres tahmini, olay olasılığı veya belirsizlik; taranmamış yer), olay kaydı ve başta kapalı gözlemci paneli
- Alternatif: Gözlemci paneli hep açık
- Gerekçe: Gizli bilgi drone'un bildiğiyle karışmaz. Ödül de gizli gerçekten hesaplandığı için gözlemci panelindedir.
- Etkilenen config/dosya: `src/agriswarm/visualization.py`, `src/agriswarm/replay.html`
- Geçerlilik / yeniden gözden geçirme koşulu: Diğer drone son yayınladığı yerde çizilir. Sapma iki uçuşun karşılaştırmasıdır, B'nin bilgisi değildir; bu yüzden olay kaydının yanında durur.

### D-041 | 2026-12-28 | T08
- Karar: Gösterim senaryosu
- Kullanıcının seçimi: Aynı tarla ve aynı çağrıyla iki uçuş: B gider / B gitmez. A, olay olasılığı 0,9'u geçtikçe çağırır ve rotasına devam eder; giden B, çağrılan hücreyi ve dört komşusunu Inspection ile inceler. **İlk incelemede kullanıcı düzeltti:** çağrı sayısı bir ile sınırlı değildir; B gidiş ve dönüşte A'nın taranmamış şeridini de Survey ile tarar, A "taradım" yayınıyla orayı atlar
- Alternatif: A merkezi inceler, B çevreyi Survey ile tarar
- Gerekçe: B'nin sapması ve taramadan bıraktığı yer iki uçuşun farkından doğrudan okunur.
- Etkilenen config/dosya: `scripts/demo_help.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Elle yazılmıştır, politika değildir; 0,9 yalnız gösterim eşiğidir. Uygulama ayrıntıları: B başladığı incelemeyi bitirir, sonra en yeni geçerli çağrıya bakar; A'dan önce varabileceği şeridi seçer; engellenince yana çekilir. Ham ölçüm paylaşılmaz (D-023 değişmedi). Tek seçilmiş örnek yardımın değdiğini veya değmediğini göstermez (T09).

### D-042 | 2026-12-29 | Yol haritası 0.4 (D-006'nın sahiplik kuralının yerine)
- Karar: Bölgeler ve oyun türü (kullanıcının önerisi)
- Kullanıcının seçimi: Bölge sahipliği kalkar; sol/sağ yalnız başlangıç yönüdür. İki drone her yeri tarayabilir ve aynı ortak ödülü alır. Dönüş, tarlada bataryanın yettiği taranmamış yer kalmayınca açılır
- Alternatif: Genel toplamlı ödülün ana deney kalması, ortak ödülün kontrol olması
- Gerekçe: İki drone aynı işletmenin aynı amacına hizmet eder; bölgesel çıkar bizim eklediğimiz bir varsayımdı. Problem, bilgi değerine göre dinamik karar ile en geniş taramanın dengesi olur.
- Etkilenen config/dosya: `AgriSwarm_PROJECT_ROADMAP.md` 0.4; kod T08b–T08d'de değişecek
- Geçerlilik / yeniden gözden geçirme koşulu: İki batarya birlikte tarlayı ancak bir kez taramaya yeter; diğerinin bıraktığı yere gitmek toplam açığı kapatmaz. Genel toplamlı ödül kodda kontrol olarak kalır. D-019'un "bölge sahibi geçer" kuralı D-045 ile değişti.

### D-043 | 2026-12-29 | Yol haritası 0.4
- Karar: Çağrının içeriği
- Kullanıcının seçimi: "Taradım" yayını sürer; çağrı, onu tetikleyen çekimin ölçümlerini de taşır (Survey'de 9 hücre). Başka ham ölçüm paylaşılmaz
- Alternatif: Bütün ölçümlerin anında paylaşılması; karşılaştırma kolu olur (Ç4)
- Gerekçe: Cevap kararı gerçek veriyle verilir ve çağrının değeri ölçülebilir kalır. Her şey paylaşılsaydı iki drone aynı haritayı görür, çağrı büyük ölçüde gereksizleşirdi.
- Etkilenen config/dosya: T08b'de `src/agriswarm/env/observation.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Çağrı sayısı sınırsızdır (D-041); haberleşme bedeli yoktur. Bu yüzden her çekimi çağrıyla göndermek bir yan yoldur ve fiilen tam paylaşıma döner; T08c'de ölçülür, T13'te haberleşme sınırı sorulur.

### D-044 | 2026-12-29 | Yol haritası 0.4 (D-030, D-033'ün genişletilmesi)
- Karar: Takım ödülünün terimleri
- Kullanıcının seçimi: Gerçek hata maliyetindeki azalma kalır; iki terim eklenir: (1) uçuş sonunda, üst üste atlandıkça büyüyen taranmamış hücre cezası, (2) belirsizlik azalmasının gerçek olay hücrelerinde daha yüksek ağırlık alması
- Alternatif: Her Inspection'a sabit puan (gereksiz incelemeyi özendirir)
- Gerekçe: Bugünkü ödül ikisini de zayıf karşılar: T08'in seed 44 örneğinde 1377 taranmamış hücre takımın bilgi kazancını yalnız 34 puan düşürdü; en riskli 5 hücreyi incelemek 3,4 puandır (T06).
- Etkilenen config/dosya: T08c'de `src/agriswarm/env/reward.py`, `configs/*.yaml`
- Geçerlilik / yeniden gözden geçirme koşulu: Ağırlıklar seçilmedi; yan yollar ölçülüp kullanıcıya sorulacak.

### D-045 | 2026-12-29 | T08b (D-019'un geçiş hakkının yerine)
- Karar: Aynı hücreye yönelen iki drone
- Kullanıcının seçimi: Bataryası az olan geçer, diğeri bekler (1 adım, 1 enerji). Batarya da sürekli yayına girer (D-023'e ek), böylece sonuç öngörülebilir
- Alternatif: Bugünkü kural: sol yarıda A, sağ yarıda B geçer
- Gerekçe: Beklemek, enerjisi az olana daha pahalıdır.
- Etkilenen config/dosya: `src/agriswarm/env/drone.py`, `src/agriswarm/env/observation.py`
- Geçerlilik / yeniden gözden geçirme koşulu: **Uygulama yorumu:** bataryalar eşitse eski yarı kuralı geçerlidir. Yayın bir adım gecikir, yani bilinen batarya bir adım öncesinindir. Duran veya inceleyen drone'un hücresine girilemez; yer değiştirmek isteyen iki drone da bekler.

### D-046 | 2026-12-29 | T08b
- Karar: Actor girdisinden bölge bilgisinin çıkması
- Kullanıcının seçimi: `own_zone` katmanı kalkar; "bölgemde kalan" yerine "tarlada kalan taranmamış" oranı gelir
- Alternatif: Katmanın "başlangıç tarafım" adıyla kalması
- Gerekçe: Girdi küçülür ve eski bölge alışkanlığı öğretilmez.
- Etkilenen config/dosya: `src/agriswarm/env/observation.py`
- Geçerlilik / yeniden gözden geçirme koşulu: İki drone iş bölümünü öğrenemezse (T12) yeniden bakılır.

### D-047 | 2026-12-30 | T08c (D-010'un varyans kısmının yerine)
- Karar: Başlangıç belirsizliği (yanlış alarmların azaltılması)
- Kullanıcının seçimi: `prior_var = 1,0` (veriden hesaplanan 0,0349 / 0,0354 yerine); ortalama değişmez
- Alternatif: Düzeltmeyi T09'un hemen öncesine bırakmak (ödül ağırlıkları yeniden ölçülürdü)
- Gerekçe: Dar öncül, eskiden beri stresli yerleri ortalamaya çekiyordu (tahmin hatası −0,098); model bu yerlerin normal hâlini yeni olay sanıyordu. 64 tam taranmış deney tarlasında yanlış alarm uçuş başına 86'dan 38'e indi, yakalanan olay hücresi %82'den %88'e, 0,9 çağrı eşiğinin isabeti %24'ten %43'e çıktı.
- Etkilenen config/dosya: `configs/*.yaml` (`belief.prior_var`)
- Geçerlilik / yeniden gözden geçirme koşulu: Yalnız 1,0 denendi ve yalnız deney ayarında ölçüldü. İyileşmelerin yakalanması hâlâ zayıf (269 hücrenin 146'sı).

### D-048 | 2026-12-30 | T08c
- Karar: Taranmamış hücre cezası
- Kullanıcının seçimi: `c_u = 0,05`; `f = min(üst üste atlanan uçuş, 5)`, bu uçuş dahil. Uçuş sonunda bir kez kesilir
- Alternatif: `c_u = 0,10` (basit inceleme ve yardım kurallarının hepsi tam taramanın 11–38 puan gerisinde kalırdı)
- Gerekçe: Cezasız ödülde boş yerde inceleme, yaklaşık 770 hücreyi taranmamış bıraktığı hâlde tam taramayla aynı puanı alıyordu; 0,05 ile yaklaşık 38 puan geride kalır.
- Etkilenen config/dosya: `src/agriswarm/env/reward.py`, `src/agriswarm/env/parallel_env.py`, `configs/*.yaml` (`unscanned_cost`, `max_skips`)
- Geçerlilik / yeniden gözden geçirme koşulu: Kontrol sinyallerinde de uygulanır; kapatmak için `unscanned_cost: 0`.

### D-049 | 2026-12-30 | T08c
- Karar: Gerçek olay hücresinde bilgi kazancının ağırlığı
- Kullanıcının seçimi: 60 kat; `λ = 0,01` kalır
- Alternatif: 100 kat (olaylı tarlada ortalama 1185 hücreyi boş bırakan 5 hücrelik inceleme de +59 puan alırdı)
- Gerekçe: Survey olayların çoğunu zaten yakaladığından Inspection karar maliyetini düşürmüyor; onu değerli yapan yalnız bu ağırlıktır. 60 katta isabetli inceleme kazandırır, rastgele inceleme kazandırmaz.
- Etkilenen config/dosya: `src/agriswarm/env/reward.py`, `configs/*.yaml` (`event_weight`)
- Geçerlilik / yeniden gözden geçirme koşulu: Ağırlık gizli gerçeği kullanır; yalnız ödülde kalır, `model_risk` kontrolünde uygulanmaz. Olay hücresinin ilk Survey'i de bu ağırlığı alır.

### D-050 | 2026-12-30 | T08c (D-041'in teyidi)
- Karar: Bedava çağrıların bütün haritayı paylaşmaya dönmesi
- Kullanıcının seçimi: Şimdilik dokunulmaz; çağrı sayısı sınırsız ve bedavadır, eğitimde kaydedilir
- Alternatif: Her çağrıya küçük enerji bedeli (faydalı çağrıları da caydırabilirdi)
- Gerekçe: Çağrı ödülü doğrudan artırmaz. Her çekim çağrılırsa (uçuş başına 560) iki drone da bütün ölçümleri bilir; çağrısız her biri yarısını.
- Etkilenen config/dosya: Yok
- Geçerlilik / yeniden gözden geçirme koşulu: T13'te haberleşme sınırıyla birlikte yeniden sorulur.

### D-051 | 2026-12-30 | T09
- Karar: Sabit eşik politikası
- Kullanıcının seçimi: Son çekimde sapma `|z| > 3` ise o hücre ve dört komşusu incelenir; bedele bakılmaz
- Alternatif: `|z| > 4` (daha isabetli, ama uçuş başına yalnız 1–2 hücre işaretler)
- Gerekçe: Bilerek basit tutulan karşılaştırmadır.
- Etkilenen config/dosya: `src/agriswarm/policies/decision.py` (`Z_LIMIT`)
- Geçerlilik / yeniden gözden geçirme koşulu: `z`, hücrenin bugünkü bütün ölçümlerinin uçuş başındaki beklentiden farkıdır.

### D-052 | 2026-12-30 | T09
- Karar: Beklenen değer politikasının adayları ve ufku
- Kullanıcının seçimi: Drone'un çevresindeki 3 × 3 hücre; her seferinde tek inceleme, sonra yeniden hesap. Ertelenen taramanın bedeli ödül ağırlıklarından ve modelden, uçuş başında hesaplanır
- Alternatif: 9 × 9 hücre (hesabı daha pahalı; ön ölçümde kazancı daha yüksek değildi)
- Gerekçe: Ön ölçümde (28 tarla) tam taramayı ortalamada geçen ilk kural: +16 ± 10.
- Etkilenen config/dosya: `src/agriswarm/policies/decision.py`, `src/agriswarm/env/change.py` (`prob_after`)
- Geçerlilik / yeniden gözden geçirme koşulu: **Düzeltme:** ön ölçümdeki 0,31 puanlık enerji bedeli, bir Survey'in belirsizliği %85 azalttığı varsayımına dayanıyordu; ölçülen azalma yaklaşık %27'dir. Koddaki hesap karar riskini ve olay ağırlığını da sayar.

### D-053 | 2026-12-30 | T09
- Karar: Çağrının beklenen değer politikasına girişi
- Kullanıcının seçimi: İki drone da yerinde inceler. Kendisinin incelemesi değmeyen drone çağırır; diğeri, beklenen fayda inceleme ve yol bedelini aşarsa gider
- Alternatif: A hiç incelemez, yalnız çağırır (ön ölçümde +5 ± 3; yardım daha sık görülür)
- Gerekçe: İki drone aynı işi yaptığından yerinde inceleme çoğu zaman daha ucuzdur.
- Etkilenen config/dosya: `src/agriswarm/policies/decision.py`, `src/agriswarm/policies/baselines.py` (`fly`)
- Geçerlilik / yeniden gözden geçirme koşulu: **Uygulama yorumu:** her çekimde çağırmamak için, hücre orada duran bir drone için incelemeye değer olmalıdır. Gelen, çağıranın o hücreleri incelemeyeceğini varsayar. Yardımı anlamlı kılacak bir değişiklik T10'dan önce kullanıcıya sorulur.

### D-054 | 2026-12-30 | T09b
- Karar: İnceleme sensörünün dağılımı
- Kullanıcının seçimi: Inspection sensörü yalnız B'dedir; A tarar ve çağırır
- Alternatif: Özdeş drone'lar (büyük gridde 121 çağrının hiçbiri kabul edilmedi)
- Gerekçe: "Gideyim mi, taramama devam mı edeyim?" sorusu B için gerçek bir karar olur. Ön ölçümde B 97 çağrının 22'sini kabul etti; her çağrıya gitmek −49 ± 21 kaybettirdi. Yardımın kendi katkısı (+7 ± 5) kanıtlanmış değildir.
- Etkilenen config/dosya: `configs/*.yaml` (`drone.inspectors`), `src/agriswarm/env/drone.py`, `src/agriswarm/policies/decision.py`
- Geçerlilik / yeniden gözden geçirme koşulu: D-053'ün "iki drone da yerinde inceler" bölümünün yerine geçer. `inspectors: [0, 1]` eski davranışı aynen verir. 16 × 12 gridde yardımın katkısı ölçülemedi; eğitim gridi T12'de sorulur.

### D-055 | 2027-01-02 | T10
- Karar: Actor ağının türü
- Kullanıcının seçimi: MLP, 128 nöronlu iki gizli katman; 8 uçuş eylemi için logit
- Alternatif: Pencere için CNN (116.120 parametre; ölçümde yaklaşık 3 kat yavaş)
- Gerekçe: Pencere küçüktür ve drone hep ortasındadır; aynı göreli hücre girdide hep aynı sıradadır.
- Etkilenen config/dosya: `src/agriswarm/policies/networks.py` (`HIDDEN`, `Actor`)
- Geçerlilik / yeniden gözden geçirme koşulu: Ölçüm yalnız hız ve boyuttur, öğrenme karşılaştırması değildir. Yol haritasına uygun olarak çağrı otomatiktir; ağın çağrı çıktısı yoktur (T13). Uygulama seçimleri: Tanh, ortogonal başlangıç, actor'ın son katmanı 0,01 kazançla başlar.

### D-056 | 2027-01-02 | T10
- Karar: Actor'ların paylaşımı
- Kullanıcının seçimi: A ve B için iki ayrı actor
- Alternatif: Ortak ağ ve girdiye sensör rolü (drone başına iki kat veri)
- Gerekçe: İnceleme sensörü yalnız B'dedir (D-054) ve rol gözlemde yazmaz.
- Etkilenen config/dosya: `src/agriswarm/policies/networks.py`
- Geçerlilik / yeniden gözden geçirme koşulu: Taramayı iki ağ ayrı ayrı öğrenir, daha çok uçuş isteyebilir. Ortak ağ sonraki ablasyondur.

### D-057 | 2027-01-02 | T10
- Karar: Critic'in girdisi
- Kullanıcının seçimi: Merkezi state'in tamamı (iki gözlem, tam harita, zaman) ve aynı gövdeli MLP; iki drone için tek critic
- Alternatif: Haritanın 6 × 8 blok özeti (girdi 2745, 368.129 parametre, yaklaşık 7 kat hızlı; önerilen buydu)
- Gerekçe: Haritadan bilgi atılmaz.
- Etkilenen config/dosya: `src/agriswarm/policies/networks.py` (`critic_input`, `Critic`)
- Geçerlilik / yeniden gözden geçirme koşulu: Deney gridinde 26.457 girdi ve 3.403.265 parametre. Critic bir tarla ölçüsüne bağlıdır: küçük gridde eğitilen critic büyükte kullanılamaz, actor kullanılabilir. T12'de yavaş kalır veya az uçuşu ezberlerse özet yeniden sorulur.

### D-058 | 2027-01-02 | T11
- Karar: Geleceğin ağırlığı (`gamma`, `lambda`)
- Kullanıcının seçimi: `gamma = 1`, `lambda = 0,95`
- Alternatif: `gamma = 0,999` veya `0,99`
- Gerekçe: Öğrenilen hedef, ölçülen toplam ödülle aynı olur. Deney gridinde uçuş 1138 adımdır; uçuş sonu cezasının ilk adımdan görünen payı 0,999'da %32, 0,99'da %0,00'dır. Batarya uçuşu hep bitirir, toplam sonludur.
- Etkilenen config/dosya: `src/agriswarm/policies/ppo.py` (`gae`)
- Geçerlilik / yeniden gözden geçirme koşulu: Uzak sonuçları critic'in öğrenmesi gerekir; öğrenemezse T12'de yeniden sorulur.

### D-059 | 2027-01-02 | T11
- Karar: Bir güncellemenin verisi
- Kullanıcının seçimi: Tam uçuşlar; debug'da 16, deneyde 8
- Alternatif: Sabit 2048 adım (deneyde iki uçuştan az, uçuş ortadan bölünür)
- Gerekçe: Tarlalar çok farklıdır: 5 deney tarlasında şerit politikası 68 ile 1730 arasında ödül aldı.
- Etkilenen config/dosya: `src/agriswarm/policies/rollout.py`, `configs/*.yaml` (`ppo.flights`)
- Geçerlilik / yeniden gözden geçirme koşulu: Deneyde 8 uçuşun critic girdisi yaklaşık 0,9 GB tutar (hesap). T12'de grid seçilince sayı yeniden bakılır.

### D-060 | 2027-01-02 | T11
- Karar: Critic hedefinin ölçeği
- Kullanıcının seçimi: Hareketli ortalama ve standart sapmayla ölçekleme; GAE'den önce gerçek birime geri çevrilir
- Alternatif: Sabit sayıya bölme; ölçekleme yok
- Gerekçe: Hedef yüzlerle ölçülür, eğitimsiz critic'in çıktısı 1'in altındadır. İki gridde elle ayar istemez.
- Etkilenen config/dosya: `src/agriswarm/policies/ppo.py` (`TargetScale`)
- Geçerlilik / yeniden gözden geçirme koşulu: Ortamın ödülü değişmez. **Uygulama seçimi:** ölçekte eski güncellemelerin payı 0,9'dur (yaklaşık son 10 güncelleme); ölçek değişince critic'in son katmanı ayrıca düzeltilmez.

### D-061 | 2027-01-02 | T11
- Karar: PPO başlangıç ayarları
- Kullanıcının seçimi: clip 0,2; entropy 0,01; Adam, öğrenme hızı 0,0005; 5 tur × 4 parça; gradient sınırı 0,5. A, B ve critic için ayrı optimizer
- Alternatif: Sorulmadı; yaygın başlangıç değerleri paket olarak onaylandı
- Gerekçe: Ağlar ve optimizer'lar ayrı olduğundan value loss ağırlığı gerekmez. İnmiş drone'un seçeneksiz adımları actor güncellemesine ve avantaj ortalamasına girmez (D-026).
- Etkilenen config/dosya: `src/agriswarm/policies/ppo.py` (`PPOConfig`, `Learner`), `configs/*.yaml` (`ppo`)
- Geçerlilik / yeniden gözden geçirme koşulu: Değerler bu problemde henüz ayarlanmadı. **Uygulama seçimi:** avantaj, her actor için yalnız seçenekli adımlar üzerinden ortalama 0, sapma 1 olacak biçimde normalize edilir.
