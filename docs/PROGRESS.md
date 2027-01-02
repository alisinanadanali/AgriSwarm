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

## Yol haritası 0.2 revizyonu
- Durum: Yalnız doküman; ayrıntı `AgriSwarm_PROJECT_ROADMAP.md` §11. T02, T02a–T02c olarak bölündü.

## T02a — Bugünkü ölçüm ve temel belief
- Durum: Tamamlandı
- Onaylanan parametreler: D-008, D-009, D-010
- Değiştirilen dosyalar: `configs/debug.yaml`, `configs/experiment.yaml`, `src/agriswarm/env/sensor.py`, `src/agriswarm/env/belief.py`, `scripts/compute_prior.py`, `scripts/plot_belief.py`, `tests/test_sensor_belief.py`, `README.md`, `AgriSwarm_PROJECT_ROADMAP.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe scripts/compute_prior.py --config configs/experiment.yaml` (ve `debug.yaml`)
  - `.venv/Scripts/python.exe -m pytest`
  - `.venv/Scripts/python.exe scripts/plot_belief.py --config configs/experiment.yaml --seed 42` (ve `debug.yaml`)
- Test sonucu (gerçek): 67 passed (28 T02a + 39 önceki)
- Örnek çıktı (experiment, seed 42, üst yarı Survey + 20 Inspection): ölçülen hücrelerde MAE 0,0864 (yalnız öncül 0,1146); varyans 0,0277 → bir Survey 0,0124 → en düşük 0,00208. Tek örnektir, performans iddiası değildir.
- Açık sorunlar: `covered` maskesi yalnız Survey ile açılır (T03 kapsama sözleşmesine uygun yorum); Inspection yalnız `count`'u artırır. Bölge sahipliği kontrolü T03'tedir.
- Sıradaki görev: T02b — Önceki uçuşlardan bugünün tahmini
- Kullanıcı onayı: Onaylandı (2026-12-27), commit + push

## T02b — Önceki uçuşlardan bugünün tahmini
- Durum: Tamamlandı (revizyonlar: parazit kaldırıldı, eksik geçmiş rotadan doğuyor, dört tür eşit katsayılı)
- Onaylanan parametreler: D-011, D-012, D-013 (geçici varsayımlar D-012'de); D-010 değerleri yeniden hesaplandı
- Değiştirilen dosyalar: `src/agriswarm/env/scenario.py`, `src/agriswarm/env/forecast.py`, `src/agriswarm/env/belief.py` (`from_maps`), `configs/*.yaml`, `scripts/compute_prior.py`, `scripts/plot_forecast.py`, `tests/test_scenario_forecast.py`, `tests/test_sensor_belief.py`, `AgriSwarm_PROJECT_ROADMAP.md`, `README.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`. `field.py` değişmedi.
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe scripts/compute_prior.py --config configs/experiment.yaml` (ve `debug.yaml`)
  - `.venv/Scripts/python.exe -m pytest <dosya>` (dört test dosyası paralel)
  - `.venv/Scripts/python.exe scripts/plot_forecast.py --config configs/experiment.yaml --seed 42` (ve `debug.yaml`)
- Test sonucu (gerçek): 115 passed (48 T02b + 28 T02a + 39 önceki)
- Örnek çıktı (experiment, seed 42–49, tür başına 8 parsel): bugünkü durum için MAE filtrede 0,066–0,075, yalnız öncülde 0,112–0,121, son gözlemde 0,120–0,126; son geçmiş uçuşta ortalama %15 hücre eksik. Küçük örnektir.
- Açık sorunlar: Yeni kötüleşmede |w| > 0,2 olan hücrelerde filtre hatası, bildirdiği standart sapmanın yaklaşık 4,5 katı (iyileşmede 2,6). Aynı `q` ile kurulan Gauss değişim modeli T02c'de `P(w > δ)`'yı gerçek olayda bile sıfıra yakın tutar.
- Sıradaki görev: T02c — Şaşırtıcı ölçüm ve henüz görülmeyen komşular
- Kullanıcı onayı: Onaylandı (2026-12-27), commit + push

## T02c — Şaşırtıcı ölçüm ve henüz görülmeyen komşular
- Durum: Tamamlandı
- Onaylanan parametreler: D-014, D-015, D-016
- Değiştirilen dosyalar: `src/agriswarm/env/change.py` (yeni), `src/agriswarm/env/belief.py` (`has_seen`), `configs/*.yaml` (`change`), `scripts/compute_prior.py`, `scripts/plot_change.py` (yeni), `tests/test_change.py` (yeni), `tests/test_sensor_belief.py`, `AgriSwarm_PROJECT_ROADMAP.md`, `README.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe scripts/compute_prior.py --config configs/experiment.yaml` (ve `debug.yaml`)
  - `.venv/Scripts/python.exe -m pytest <dosya>` (beş test dosyası paralel)
  - `.venv/Scripts/python.exe scripts/plot_change.py --config configs/experiment.yaml --seed 42` (ve `debug.yaml`)
- Test sonucu (gerçek): 148 passed (33 T02c + 48 T02b + 28 T02a + 39 önceki)
- Ölçüm (experiment, tür başına 6 parsel, seed 100042–100047, her iki şeritten biri Survey, geçici betik): yeni kötüleşmede `w > 0,2` olan 366 hücrede `P(w > 0,2) > 0,5` oranı taranan hücrelerde 0,68, görülmeyenlerde 0,49; tek Gauss ve komşusuz kontrollerde 0,00. Olay olmayan hücrelerde yanlış işaretleme: onset %0,10, kalıcı %0,05, iyileşme %0,05, olağan gelişim %0,73. Kalıcı türde tek ölçümde `z > 2` oranı %1,9, `z > 3` oranı %0,1. Küçük örnektir; 0,2 eşiği yalnız gösterimdir.
- Yerel çözümün yoğun çözümle farkı (debug, tek Gauss, 20 parsel): `w` ortalamasında ortalama 0,0026, en büyük 0,032 (posterior standart sapmasının 1,2 katı). Komşu sınırı kaldırılınca en büyük fark 0,0012.
- Açık sorunlar: (1) Olağan gelişimde yanlış işaretleme diğer türlerin yaklaşık 15 katı; filtrede eğilim terimi yok (D-013). (2) Güncelleme çekim başına yaklaşık 6,5 ms (T02a tipi güncellemeden belirgin yavaş); T14 eğitim bütçesine girdidir. (3) İlişki uzunluğu ve olay öncülü ihtiyatlı (D-015, D-016).
- Sıradaki görev: T03 — Drone hareketi, zorunlu rota ve ek bütçe
- Kullanıcı onayı: Onaylandı (2026-12-27), commit + push

## T03a — Hareket, batarya, temel uçuş, çakışma ve dönüş
- Durum: Tamamlandı
- Onaylanan parametreler: D-017, D-018, D-019, D-020
- Değiştirilen dosyalar: `src/agriswarm/env/drone.py` (yeni), `src/agriswarm/env/scenario.py` (`mirrored`), `configs/*.yaml`, `scripts/plot_flight.py` (yeni), `tests/test_drone.py` (yeni), `tests/test_scenario_forecast.py`, `AgriSwarm_PROJECT_ROADMAP.md` (0.3), `README.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe -m pytest -q <dosya>` (altı test dosyası paralel)
  - `.venv/Scripts/python.exe scripts/plot_flight.py --config configs/experiment.yaml` (ve `debug.yaml`)
- Test sonucu (gerçek): 243 passed (94 T03a + 149 önceki). D-011'i doğrulayan bir test, D-020 nedeniyle ilk koşuda başarısız oldu; yeni karara göre güncellendi ve bir test eklendi.
- Örnek çıktı (experiment): temel uçuş 1138 adım, iki batarya da 0, 4800/4800 hücre. Elle yazılmış yardımda B kendi bölgesinde 186 hücreyi (%7,8) taramadan bırakır; A'nın bölgesinde taradığı 54 hücrenin tamamını A da tarar.
- D-004 değerlendirmesi: iki yerel ve bir ortak `ChangeBelief` ile bir temel uçuşun harita güncellemesi 3,8 s sürdü (tek parsel, tek ölçüm); 1 milyon adım için yaklaşık 0,9 saat. Deney gridi 80 × 60 kalır; T14'te yeniden bakılır.
- Açık sorunlar: (1) Debug gridinde küçük bir yardım bile bölgenin yarısını eksik bırakır; debug yalnız doğrulama içindir. (2) Eksik kalan yer hep rotanın sonu, yani tarlanın altıdır. (3) T02b/T02c örnek ölçümleri tam geçmişle tekrarlanmadı.
- Sıradaki görev: T03b — Eksik hücre öncelikli rota ve uçuşlar arası aktarım
- Kullanıcı onayı: Onaylandı (2026-12-28), commit + push

## T03b — Eksikten başlayan rota ve uçuşlar arası aktarım
- Durum: Tamamlandı
- Onaylanan parametreler: D-021, D-022 (geçici varsayımlar ve uygulama yorumu orada)
- Değiştirilen dosyalar: `src/agriswarm/env/scenario.py` (`Season`), `configs/*.yaml`, `scripts/compute_prior.py`, `src/agriswarm/env/forecast.py` (`FlightMemory`), `src/agriswarm/env/drone.py` (`start_at_gap`), `scripts/plot_season.py` (yeni), `tests/test_season.py` (yeni), `AgriSwarm_PROJECT_ROADMAP.md`, `README.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe -m pytest -q <dosya>` (yedi test dosyası paralel)
  - `.venv/Scripts/python.exe scripts/plot_season.py --config configs/experiment.yaml --seed 42`
- Test sonucu (gerçek): 260 passed (17 T03b + 243 önceki). Öncüller yenilenince bir test önce başarısız oldu: `test_local_solution_against_dense[120-...]`, en büyük fark 0,00248, sınır 0,002. Neden: 6 hücrelik menzil kesmesi, hata `q` ile büyür. Menzil 8 hücreye çıkınca fark 2 tarlada 0,00146'dan 0,00029'a iner. Kullanıcı onayıyla sınır, değişimin standart sapmasına oranlandı (göreli sıkılık aynı, model kodu değişmedi)
- Örnek çıktı (experiment, elle yazılmış yardım): tek yardımdan kalan 186 hücrelik eksik, yardım tekrarlanmasa da 17. uçuşta sıfırlanır; arada uçuş başına en fazla 276 hücre eksiktir. Her uçuşta yardımda (100 uçuş) B'nin bölgesinde ortalama 434 hücre (%18) eksik kalır; hiçbir hücre üst üste 2 uçuştan fazla atlanmaz.
- Uzun dizi (ayrılmış seed'ler; deney 100, debug 200 tarla, 40 uçuş): ortalama stres deneyde 0,131'den başlar, 10. uçuştan sonra ortalama 0,156'dır; sürekli artış görülmedi.
- Açık sorunlar: (1) Yeni öncüllerle yakalama ve yanlış işaretleme oranları ölçülmedi; T06'da `δ` seçilmeden önce ölçülmeli. (2) Telafi rotası eksiği kaydırarak sürdürür (D-021). (3) Yardım planı anomaliye tepki vermez; politika değildir.
- Sıradaki görev: T04 — Local observation ve yardım protokolü
- Kullanıcı onayı: Onaylandı (2026-12-28), commit + push

## T04 — Local observation ve yardım protokolü
- Durum: Tamamlandı
- Onaylanan parametreler: D-023, D-024, D-025
- Değiştirilen dosyalar: `src/agriswarm/env/observation.py` (yeni), `configs/*.yaml` (`observation`), `scripts/plot_call.py` (yeni), `tests/test_observation.py` (yeni), `AgriSwarm_PROJECT_ROADMAP.md`, `README.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe -m pytest -q <dosya>` (sekiz test dosyası paralel)
  - `.venv/Scripts/python.exe scripts/plot_call.py --config configs/experiment.yaml --seed 42` (ve 43, 44)
- Test sonucu (gerçek): 280 passed (20 T04 + 260 önceki)
- Örnek çıktı (experiment, seed 44, yeni kötüleşme): A t=254'te ölçer, t=255'te çağırır, B t=256'da görür; çağrı t=364'te düşer. B'nin çağrı noktasındaki kendi olay olasılığı baştan sona 0,09 kalır, A'nınki 0,94'ten 1,00'a çıkar.
- Süre (üç tek ölçüm): bir uçuşta harita güncelleme 3,4–4,8 s, iki drone'un gözlemi 0,4–0,6 s.
- Açık sorunlar: (1) Seed 42 kalıcı türdedir (yeni kötüleşme yok), yine de olay olasılığı 0,91 ile gösterim çağrısı üretti ve sonra 0,66'ya indi; yeni öncüllerle yanlış alarm oranı T06'dan önce ölçülmeli. (2) Albani vd. (2017) §II-C karşılaştırması yapılamadı. (3) Yayın kaybı ve menzili modellenmedi.
- Sıradaki görev: T05 — Multi-agent ortam API'si
- Kullanıcı onayı: Onaylandı (2026-12-28), commit + push

## T05 — Multi-agent ortam API'si
- Durum: Tamamlandı
- Onaylanan parametreler: D-026, D-027, D-028
- Değiştirilen dosyalar: `src/agriswarm/env/parallel_env.py` (yeni), `tests/test_parallel_env.py` (yeni), `scripts/rollout.py` (yeni), `AgriSwarm_PROJECT_ROADMAP.md`, `README.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe -m pytest -q <dosya>` (dokuz test dosyası paralel, `OPENBLAS_NUM_THREADS=1`)
  - `.venv/Scripts/python.exe scripts/rollout.py --config configs/debug.yaml --seed 1 --steps 10`
- Test sonucu (gerçek): 295 passed (15 T05 + 280 önceki); PettingZoo `parallel_api_test` uyarısız geçti. İlk koşuda bir yeni test, bitmiş episode'da `step` çağırdığı için başarısız oldu; test düzeltildi, ortam kodu değişmedi.
- Örnek çıktı (debug, seed 1): 10 adımda 48 hücre taranır; A'nın t=3'te gönderdiği çağrı B'nin t=4 kararında görünür.
- Ölçüm (experiment, 2000 uçuş, geçerli eylemler arasından düzgün rastgele): uçuş medyan 10, en çok 89 adım sürer; ulaşılan en uzak hücre medyan 2 hücre ötededir. Neden: RETURN geri alınamaz.
- Açık sorunlar: (1) Bu yüzden düzgün rastgele politika T07'de zayıf bir baseline olur ve T10/T12'de öğrenme başlangıcını zorlaştırabilir; o görevlerde ele alınmalı. (2) Ödül geçicidir. (3) `state()` tek dizi değil, yapılı bir kayıttır. (4) T04'ün açık sorunları sürer.
- Sıradaki görev: T06 — Karar riski ve general-sum ödül
- Kullanıcı onayı: Onaylandı (2026-12-28), commit + push

## T06 — Karar riski ve general-sum ödül
- Durum: Tamamlandı
- Onaylanan parametreler: D-029–D-034 (ilk incelemede kullanıcı, ödülün erken dönüşe ittiğini fark etti; D-032–D-034 bunu düzeltir)
- Değiştirilen dosyalar: `src/agriswarm/env/reward.py` (yeni), `src/agriswarm/env/parallel_env.py` (geçici ödül kalktı, erken dönüş kapandı), `src/agriswarm/env/scenario.py` (`true_change`), `src/agriswarm/env/change.py`, `src/agriswarm/env/observation.py`, `scripts/plot_call.py`, `configs/*.yaml` (`reward`), `tests/test_reward.py` (yeni), `tests/test_parallel_env.py`, `scripts/show_reward.py` (yeni), `scripts/rollout.py`, `AgriSwarm_PROJECT_ROADMAP.md`, `README.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe -m pytest -q <dosya>` (on test dosyası paralel, `OPENBLAS_NUM_THREADS=1`)
  - `.venv/Scripts/python.exe scripts/show_reward.py --config configs/experiment.yaml --seed 100000 --flights 5`
- Test sonucu (gerçek): 319 passed. T05'in geçici ödüle, serbest dönüşe ve yalnız kötüleşme yönündeki çağrıya bağlı testleri yeni kurallara göre değiştirildi.
- Örnek çıktı (experiment, seed 100000, temel uçuş): üç sakin uçuşta ödül drone başına +53 ile +66; 79 olay hücreli iyileşmede A +365,6, B +482,6; 88 olay hücreli kötüleşmede A +466,5, B +864,5.
- Ölçüm (geçici betikler, doğrulama seed'leri, 186 tam taranmış uçuş, son ödülle): en riskli 5 hücreyi incelemek yaklaşık 3,4 puan kazandırır (karar 3,2 ± 0,8, bilgi 0,3); elle yazılmış yardımın taramadan bıraktığı 186 hücrenin ortalama değeri 10,7 puandır (karar 6,3, bilgi 4,4).
- Ölçüm (experiment, 200 rastgele uçuş, erken dönüş kapalı): uçuş medyan 1017 adım sürer (önce 10), tarlanın ortalama %8'i taranır.
- Açık sorunlar: (1) Ödül hâlâ olaylı ve sakin uçuş arasında çok oynar; olağan gelişimde ortalama eksidir. İyileşmeler az yakalanır (%39), nedeni incelenmedi. (2) Yanlış alarmların kaynağı (eğilim terimi yok, D-013; olay karışımı) düzeltilmedi. (3) T03b'nin "yakalama oranları ölçülmedi" maddesi bu ölçümle kapandı; ölçüm yalnız tam taranmış uçuşlardadır.
- Sıradaki görev: T07 — Random, sabit şerit ve varyans odaklı baseline'lar
- Kullanıcı onayı: Onaylandı (2026-12-28), commit + push

## T07 — Random, sabit şerit ve varyans odaklı baseline'lar
- Durum: Tamamlandı
- Onaylanan parametreler: D-035, D-036, D-037, D-038
- Değiştirilen dosyalar: `src/agriswarm/policies/` (yeni), `src/agriswarm/env/parallel_env.py`, `src/agriswarm/env/reward.py`, `src/agriswarm/env/belief.py`, `src/agriswarm/env/drone.py`, `tests/test_baselines.py` (yeni), `tests/test_parallel_env.py`, `tests/test_reward.py`, `tests/test_season.py`, `scripts/compare_baselines.py` (yeni), `AgriSwarm_PROJECT_ROADMAP.md`, `README.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe -m pytest -q <dosya>` (on bir test dosyası paralel, `OPENBLAS_NUM_THREADS=1`)
  - `.venv/Scripts/python.exe scripts/compare_baselines.py --config configs/experiment.yaml --fields 4 --flights 2 --workers 5`
- Test sonucu (gerçek): 332 passed. İsteğe bağlı bekleyen T05 testleri yeni kurala göre değiştirildi.
- Örnek çıktı (experiment, seed 100000–100003, 4 tarla × 2 uçuş, uçuş başına ortalama):

| Politika | Taranan | Karar | Bilgi | Ödül A / B | Kaçan olay (13,6 içinden) | Yanlış alarm |
|---|---:|---:|---:|---:|---:|---:|
| random | %10,2 | 32,8 | 22,3 | 28,1 / 31,7 | 8,9 | 14,8 |
| strip | %100 | 6,0 | 121,9 | 94,1 / 75,0 | 4,0 | 90,2 |
| variance | %97,2 | −11,4 | 119,1 | 82,3 / 56,5 | 5,4 | 93,9 |

- Açık sorunlar: (1) Örnek küçüktür ve olay azdır; politikaları sıralamak için kullanılmaz (T14). (2) Yanlış alarmlar karar kazancını büyük ölçüde siler. (3) Bir uçuş yaklaşık 5–10 s sürer; sürenin yaklaşık yarısı `ChangeBelief` güncellemesidir (T14 bütçesi). (4) `RETURN` ve `WAIT` kuralları ortamdadır, `follow` bunları bilmez.
- Sıradaki görev: T08 — İzlenebilir görev animasyonu (ilk demo)
- Kullanıcı onayı: Onaylandı (2026-12-28), commit + push

## T08 — İzlenebilir görev animasyonu (ilk demo)
- Durum: Tamamlandı, kullanıcı incelemesi bekliyor
- Onaylanan parametreler: D-039, D-040, D-041
- Değiştirilen dosyalar: `src/agriswarm/visualization.py` (yeni), `src/agriswarm/replay.html` (yeni), `scripts/demo_help.py` (yeni), `tests/test_visualization.py` (yeni), `pyproject.toml`, `AgriSwarm_PROJECT_ROADMAP.md`, `README.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe -m pytest -q <dosya>` (on iki test dosyası paralel, `OPENBLAS_NUM_THREADS=1`)
  - `.venv/Scripts/python.exe scripts/demo_help.py --config configs/experiment.yaml --seed 44`
- Test sonucu (gerçek): 347 passed (15 T08 + 332 önceki). Testler ve ek koşular senaryoda üç hata buldu, üçü de düzeltildi: B, A'nın üssünün üzerinden geçmeye çalışıyordu; A'nın zaten tarayacağı şeride giriyordu; dönüşte A ile karşı karşıya kilitleniyordu (seed 46, 675 adım). Ortam kodu değişmedi. Replay Chrome'da gözle kontrol edildi, konsol hatası yok.
- İlk incelemede kullanıcının düzeltmesi: B'nin geçtiği yeri A yeniden tarıyordu, çünkü B orada hiç Survey yapmıyordu; ayrıca çağrı bir ile sınırlıydı. İkisi de değişti (D-041).
- Örnek çıktı (experiment, seed 44, yeni kötüleşme, 66 olay hücresi): A t=255'te çağırır, B t=256'da görür.

| Uçuş | Çağrı | B'nin gittiği | A'nın Survey'i | Ödül A / B | B bölgesinde taranmayan |
|---|---:|---:|---:|---:|---:|
| B gider | 38 | 10 | 246 | 499,8 / 249,5 | 1377 hücre |
| B gitmez | 42 | 0 | 280 | 469,2 / 258,7 | 0 |

- Ölçüm (experiment, seed 42, 43, 46–55; 12 uçuş, B hep gider): A'nın bölgesi hep tam tarandı. B, A yerine 0–42 çekim yaptı; A uçuş sonunda en çok 34 enerji artırdı. B kendi bölgesinde 0–1071 hücre bıraktı.
- Açık sorunlar: (1) Seçilmiş örnektir; yardımın değeri hakkında sonuç değildir. (2) Atlamak A'ya çekim başına yaklaşık 1 enerji kazandırır: şerit tamamen taranmadıkça A yolu yine uçar ve artan enerjisini kullanmaz (temel politika kendi bölgesinde kalır). (3) A atladığı yerin ölçüm değerini görmez, bu yüzden orası için çağrı da yapamaz; ham ölçüm paylaşımı (D-023) kullanıcıya soruldu. (4) Sınırsız çağrı aynı olay için art arda çağrı üretir; hepsine gitmek B'nin bölgesinin çoğunu boş bırakabilir. (5) İlk çağrılan hücre (14, 12) olayın iki hücre dışındadır (gerçek değişim 0,14). Hangi çağrının değdiği ve hedef seçimi T09'dadır. (6) T07'nin açık sorunları sürer; T09'dan önce değişim modelinin düzeltilmesi ayrıca sorulacak.
- Sıradaki görev: T09 — Eşik ve beklenen karar değeri politikaları
- Kullanıcı onayı: Onaylandı (2026-12-29), görsel yenileme isteğiyle; commit + push

## Yol haritası 0.4 revizyonu
- Durum: Tamamlandı, onaylandı (2026-12-29), commit + push; kod, config ve test değişmedi
- Onaylanan parametreler: D-042, D-043, D-044
- Değiştirilen dosyalar: `AgriSwarm_PROJECT_ROADMAP.md`, `README.md`, `pyproject.toml` (açıklama), `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Açık sorunlar: (1) Ortam ve ödül hâlâ 0.3 kurallarıyla çalışır. (2) T07 tablosu T08d'de yeniden ölçülecek. (3) Sınırsız ve bedava çağrı, her çekimi göndererek tam paylaşıma dönebilir (D-043).
- Sıradaki görev: T08b — Ortak çıkarlı ortam

## T08b — Ortak çıkarlı ortam
- Durum: Tamamlandı
- Onaylanan parametreler: D-042, D-043, D-045, D-046
- Değiştirilen dosyalar: `src/agriswarm/env/` (`drone.py`, `belief.py`, `observation.py`, `parallel_env.py`), `src/agriswarm/policies/baselines.py`, `src/agriswarm/visualization.py`, `src/agriswarm/replay.html`, `scripts/demo_help.py`, `configs/*.yaml` (`shared: true`), ilgili testler, `AgriSwarm_PROJECT_ROADMAP.md`, `README.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Çalıştırılan komutlar:
  - `.venv/Scripts/python.exe -m pytest <dosya>` (on iki test dosyası paralel, `OPENBLAS_NUM_THREADS=1`)
  - `.venv/Scripts/python.exe scripts/demo_help.py --config configs/experiment.yaml --seed 44`
- Test sonucu (gerçek): 354 passed (7 yeni). Bölge katmanına, ayrı ödüle ve "çağrı ölçüm değildir" kuralına bağlı eski testler yeni kurala göre değiştirildi.
- Örnek çıktı (experiment, seed 44): A'nın t=255 çağrısı ulaşınca B'nin (14, 12) için olay olasılığı 0,09'dan 0,55'e, stres tahmini 0,14'ten 0,24'e çıkar (gerçek 0,21); B'ye yalnız 9 ölçüm geçer.
- Ölçüm (experiment, seed 44, 46, 47, 49, 50, 53, 54, 55; elle yazılmış senaryo, ortak ödül): "her çağrıya git" ile "hiç gitme" farkı −25 ile +44 arasında, ortalama yaklaşık +4,5 puan; oysa gidilen uçuşlarda 416–1377 hücre taranmadan kaldı. Sekiz tarla sıralama için azdır.
- Ek değişiklik (T08d'den öne alındı): Dönüş artık bütün tarlaya baktığından baseline'lar kendi yarısı bitince öteki yarıya geçer; engellenince yana çekilir.
- Açık sorunlar: (1) Taranmamış yer bugünkü ödülde neredeyse bedavadır; T08c'nin konusu. (2) A, B'nin bıraktığı yere ancak artan enerjisiyle gider (4–9 çekim); kendi rotasını erken bırakıp oraya yönelmesi politika kararıdır (T08d/T09). (3) `plot_flight.py`, `plot_season.py` hâlâ eski bölge dilini kullanır.
- Sıradaki görev: T08c — Takım ödülünün ağırlıkları
- Kullanıcı onayı: Onaylandı (2026-12-29), commit + push

## T08c — Takım ödülünün ağırlıkları
- Durum: Tamamlandı
- Onaylanan parametreler: D-047 (`prior_var = 1,0`), D-048 (`c_u = 0,05`, en fazla 5 kat), D-049 (olay hücresi 60 kat, `λ = 0,01`)
- Değiştirilen dosyalar: `src/agriswarm/env/reward.py`, `src/agriswarm/env/parallel_env.py`, `src/agriswarm/visualization.py`, `src/agriswarm/replay.html`, `configs/*.yaml`, `scripts/compare_baselines.py`, `scripts/show_reward.py`, `scripts/compute_prior.py`, `tests/test_reward.py`, `tests/test_sensor_belief.py`, belgeler
- Çalıştırılan komutlar: `.venv/Scripts/python.exe -m pytest <dosya>` (paralel); `scripts/demo_help.py`, `scripts/show_reward.py`, `scripts/compare_baselines.py`. Yan yol ölçümü geçici betiklerle yapıldı, depoda değildir.
- Test sonucu (gerçek): 357 passed (3 yeni)
- Ölçüm (experiment; ağırlık seçiminde kullanılmamış 8 olaylı + 6 olaysız tarla; ortamın ödülü, tam taramaya göre fark ± standart hata):
  - tek hücre inceleme: olaylı +10,8 ± 12,3, olaysız −4,4 ± 3,8, ağırlıklı +0,6 ± 4,8
  - 5 hücre inceleme: +28,5 ± 43,9, −10,4 ± 6,6, ağırlıklı +2,4 ± 15,1 (olaylı tarlada 1390 hücre taranmadan kalır)
  - her çağrıya gitme: −3,0 ± 9,3, −16,3 ± 11,1, ağırlıklı −11,9 ± 8,0
  - gerçek olayı bilen inceleme (politika olamaz): olaylı +126,8 ± 46,7
  - aynı hücreyi 30 kez inceleme: gerçek olay hücresinde −16,8 ± 6,7; olaysız tarlada −13,8 ± 7,4
  - yeri bekletme (4 uçuşta bir atla, bir tara): 6 tarlanın 6'sında kayıp; ortalama −383 ± 270, tek tarla (110040) ortalamayı sürükler, diğer beşi −56 ile −187 arası
- Açık sorunlar: (1) Her çekimi çağrıyla göndermek bedavadır: uçuş başına 560 çağrıyla iki drone da bütün tarlanın ölçümünü bilir (çağrısız %50). Ödülü değiştirmez, ama Ç4 (tam paylaşım) kolundan farkı siler. (2) 5 hücrelik incelemenin olaylı tarladaki sonucu belirsizdir; eğitimde taranmayan yer izlenmelidir. (3) Örnek küçüktür.
- Sıradaki görev: T08d — Baseline'ların ve replay senaryosunun yenilenmesi
- Kullanıcı onayı: Onaylandı (2026-12-30), commit + push

## T08d — Baseline'ların ve replay senaryosunun yenilenmesi
- Durum: Tamamlandı
- Onaylanan parametreler: Yeni karar yok (D-042'nin uygulanması)
- Değiştirilen dosyalar: `src/agriswarm/policies/baselines.py`, `scripts/demo_help.py`, `tests/test_baselines.py`, `tests/test_visualization.py`, belgeler
- Çalıştırılan komutlar: `.venv/Scripts/python.exe -m pytest <dosya>` (paralel); `scripts/compare_baselines.py --config configs/experiment.yaml --fields 4 --flights 2` ve `--fields 16`; `scripts/demo_help.py --config configs/experiment.yaml --seed 44`
- Test sonucu (gerçek): 358 passed. "A, B'nin taradığını yinelemez" testi bütün tarlayı kapsayan yeni bir testle değiştirildi; gösterim seed'i 3 yerine 12 oldu.
- T07 tablosu, yeni ortam ve ödülle (experiment, seed 100000'den başlayarak, 2 uçuş, uçuş başına ortalama; ödül T07'dekiyle aynı ölçekte değildir):

| Politika | Tarla | Taranan | Karar | Bilgi | Ceza | Ödül | Kaçan / olay | Yanlış alarm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 4 | %10,1 | 58,0 | 45,6 | 315,8 | −234,9 | 7,1 / 13,6 | 7,0 |
| strip | 4 | %100 | 73,5 | 153,1 | 0 | 203,8 | 2,8 / 13,6 | 35,2 |
| variance | 4 | %97,0 | 58,1 | 149,0 | 7,2 | 177,1 | 3,9 / 13,6 | 39,4 |
| random | 16 | %9,7 | 28,1 | 30,0 | 318,3 | −282,9 | 18,8 / 22,1 | 5,0 |
| strip | 16 | %100 | 86,8 | 167,5 | 0 | 231,5 | 9,9 / 22,1 | 34,8 |
| variance | 16 | %97,0 | 83,3 | 163,1 | 7,2 | 216,5 | 10,1 / 22,1 | 36,7 |

- Yardım senaryosu (10 deney tarlası, 7'sinde çağrı çıktı): "her çağrıya git" − "hiç gitme" ortak ödülde −17,6 ± 10,2; çağrı çıkan 7 tarlanın 6'sında kayıp. Taranmayan yer ortalama 324 / 96 hücre. Hiçbir tarlada iki drone aynı çekimi yapmadı.
- Kural seçimi (8 tarla × 2 uçuş, B her çağrıya gider): A bütün tarladan seçince ikinci uçuşta kalan yer 786'dan 556 hücreye indi. "Diğeri ayrılınca en yakın işe geç" kuralı şeride belirgin kazanç sağlamadı, eklenmedi.
- Açık sorunlar: (1) Bütün tarla kuralı iki drone da onu uçurunca çalışır; diğeri şerit uçarsa küçük tarlada 60 hücre boş kalır. (2) Varyans politikası yardımsız uçuşta da 96 hücre bırakır. (3) Örnek küçüktür.
- Sıradaki görev: T09 — Eşik ve beklenen karar değeri politikaları
- Kullanıcı onayı: Onaylandı (2026-12-30), commit + push

## T09 — Eşik ve beklenen karar değeri politikaları
- Durum: Tamamlandı
- Onaylanan parametreler: D-051, D-052, D-053
- Değiştirilen dosyalar: `src/agriswarm/policies/decision.py` (yeni), `scripts/show_answers.py` (yeni), `tests/test_decision.py` (yeni), `src/agriswarm/env/change.py` (`prob_after`), `src/agriswarm/policies/baselines.py`, `tests/test_baselines.py`, belgeler
- Çalıştırılan komutlar: `.venv/Scripts/python.exe -m pytest <dosya>` (paralel); `scripts/show_answers.py --config configs/debug.yaml --fields 60`. Tarla ölçümü geçici betikle yapıldı, depoda değildir.
- Test sonucu (gerçek): 381 passed
- Ölçüm (experiment; ön ölçümde kullanılmamış 12 olaylı + 9 olaysız tarla, tek uçuş; tam taramaya göre ödül farkı ± standart hata):

| Politika | Olaylı | Olaysız | Ağırlıklı | Olaylı tarlada taranmayan | İncelenen / gerçek olay |
|---|---:|---:|---:|---:|---:|
| Sabit eşik | −62,9 ± 33,3 | −27,7 ± 6,4 | −39,4 ± 11,8 | 673 | 57,7 / 13,2 |
| Beklenen değer | +33,7 ± 32,7 | −2,2 ± 5,9 | +9,6 ± 11,5 | 663 | 66,7 / 40,8 |
| Beklenen değer, çağrısız | +36,0 ± 34,7 | −2,2 ± 5,9 | +10,4 ± 12,1 | 663 | 66,6 / 40,7 |

- Çağrılar: 121 çağrının hiçbiri kabul edilmedi (ortanca uzaklık 42 hücre). 21 tarlanın 20'sinde çağrı ödülü değiştirmedi, birinde 27,6 puan düşürdü. Küçük gridde kabul örneği vardır (seed 34).
- Açık sorunlar: (1) Beklenen değer politikasının tam taramadan iyi olduğu bu örnekle gösterilemedi (olaylı 12 tarlanın 5'inde kazandı). (2) İki drone özdeş olduğundan yardım büyük gridde değer üretmiyor; T10'dan önce kullanıcıya sorulur. (3) Komşu hücrelerin riskindeki azalma sayılmaz.
- Sıradaki görev: Yardımın değeri hakkında karar, sonra T10 — Actor/critic ağları
- Kullanıcı onayı: Onaylandı (2026-12-30), commit + push

## T09b — İnceleme sensörü yalnız B'de
- Durum: Tamamlandı
- Onaylanan parametreler: D-054
- Değiştirilen dosyalar: `configs/*.yaml`, `src/agriswarm/env/drone.py`, `src/agriswarm/policies/decision.py`, `scripts/show_answers.py`, `tests/test_drone.py`, `tests/test_decision.py`, `tests/test_observation.py`, `tests/test_parallel_env.py`, belgeler
- Çalıştırılan komutlar: `.venv/Scripts/python.exe -m pytest <dosya>` (paralel); `scripts/show_answers.py --config configs/debug.yaml --fields 60`; `scripts/demo_help.py` ve `scripts/plot_flight.py` (experiment)
- Test sonucu (gerçek): 386 passed. Ayrıca yeni kod, kod öncesi ölçüm betiğiyle 185 uçuşta karşılaştırıldı (ödül, çağrı ve kabul sayısı): fark yok.
- Kod öncesi ölçüm (experiment; kullanılmamış 16 olaylı + 8 olaysız tarla, tek uçuş; ağırlıklı ödül farkı ± standart hata; geçici betik, depoda değildir):

| Kural | Tam taramaya göre | Çağrısız hâle göre |
|---|---:|---:|
| Özdeş drone'lar (T09) | −1,2 ± 20,9 | – |
| Yalnız B inceler, çağrı yok | +18,1 ± 10,4 | – |
| Yalnız B inceler, çağrıyı tartar (seçilen) | +24,8 ± 8,4 | +6,7 ± 5,0 |
| B eski çağrıları da hatırlar | +18,2 ± 10,7 | +0,1 ± 10,0 |
| Yan yol: B her çağrıya gider | −31,1 ± 19,9 | −49,2 ± 20,7 |
| Yan yol: A her çekimde çağırır | +28,0 ± 8,6 | +9,9 ± 5,6 |

- Yardım: 97 çağrının 22'si kabul edildi, 24 uçuşun 5'inde. Yardım görülen 4 olaylı uçuşun üçünde 79–98 puan kazandırdı, birinde 101 puan kaybettirdi.
- Küçük grid (60 olaylı + 30 olaysız): yardımın katkısı −0,2 ± 0,2; T09 kuralı tam taramaya göre −2,6 ± 0,8, yeni kural −1,1 ± 0,4.
- Açık sorunlar: (1) Yardımın ortalamada kazandırdığı kanıtlanmadı. (2) T09'a üstünlük büyük ölçüde tek tarladan gelir (seed 110138: A 106 hücre inceledi, 94 olay hücresinin 72'si taranmadı); olaylı tarlalarda ortanca fark +3. (3) Küçük grid yardımı öğretmeye uygun görünmüyor; T12'de sorulur.
- Sıradaki görev: T10 — Actor/critic ağları
- Kullanıcı onayı: Onaylandı (2026-12-30), commit + push

## T10 — Actor/critic ağları ve model sözleşmesi
- Durum: Tamamlandı
- Onaylanan parametreler: D-055 (MLP, 2 × 128), D-056 (ayrı actor'lar), D-057 (critic'te tam harita)
- Değiştirilen dosyalar: `src/agriswarm/policies/networks.py` (yeni), `tests/test_networks.py` (yeni), `scripts/show_networks.py` (yeni), belgeler
- Çalıştırılan komutlar: `.venv/Scripts/python.exe -m pytest <dosya>` (paralel); `scripts/show_networks.py --config configs/experiment.yaml --seed 110001 --step 100`
- Test sonucu (gerçek): 403 passed (17 yeni)
- Ağlar (experiment): actor 1228 → 128 → 128 → 8, her biri 174.856 parametre; critic 26.457 → 128 → 128 → 1, 3.403.265 parametre.
- Hız (rastgele girdi, 6 iş parçacığı, 1138 kayıtla bir ileri + geri geçiş): actor 17 ms, critic 223 ms.
- Bilgi sınırı testle doğrulandı: gizli harita değişince hiçbir girdi değişmez; B'nin bildirilmemiş ölçümü A'nın girdisini değiştirmez; critic olmadan tam uçuş yapılır.
- Eğitimsiz davranış (seed 110001, tek uçuş): açık eylemlerin olasılığı eşite yakındır; actor'lar tarlanın %13,0'ını taradı (rastgele politika %15,6, şerit %100).
- Açık sorunlar: (1) Ağlar eğitilmedi; hiçbir öğrenme sonucu yoktur. (2) Kalan ödül yüzlerle ölçülür (aynı tarlada beklenen değer kuralıyla 780, 304, −60), eğitimsiz critic'in çıktısı 1'in altındadır; ölçekleme T11'de sorulur. (3) Tek seçenekli adımlar actor'a gradient vermez; T11'de ortalamaya da katılmamalıdır. (4) Critic tarla ölçüsüne bağlıdır; T12'nin grid kararını etkiler.
- Sıradaki görev: T11 — Rollout buffer, GAE ve PPO
- Kullanıcı onayı: Onaylandı (2027-01-02), commit + push

## T11 — Rollout buffer, GAE ve PPO
- Durum: Tamamlandı
- Onaylanan parametreler: D-058 (`gamma`, `lambda`), D-059 (tam uçuşlar), D-060 (critic hedefinin ölçeği), D-061 (PPO ayarları)
- Değiştirilen dosyalar: `src/agriswarm/policies/ppo.py`, `src/agriswarm/policies/rollout.py`, `tests/test_ppo.py`, `tests/test_rollout.py`, `scripts/show_ppo.py` (yeni); `configs/*.yaml` (`ppo`), belgeler
- Çalıştırılan komutlar: `.venv/Scripts/python.exe -m pytest <dosya>` (paralel); `scripts/show_ppo.py --config configs/debug.yaml`
- Test sonucu (gerçek): 437 passed (34 yeni)
- Yapay örnekte (tek gözlem, üç eylem, biri ödüllü) ödüllü eylemin olasılığı 15 güncellemede 1/3'ten 0,8'in üstüne çıktı. Tarlada öğrenme ölçülmedi.
- Ölçüm: debug'da 16 uçuş (858 adım) 6,2 sn, güncelleme 0,7 sn. Deneyde bir uçuş 18,7 sn (testlerle aynı anda); 8 uçuşluk güncelleme 13,6 sn (aynı uçuşun 8 kopyasıyla), critic girdisi uçuş başına 120 MB.
- Seçenekli adımların payı (eğitimsiz ağlar, debug 16 uçuş): A %89, B %68.
- Açık sorunlar: (1) Ağlar hâlâ eğitilmedi. (2) Uçuş başında, ölçüm yokken tarlalar critic'e de aynı görünür; ilk adımların avantajı gürültülüdür. (3) A'nın otomatik çağrı kuralı eğitim için seçilmedi; T12'de sorulur. (4) Kayıt `reward.shared: true` ister; genel toplamlı kontrol bu kodla eğitilemez.
- Sıradaki görev: T12 — Training loop ve ilk smoke run
- Kullanıcı onayı: Onaylandı (2027-01-02), commit + push
