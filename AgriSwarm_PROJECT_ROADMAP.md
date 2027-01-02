# AgriSwarm — Iteratif Araştırma ve Geliştirme Roadmap'i

> **Proje:** Adaptive Crop Health Monitoring with Cooperative Multi-Agent PPO  
> **Sürüm:** 0.5 — araştırma taslağı (değişiklikler ve açık varsayımlar: §11)  
> **Amaç:** Bataryaları birlikte tarlayı ancak bir kez taramaya yeten iki multispektral drone'un, geçmişe göre şaşırtıcı bir gözlemde takımın tarama planını hangi bilgi için bozacağını (ayrıntılı inceleme, çağrı, çağrıya cevap, taranmamış yere yönelme) belirsizlik altında modellemek.  
> **Yaklaşım:** Tam ortak çıkarlı stokastik oyun (kısmi gözlemli takım problemi), CTDE, ortak ödül ve merkezi critic içeren MAPPO. Genel toplamlı ödül yalnız kontrol seçeneğidir.  
> **Hedef çıktı:** Tekrarlanabilir bir MARL deneyi, görsel simülasyon, GitHub araştırma deposu ve LinkedIn'de anlatılabilir sonuçlar.

Bu dosya hem araştırma planı hem de bir kodlama ajanı için çalışma talimatnamesidir. Aşağıdaki taslak değerler kesinleşmiş parametreler değildir; kullanıcıyla iteratif biçimde kararlaştırılır.

---

## 0. Kodlama ajanının çalışma protokolü

**Bu roadmap'i bir kerede tamamlamaya çalışma.** Her oturumda yalnızca sıradaki küçük görevi ele al.

1. İlk olarak mevcut depo dosyalarını, Git durumunu, Python sürümünü ve CPU/GPU imkânını incele. Mevcut projeyi sıfırlama; kullanıcı değişikliklerini koru.
2. `ROADMAP.md` (veya bu dosya), `docs/DECISIONS.md` ve `docs/PROGRESS.md` dosyalarını oku. İkisi yoksa ilk görevde oluştur.
3. İlk tamamlanmamış görevi seç. Kodlamadan önce görevin amacını, değişecek dosyaları ve **yalnızca o görevi etkileyen 1–3 kararı** açıkla. Her soru için önerilen bir seçenek ve gerekçe ver. Kullanıcı cevap verene kadar bekle.
4. Onaydan sonra sadece bu görev için gerekli en küçük çalışan kodu yaz. İlerideki görevleri önden uygulama. Gereksiz framework, sınıf ve bağımlılık ekleme.
5. Testleri çalıştır. Hataları gizleme; başarısız testi de raporla. Uzun eğitim başlatmadan, bağımlılıkları büyük ölçüde değiştirmeden veya uzaktaki repoya içerik göndermeden önce onay al.
6. Kullanıcıya kısa bir teknik değerlendirme sun: değişiklik, algoritmik gerekçe, kodun kritik parçaları, çalıştırma komutu, gerçek çıktı/test sonucu ve varsa sınırlama.
7. Kararları `docs/DECISIONS.md` dosyasına; ilerlemeyi, test sonuçlarını ve sıradaki işi `docs/PROGRESS.md` dosyasına kaydet. Yalnızca tamamlanmış görevi işaretle. Kullanıcı inceleyip **devam** demeden sonraki göreve geçme.
8. Kullanıcı yeni bir mimari tercih belirlerse etkilenen görevleri güncelle, gerekçeyi kaydet ve eski sonuçların geçerliliğini kontrol et.

**Her iterasyonun teslim formatı:**

    Görev: [ID ve kısa başlık]
    Karar soruları: [1–3 soru; öneri + alternatif + etkisi]
    Değişiklik: [onay sonrası]
    Kod incelemesi: [kritik fonksiyonlar, giriş/çıkış, neden böyle]
    Çalıştırma: [gerçek terminal komutu]
    Doğrulama: [çalışan testler, örnek çıktı ve sınırlamalar]
    Durum: [tamamlandı / bloke / onay bekliyor]
    Sıradaki görev: [ID — kullanıcı onayı bekleniyor]

**Önemli:** Bir parametreyi sormadan kesinleştirme. Onaylanmış tasarım tercihlerini tekrar sorma. Geçici varsayım gerekirse açıkça etiketle ve kayıt altına al. Kullanıcıya eğitim sonuçları, yakınsama, ödül artışı veya keşif başarısı konusunda doğrulanmamış iddialar sunma.

### İlk başlatma komutu / prompt

Bu dosyayı yeni veya mevcut Git deposunun kök dizinine koy. Terminalde kullanacağın kodlama ajanına uygun komutu çalıştırdıktan sonra aşağıdaki talimatı ver:

```text
AgriSwarm_PROJECT_ROADMAP.md dosyasını baştan sona oku.
Bunu projenin iteratif geliştirme sözleşmesi olarak uygula.
Mevcut dosyaları ve ortamı incele; planı kullanıcıyla birlikte yürüt.
İlk tamamlanmamış görevden başla (yeni depoda T00).
Kod yazmadan önce sadece o görev için karar sorularını sor ve cevabımı bekle.
Sonrasında bir görevi gerçekleştir, test et, kodu bana açıklayarak dur.
Benden açık onay gelmedikçe sonraki göreve geçme.
```

---

## 1. Araştırma problemi ve sınırlar

İki drone aynı tarlayı tarar. Bölge sahipliği yoktur; sol ve sağ yarı yalnız **başlangıç yönünü** belirler ve iki drone her yeri tarayabilir. Bataryaları birlikte tarlayı **ancak bir kez** Survey ile taramaya ve üsse dönmeye yeter. İncelemeye veya yardıma giden her birim enerji, o uçuşta taranmadan kalan yerdir; bu yerler sonraki uçuşta önceliklidir (T03b). Bir drone diğerinin bıraktığı yere gidebilir, fakat bu toplam açığı kapatmaz, yalnız nerede kalacağını seçer.

Drone'lar gerçek bitki sağlığını bilmez. Önceki uçuşların kayıtlı ölçümlerinden bugün için bir beklenti kurar, uçuş sırasında ölçtükçe bir **belief map** (tahmin ve belirsizlik haritası) günceller. Beklentiden sapan bir gözlem ayrıntılı incelemeyi değerli kılabilir. İnceleme sensörünü yalnız B taşır (D-054): A şüpheli yer için B'yi çağırır; B kendi bulduğunu yerinde inceler. Diğer drone çağrıya cevap vermek zorunda değildir; karar, takım için neyin daha değerli olduğudur.

**Ana araştırma sorusu:** Hangi bilgi, takımın tarama planını bozmaya değer? Şaşırtıcı bir gözlem hangi koşullarda çağrı göndermeyi, diğer drone'un taramasını erteleyip gelmesini ve ilk drone'un onun bıraktığı taraftaki yerlere yönelmesini değerli kılar? Taranmamış yerin bedeli ile olayı kesinleştirmenin değeri bu kararları nasıl değiştirir?

**Neden ortak çıkarlı oyun?** İki drone tek bir işletmenin filosudur ve aynı tarlaya aynı amaçla bakar; bölgesel çıkar çatışması bizim eklediğimiz bir varsayımdı (D-042). Karar yine de önemsiz değildir: her drone yalnız kendi ölçümlerini ve ulaşan mesajları bilir, ortak ödülü en çok artıran davranışı eksik bilgiyle bulmak zorundadır.

**Politikaya önceden kodlanmayacaklar:** birlikte hareket etme, çağrıya uyma, sabit bir önem eşiği. Bunları içeren kurallar yalnızca açıkça etiketli karşılaştırma politikalarında bulunur (T09, Ç2).

**Ayrı ayrı sınanacak üç bileşen:** (1) geçmiş veriye dayalı tahmin, (2) uçuşta güncelleme ve mekânsal aktarım, (3) yardım kararı.

**Hipotezler — kanıtlanacak sonuç değil** (kimlikler korunmuştur, 0.1 ile eşleşme §11'de):

- H1 — CTDE kullanımı, eşdeğer bağımsız öğrenme (IPPO) yaklaşımına göre çağrı/cevap koordinasyonunu iyileştirebilir.
- H2 (0.4'te değişti) — Taranmamış yer cezası ile olayı kesinleştirme değerinin oranı değiştikçe çağrı, cevap ve inceleme sıklığı değişebilir. Etkinin mesafeye ve kalan bataryaya bağlı olması beklenir.
- H3 — Bataryanın uyarlanabilir Survey/Inspection seçimiyle harcanması, aynı bataryayla sabit moda kıyasla ortak hata maliyetini azaltabilir.
- H4 (yeni) — Geçmişe dayalı beklenti ve uçuş içi mekânsal aktarım, yeni kötüleşmenin kaçırılmasını ayrı ayrı azaltabilir. Birlikte kullanıldıklarında etkileri toplanır olmak zorunda değildir.
- H5 (0.4'te değişti) — Çağrılara seçici cevap, hiç cevap vermemekten ve her çağrıya gitmekten daha yüksek takım faydası `W` sağlayabilir. Ölçüm taşıyan çağrı, bütün ölçümlerin paylaşılmasına yakın başarıyı daha az iletişimle verebilir.

**MVP kapsamı:** 2D ayrık grid, tam iki drone, sentetik stres indeksi, basit sensör modeli, ayrık hareket/ölçüm eylemleri, sınırlı süre ve batarya, yerel gözlem, sınırlı mesaj, ortak ödül. Aynı parselin gizli durumu **tarihler arasında ilişkili değişir**, tek bir uçuş boyunca sabittir. Geçmiş gözlemler önceden üretilir; yalnızca bugünkü uçuşun kararları öğrenilir.

**MVP dışı:** Gerçek drone kontrolü, fiziksel uçuş doğrulaması, gerçek hastalık teşhisi, gerçek kamera kalibrasyonu, sürekli kontrol, gerçek zamanlı telemetri, 3D uçuş motoru, **birden çok uçuş gününü kapsayan politika öğrenimi, günler arası karşılıklılık (bugünkü yardımın yarın karşılık bulması), biyolojik hastalık/gelişim süreci modeli** ve ajanlar arasında görev devri. Basit istatistiksel geçmiş senaryosu (T02b) kapsam içidir ve biyolojik süreç modeli olduğu iddia edilmez. Kapsam dışı maddeler MVP sonuçları değerlendirilmeden eklenmez.

---

## 2. Teknik tasarım — kararlar ve öneriler

Durum sütunu: **Onaylı** = karar günlüğünde ve uygulanmış; **Kısmen** = yığın/tercih onaylı, ayrıntı açık; **Öneri** = kullanıcı onayı bekliyor.

| Alan | Değer / önerilen başlangıç | Durum | Görev |
|---|---|---|---|
| İsim | AgriSwarm | Onaylı (D-003) | T00 |
| Dil / ML | Python + NumPy + PyTorch (CPU) | Onaylı (D-001, D-002) | T00 |
| Ortam arayüzü | PettingZoo Parallel API; ortak bitiş; uçuş eylemi + çağrı | Onaylı (D-001, D-026–D-028) | T05 |
| Harita | 80 × 60 hücre, 10 m/hücre, 48 ha; debug 16 × 12 | Onaylı (D-004) | T01 |
| Sağlık durumu | Normalize sentetik stres; 0 sağlıklı, 1 maksimum | Onaylı | T01 |
| Stres deseni | Eliptik, çarpıtılmış (warp) ve dokulu yamalar | Onaylı (D-007; D-005'in yerine) | T01 |
| Bölge | Sahiplik yok; sol/sağ yalnız başlangıç yönü | Onaylı (D-042; D-006'nın yerine) | T08b |
| Kamera | Survey geniş/kaba, Inspection dar/hassas; hücre başına ayrı ölçüm | Onaylı (D-008, D-009) | T02a |
| Geçmiş | Ayrı senaryo katmanı; tarih `d`, uçuş içi adım `t` | Onaylı (D-011–D-013) | T02b |
| Sürpriz ve mekânsal aktarım | Güncelleme öncesi işaretli `z`; seyrek olay karışımı; değişimde sınırlı komşuluk | Onaylı (D-014–D-016) | T02c |
| Uçuş | Ayrık hareket + ölçüm; eşzamanlı karar; bir episode = bir uçuş | Onaylı (D-017, D-018, D-020) | T03a |
| Enerji / zaman | Batarya = temel uçuş; yalnız dönüş zorunlu; Inspection 2 adım / 3 enerji | Onaylı (D-018) | T03a |
| Sensör dağılımı | Survey iki drone'da, Inspection yalnız B'de; özdeş drone'lar kontrol ayarıdır | Onaylı (D-054) | T09b |
| Çakışma | Çalışma irtifasında aynı hücre yasak; dönüş ayrı irtifada | Onaylı (D-019) | T03a |
| Uçuş zinciri | Sonu olmayan dizi; rota eksiğin en yoğun olduğu yerden başlar, yönünü seçer | Onaylı (D-020–D-022, D-037) | T03b |
| Bilgi | Yerel belief; konum, durum ve "taradım" yayını; süreli çağrı onu tetikleyen çekimin ölçümünü taşır | Onaylı (D-023–D-025, D-043, D-045, D-046) | T04/T08b |
| Olay tanımı | `\|s_d − s_(d−1)\| > 0,2`, iki yönde; etiket ödülde ve değerlendirmede, aktör görmez | Onaylı (D-029, D-030, D-032) | T06 |
| Ödül | Tam ortak: gerçek hata maliyetindeki azalma + belirsizlik azalması (gerçek olay hücrelerinde daha ağır) − taranmamış hücre cezası − enerji | Onaylı (D-044, D-048, D-049) | T08c |
| Eylem kısıtları | Erken dönüş, isteğe bağlı bekleme ve taranmış yere tekrar Survey kapalı | Onaylı (D-034–D-036); dönüş koşulu bütün tarlaya genişler (D-042) | T06/T07/T08b |
| Öğrenme | Ayrı actor, merkezi critic ve tek ortak getiri ile PPO (MAPPO) | Onaylı: ağlar D-055–D-057, PPO ayarları D-058–D-061 | T10/T11 |
| Görselleştirme | Kayıttan oynayan tek HTML replay; gizli bilgi ayrı ve başta kapalı panelde; dashboard sonra | Onaylı (D-039–D-041); dashboard açık | T08/T16 |

Bir değer onaylandığında `configs/` içindeki yapılandırmaya ve karar günlüğüne yazılır. Testlerde küçük grid ve kısa görev; araştırma çalıştırmalarında ayrı konfigürasyon kullanılır. Gerçek uçuş menzili ya da tarama hassasiyeti iddiası yoktur.

**Hesap bütçesi:** Hedef makine CPU'dur (i5-1235U, 12 iş parçacığı, 7,7 GB RAM, CUDA yok). Kabaca bir ölçek: 3 × 3 ayak izi, her adımda 1 hücre hareket ve yatay şeritlerle 40 × 60'lık bir bölge üs geçişleri hariç yaklaşık 797 hareket adımı ister; debug bölgesi (8 × 12) yaklaşık 29. Bu sayılar T03'ün zaman modeline ve T14'ün eğitim bütçesine girdidir, karar değildir.

### Notasyon

| Simge | Anlam |
|---|---|
| `d`, `t` | uçuş tarihi; uçuş içi karar adımı |
| `s_d` | `d` tarihindeki gizli stres haritası (uçuş içinde sabit) |
| `m`, `V` | `d−1` durumunun yalnız geçmişten hesaplanan hücre tahmini ve varyansı |
| `μ0`, `P0` | uçuş başında **dondurulan** günlük beklenti ve varyansı |
| `μ`, `P` | bugünkü ölçümlerle güncellenen tahmin ve kovaryans/varyans |
| `w = s_d − s_(d−1)` | iki tarih arasındaki değişim |
| `H`, `R` | ölçümün gördüğü alan; sensör gürültü varyansı |
| `p` | modelin `\|w\| > δ` olasılık tahmini (D-032) |

### State, observation, action ayrımı

- **Gizli gerçeklik (simülatör):** Bütün tarihlerin stres haritaları, küme parametreleri ve merkezleri, senaryo türü, olay etiketi. Yalnızca veri üretimi ve ayrı değerlendirme erişir.
- **İzinli geçmiş:** `d` öncesindeki ölçümler ve o anda bilinen bağlam (tarih aralığı gibi). Eksik ölçüm eksik olarak görünür.
- **Belief map:** Hücre başına tahmin, varyans, son ölçüm zamanı, ölçüm sayısı ve bugünkü doğrudan kapsama maskesi ayrı alanlardır. Geçmişten veya komşudan gelen bilgi kapsama maskesini ve ölçüm sayısını değiştirmez.
- **Local observation oᵢ:** Drone'un kendi konumu, bataryası, tarlada kalan (bildiği kadarıyla) taranmamış yer, yerel belief'i ve kendisine **ulaşmış** mesajlar. Gizli harita, gelecekteki ölçümler, diğer drone'un özel bilgisi, önceki ödül ve merkezi değerlendirme haritası actor'a verilmez.
- **Merkezi değerlendirici:** İki drone'un bugünkü tekil ölçümleri ile izinli geçmişin birleşiminden oluşan ortak tahmin haritası. Eğitim ödülü bu haritanın alarmlarıyla hesaplanır, aktörlere açılmaz.
- **Centralized training state s:** İki etmenin gözlemleri, izinli birleşik belief ve görev durumu. İlk sürümde critic'e de gerçek stres haritası verilmez; privileged-critic ayrı ablasyondur. Execution'da critic kullanılmaz.
- **Action mask:** Sınırlar, batarya ve dönüşle hesaplanır; çakışma adım içinde çözülür, maskeye girmez. Maske gizli gerçekliği veya diğer ajanın özel bilgisini kullanmaz ve sızdırmaz.

### Takım ödülü (0.4, D-044)

```math
r(t) = \Delta C_{hata}(t) + \Delta U_w(t) - \lambda\,(E_A + E_B)(t), \qquad r(T) \mathrel{-}= c_u \sum_{h\ taranmamis} f(\text{atlanan uçuş sayısı}_h)
```

- `ΔC_hata`: ortak haritanın alarmlarının gerçek hata maliyetindeki azalma (D-030, D-032). Değişmedi.
- `ΔU_w`: belirsizlik azalması; **gerçek** olay hücrelerinde daha yüksek ağırlıkla. Hücrenin yalnız ilk Survey'i ve Inspection'ları sayılır (D-036). Toplamı başlangıç belirsizliğiyle sınırlıdır. Ağırlık modelin olay olasılığına bağlanmaz: öyle olsaydı drone olasılığı yükselterek puan toplayabilirdi.
- Taranmamış hücre cezası uçuş sonunda bir kez kesilir; `f` atlanan uçuş sayısıyla artar. Ceza her uçuşta yinelendiği için yeri bilerek bekletmek kazandırmaz (T08c'de altı tarlanın altısında kaybettirdi).
- Inspection'a, çağrıya veya cevaba sabit puan verilmez.
- Ağırlıklar: `c_u = 0,05`, `f = min(atlanan uçuş, 5)`, olay hücresi 60 kat, `λ = 0,01` (D-048, D-049). Ödül gizli gerçeği kullanmayı sürdürür; actor, maske ve critic görmez.

### Eski genel toplamlı ödül (0.3; yalnız kontrol)

Bu bölüm ve aşağıdaki "B'nin yardım kararı" bölge sahipliğine dayanır. 0.4'te ana ödül değildir; kontrol seçeneği ve T06 testlerinin tanımı olarak korunur.


Olay tanımı ortaktır ve sabittir: `|w| > δ` (kötüleşme veya olağan dışı iyileşme, D-032), `δ = 0,2`, `C_FN = 10`, `C_FP = 1` (D-029). Gerçek etiketi yalnız ödül hesabı ve dış değerlendirme kullanır (D-030); aktör, maske ve critic girdisi görmez. Model kendi `p` tahminini üretir; `z` değeri doğruluk etiketi yapılmaz. Kalıcı yüksek stres (`s_(d−1)` zaten yüksek) ayrı raporlanır.

```math
L(p) = \min(C_{FN}\, p,\; C_{FP}\,(1-p))
```

```math
r_i(t) = \alpha\, G(t) + \beta\, G_i(t) - \lambda\, E_i(t)
```

- `G`: ortak tahmin haritasının verdiği alarmların **gerçek** hata maliyetindeki önce − sonra farkı (D-030): kaçırılan olay hücresi `C_FN`, yanlış alarm `C_FP`. Buna `0,1 ×` belirsizlik azalması (varyansın başlangıca oranı) eklenir (D-033); yalnız hücrenin ilk Survey'i ve Inspection'lar sayılır (D-036); olay çıkmayan yerde de tarama değerlidir. Alarm, `L(p)`'yi en küçük yapan karardır (`p > C_FP / (C_FN + C_FP)`). `G_i`: aynı farkın `i`'nin bölgesindeki kısmı, katkıyı hangi drone yaparsa yapsın. `E_i`: kendi hareket, ölçüm, bekleme ve mod değiştirme maliyeti.
- `G = G_A + G_B` olduğundan bir hücredeki kazanç bölge sahibi için `α + β`, diğeri için `α` ile ağırlıklanır. Bu kasıtlı bir teşvik tasarımıdır, bilginin iki kez üretilmesi değildir. `G` ile `G_i` aynı birimde tutulur, ayrı ayrı normalize edilmez.
- Aynı adımdaki iki drone'un ölçümleri önce birleştirilir, ortak kazanç **bir kez** hesaplanır.
- Beklenen kazanç negatif olmaz, fakat **gerçekleşen** fark negatif olabilir (ölçüm belirsizliği artıran yönde sonuçlanabilir). Tek yönlü kırpma yapılmaz.
- İleti göndermek, çağrı kabul etmek, sınır geçmek ve bir anomaliyi tekrar görmek için otomatik bonus yoktur.
- Güvenli dönüş cezaya bırakılmaz, sert kısıttır (T03a). Erken dönüş kapalıdır (D-034). Tam tarama zorunlu değildir: batarya yardıma harcanabilir; eksik bırakmanın bedeli bakılmayan hücrelerde kalan karar riskidir.
- Her bileşen ayrı loglanır; ağırlıklar kullanıcı onayından sonra config'e yazılır.

**Model riski kontrolü (0.2 ödülü):** `G` yerine `L(p)` toplamındaki azalma. Gizli etiketi kullanmaz; ancak anomali bulmak modelin riskini yükselttiğinden en çok sakin uçuşu ödüllendirir (D-030).

**Kontrol ödülü (eski 0.1 ödülü):** `G` yerine normalize belirsizlik azalması. Kontrol olarak kalır, çünkü sabit gürültülü doğrusal Gauss güncellemesinde varyans kazancı ölçülen **değere** bağlı değildir. Aynı başlangıç varyansı ve aynı geometri, sıradan ve endişe verici ölçümde aynı ödülü verir.

**Tam ortak kontrol:** İki drone da aynı tek ödülü alır: `G − λ (E_A + E_B)`. Yalnızca `α` değerini büyütmek, bireysel enerji maliyeti varken tam iş birlikçi oyun yaratmaz.

**Takım ölçütü (ödülden ayrı):** `W` = önlenen **gerçek** hata maliyeti − enerji birim maliyeti × (E_A + E_B). Gerçek etiketle, yalnız değerlendirmede hesaplanır.

### B'nin yardım kararı

Yardım planı, B'nin kendi **en iyi uygulanabilir alternatifiyle** karşılaştırılır:

```math
\Delta U_B = \alpha\,\Delta G + \beta\,\Delta G_B - \lambda\,\Delta E_B
```

Δ, "yardım planı − en iyi alternatif plan" farkıdır. Fırsat kaybı bu farkın içindedir, ayrıca bir kez daha düşülmez. T06'da elle doğrulanacak üç örnek (α = β = 0,5; λ = 1; enerji birim maliyeti 1; ΔE_A = 0; gerçek ve tahmini risk farkı bu örnekte eşit varsayılır; ΔG = ΔG_A + ΔG_B):

| Senaryo | ΔG_A | ΔG_B | ΔE_B | ΔU_A | ΔU_B | ΔW | Yorum |
|---|---:|---:|---:|---:|---:|---:|---|
| S1 | +8 | −1 | 1 | +7,5 | +2 | +6 | Yardım hem B'ye hem takıma yarar |
| S2 | +6 | −3 | 1 | +4,5 | −1 | +2 | Takıma yarar, B kaybeder |
| S3 | +2 | −3 | 1 | +0,5 | −3 | −2 | B'ye ve takıma zarar verir |

S2 ve S3'te ΔU_A ile ΔU_B ters işaretlidir; bireysel tercih ayrışması ayrıca raporlanır. S3, A'nın istediği bir yardımın takım için kötü olabileceğini gösterir.

### Algoritma notu

Orijinal MAPPO, iş birlikçi çok etmenli deneylerdeki PPO yaklaşımını inceler; ortak ödüllü ana problem bu çerçeveye doğrudan uyar. Her actor yalnız kendi gözlemini kullanır ve aynı ortak getiriden hesaplanan avantajla PPO clipped objective üzerinden güncellenir. Merkezi critic ortak iskonto edilmiş getiriyi tahmin eder ve uçuşta kullanılmaz. Optimum iddia edilmez. Ayrı getirili genel toplamlı varyant yalnız kontroldür.

---

## 3. Depo iskeleti (aşamalı olarak oluşturulacak)

```text
agriswarm/
├── AgriSwarm_PROJECT_ROADMAP.md
├── README.md
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── debug.yaml
│   └── experiment.yaml
├── src/agriswarm/
│   ├── env/
│   │   ├── field.py          # sentetik gizli sağlık haritası
│   │   ├── scenario.py       # tarihler arası gizli durum ve geçmiş (T02b)
│   │   ├── sensor.py         # ölçüm ve gözlem kaydı (T02a)
│   │   ├── belief.py         # bağımsız hücreli tahmin ve ölçüm kaydı (T02a)
│   │   ├── forecast.py       # geçmişten başlangıç tahmini (T02b)
│   │   ├── change.py         # sürpriz, olay karışımı, mekânsal aktarım (T02c)
│   │   ├── drone.py          # hareket, batarya, çakışma, dönüş (T03a)
│   │   ├── observation.py   # actor/critic bilgi ayrımı, mesajlar
│   │   ├── reward.py         # karar riski, bileşenler ve teşvik
│   │   └── environment.py   # multi-agent API
│   ├── policies/
│   │   ├── baselines.py
│   │   ├── networks.py
│   │   ├── rollout.py
│   │   └── ppo.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualization.py
├── tests/
├── docs/
│   ├── DECISIONS.md
│   ├── PROGRESS.md
│   └── EXPERIMENTS.md
├── outputs/                 # log, checkpoint, plot (git-ignore)
└── demos/                   # küçük, onaylanmış görseller
```

Bu başlangıç için önerilen modüler yapıdır. Her görevin gerektirdiği dosyaları sırası geldiğinde oluştur; boş yere tüm iskeleti doldurma. Terminal komutları ancak ilgili CLI uygulandıktan ve doğrulandıktan sonra kullanılabilir.

---

## 4. Küçük görevler ve onay kapıları

### Faz I — Ortamı kur (Önce algoritma değil, doğru oyun)

#### [x] T00 — Ortam kontrolü ve proje sözleşmesi
- **Sor:** Python/venv tercihi ve donanım durumu? Proje adı AgriSwarm olarak kalsın mı? Kütüphane tercihi PettingZoo/PyTorch uygun mu?
- **Kod:** Mevcut dizini incele; gerekli minimum paket ve yapılandırmayı, README başlangıcını, karar/ilerleme günlüklerini hazırla.
- **Doğrula:** Temiz import ve test çalıştırma; Git durumu; dosya yolları. Paket yüklemeye izin gerekip gerekmediğini açıkla.
- **İnceleme:** Kullanıcıya proje yapısını göster, faz I onayı al.
- **Durum:** Onaylandı (D-001, D-002, D-003).

#### [x] T01 — Sentetik tarla ve gerçek sağlık haritası
- **Sor:** Grid ölçüsü ve hücre boyutu? Stres bölgesi sayısı/şiddeti? İki sorumluluk bölgesi nasıl ayrılmalı?
- **Kod:** Seed kontrollü mekânsal stres kümeleri ve bölge maskesi üret; debug ve deney config'ine ayır.
- **Doğrula:** Aynı seed aynı haritayı, farklı seed farklı haritaları üretsin; değer aralığı ve etmen bölgesi maskeleri geçerli olsun.
- **İnceleme:** Örnek PNG/terminal çıktısı; ilk bitki sağlık haritasının mantığını anlat.
- **Durum:** Onaylandı (D-004, D-006, D-007). Sonraki görevler bu üreticinin aynı seed çıktısını değiştirmez.

#### [x] T02 — Ölçüm, geçmiş beklentisi ve sürpriz (ana görev)

T02 üç alt göreve ayrılmıştır. Her biri ayrı sorulur, uygulanır, incelenir ve onaylanır; ana görev ancak üçü de onaylanınca tamamlanır. Üçü de onaylandı.

##### [x] T02a — Bugünkü ölçüm ve temel belief
- **Sor (en çok üç karar):**
  1. *Ölçüm modeli.* Öneri: tek sentetik stres indeksi; ayak izindeki **her hücre ayrı** ve bağımsız gürültüyle ölçülür, gözlem [0, 1]'e kırpılmaz. Alternatif: ayak izi ortalamasını veren tek ölçüm. İkisi karıştırılmaz; bir ortalama, birçok bağımsız gözlem gibi işlenmez. Kırpma, Gauss gürültü varsayımını uçlarda bozar.
  2. *Mod farkı.* Öneri: Survey 3 × 3 hücre, σ = 0,15; Inspection 1 × 1 hücre, σ = 0,05. Bu değerlerde ayak izi başına toplam hassasiyet eşittir (9/0,15² = 1/0,05² = 400), dolayısıyla modlardan biri ham hassasiyetle baştan kazanmaz. Alternatif: Survey 5 × 5 (deney rotası yaklaşık 475 adıma iner, debug bölgesine tam bölünmez). Alt irtifanın doğruluk ve maliyet farkı simülasyon varsayımıdır.
  3. *Geçmişsiz başlangıç.* Öneri: bütün hücrelerde aynı ortalama ve varyans; eğitim/değerlendirme dışında ayrılmış bir seed kümesinden bir kez hesaplanıp config'e yazılır. Alternatif: elle seçilmiş geniş öncül.
- **Kod (en az):** Üç ayrı sorumluluk: sensör (gizli haritadan ölçüm), gözlem kaydı (ölçüm kimliği, `d`, `t`, drone, mod, hücre, değer, R), belief güncellemesi (yalnız kayıttan). Bağımsız hücrelerde ters varyans ağırlıklı güncelleme: `P⁺ = 1/(1/P + 1/R)`, `μ⁺ = P⁺(μ/P + y/R)`. Tahmin, varyans, son ölçüm zamanı, ölçüm sayısı ve bugünkü doğrudan kapsama maskesi ayrı tutulur. Gürültü, çekim sırasından değil ölçüm kimliğinden türetilir (T14'teki eşleştirilmiş kollar buna dayanır).
- **Doğrula:** Aynı seed ile aynı sonuç; iki modda ayak izi (kenar dahil) ve ampirik gürültü; elle doğrulanabilir posterior (μ = 0,2, P = 0,04, R = 0,04, y = 0,6 → μ⁺ = 0,4, P⁺ = 0,02; bağımsız ikinci y = 0,6 → μ ≈ 0,467, P ≈ 0,0133); bağımsız tekrarlarda azalan varyans kazancı (0,02 → 0,0067); aynı ölçüm kimliği tekrarında sıfır ek bilgi; belief güncellemesi gizli haritaya erişmez.
- **İnceleme (somut çıktı):** Aynı hücrede iki modun ölçüm örnekleri; gizli harita, tahmin, varyans ve kapsama maskesinin yan yana PNG'si. Fiziksel kalibrasyon olmadığı belirtilir.
- **Durum:** Onaylandı (D-008, D-009, D-010).

##### [x] T02b — Önceki uçuşlardan bugünün tahmini
- **Sor (en çok üç karar):**
  1. *Geçmiş uzunluğu.* Öneri: 3 geçmiş uçuş + bugün, 7 gün aralık; eksik hücreler önceki uçuşun ulaşmadığı rota parçasından doğar. Alternatif: tek geçmiş uçuş.
  2. *Senaryo karışımı.* Öneri: kalıcı yüksek stres, olağan gelişim eğilimi, yeni yerel kötüleşme ve iyileşme; eşit katsayılar (0,25) config'de, senaryo türü gizli. Ölçüm paraziti yoktur. Alternatif: önce yalnız kalıcı + yeni kötüleşme.
  3. *Başlangıç tahmini.* Öneri: zaman aralığına göre belirsizliği artan filtre, `μ0 = m`, `P0 = V + q·Δd`. Son gözlem yöntemi karşılaştırma olarak kalır. Alternatif: eğilim terimli filtre.
- **Kod (en az):** `generate_field` değiştirilmeden, onu kalıcı taban olarak kullanan ayrı senaryo katmanı. Yeni bileşenler ayrı türetilmiş seed kullanır; tek günlü T01 çıktıları aynı kalır. Tarihler ilişkilidir: her tarih bağımsız tarla olarak çekilmez ve bugünün doğru haritası gürültülenip geçmiş gibi verilmez. Geçmiş, T02a sensörüyle o tarihin gizli haritasından üretilip kaydedilir. İlk karşılaştırmada bütün politikalar aynı kayıtlı geçmişten başlar.
- **Doğrula:** Gelecekteki veriyi (bugün dahil) değiştirmek `μ0` ve `P0`'ı değiştirmez; aynı bugünkü değer farklı geçmişte farklı sapma verir; eksik geçmişte geniş belirsizliğe dönülür; önceki günlerin gözlemi bugünkü kapsama maskesini açmaz; T01 testleri ve aynı seed çıktıları değişmez; gizli etiket, küme parametresi, merkez ve gelecek ölçümler hiçbir gözlem kanalında yoktur; eğitim/test bölünmesi parsel kimliğiyle yapılır, aynı parselin örtüşen tarih pencereleri paylaşılmaz.
- **İnceleme (somut çıktı):** Her senaryo türünden bir parselde tarih şeridi: gizli haritalar (debug), geçmiş ölçümler, `μ0`, `√P0` ve bugünkü gerçek değişim.
- **Durum:** Onaylandı (D-011, D-012, D-013).

##### [x] T02c — Şaşırtıcı ölçüm ve henüz görülmeyen komşular
- **Sor (en çok üç karar):**
  1. *Sürpriz ölçüsü.* Öneri: güncellemeden **önce** hesaplanan işaretli standart yenilik. Karar hedefi kötüleşme (pozitif yön); mutlak sapma ayrı bir hedeftir. Alternatif: mutlak sapma.
  2. *Mekânsal model.* Öneri: değişim alanı `w` üzerinde, hücre başına en yakın sınırlı sayıda (ör. 16) ölçümle koşullayan **yaklaşık** yerel Gauss modeli; bağımsız hücre modeli kontrol. Alternatif: yalnız doğrudan komşulara açıkça yaklaşık ağırlıklı aktarım.
  3. *İlişki yapısı.* Öneri: önce yönsüz, kısa ilişki uzunluğu (ör. 2 hücre); sıraya paralel/dik farklı uzunluk ayrı deneme. Alternatif: baştan yönlü model.
- **Model önerisi:** Tek skaler doğrusal ölçümde

```math
z = \frac{y - H\mu}{\sqrt{H P H^\top + R}}
```

  Dondurulan günlük beklentiye göre bugünkü sapma ise `y − μ0` ve `P0` ile ayrıca saklanır; yoksa ilk ölçüm tahmini kaydırdıktan sonra asıl değişim görünmez olur. `z` bir hastalık olasılığı değildir. Mekânsal ilişki yalnız **değişime** uygulanır: günlük beklentiden sapmaların öncül kovaryansı `q·Δd·ρ(uzaklık) + V` (V köşegen; aynı hücrenin tekrar ölçümleri `V`'yi paylaşır). Böylece köşegen `P0` olarak kalır, `ρ` birim matris olunca bağımsız hücre modeli geri gelir ve `w`'nin posterior'u T06'daki `p = P(w > δ)` için doğrudan kullanılır. İdari A/B sınırı bu ilişkide agronomik sınır sayılmaz.
- **Kod (en az):** Yenilik hesabı ve yerel aktarım ayrı fonksiyonlar. Komşu tahmini ve varyansı değişebilir; doğrudan ölçüm sayısı ve kapsama maskesi değişemez. 4.800 × 4.800 yoğun matrisin her adımda tersi alınmaz (yalnız saklanması bile float64 ile yaklaşık 184 MB'dir); küçük yerel sistemler çözülür.
- **Doğrula:** Sıfır ilişkide T02a sonucu; gürültü arttıkça azalan etki; uzak veya ilgisiz sırada zayıf etki; geçmişi benzer iki noktanın ters yönlerde değişmesinde doğrudan ölçümlerin baskın kalması; gerçek değişim yokken sıradan sensör gürültüsünün yol açtığı yanlış çağrı oranının ölçülmesi; debug gridinde yerel modelin yoğun çözümle farkının raporlanması; A/B sınırının iki yanında aynı davranış.
- **İnceleme (somut çıktı):** Tek örnekte sırayla: önceki tarihler, bugünkü ilk tahmin, ölçüm, `z`, yeni tahmin, belirsizlik ve doğrudan taranan alan. Kalıcı seviye, güne göre değişim, sonraki ölçümdeki sürpriz ve belirsizlik ayrı panellerde.
- **Uygulanan ek (D-015):** `q·Δd` tek Gauss yerine iki bileşene bölünür (olağan + seyrek olay); ağırlıklı toplamı aynı kaldığından köşegen `P0` korunur. `ordinary_share = 1` ve sıfır ilişki uzunluğu T02a sonucunu geri verir.
- **Durum:** Onaylandı (D-014, D-015, D-016).

#### [x] T03 — Drone hareketi, batarya ve uçuş zinciri (ana görev)

0.3 revizyonuyla iki alt göreve ayrıldı; her biri ayrı incelenir ve onaylanır.

##### [x] T03a — Hareket, batarya, temel uçuş, çakışma ve dönüş
- **Kararlar:** D-017 (üsler ve rota), D-018 (maliyetler ve batarya), D-019 (çakışma ve dönüş), D-020 (episode ve geçmiş).
- **Kod:** N/S/E/W, Survey, Inspection, Wait, Return ayrık eylemleri. Batarya temel uçuşun enerjisine eşittir; rezerv ve ek bütçe yoktur. Geçerli her eylemden sonra, engellenmiş olsa bile, üsse dönecek enerji kalır.
- **Doğrula:** Grid dışına çıkılmaz; maliyetler elle hesapla aynı; temel uçuş bölgeyi tam tarar ve bataryayı sıfırlar; ek harcama kendi taramasını eksiltir; rastgele geçerli uçuşlar her zaman üsse döner; çalışma irtifasında çarpışma ve yer değiştirme olmaz.
- **İnceleme:** Temel uçuş ve elle yazılmış bir yardım uçuşu; enerji dökümü ve taranmayan hücreler. D-004'ün episode uzunluğu koşulu yeniden değerlendirilir.
- **Durum:** Onaylandı (D-017–D-020).

##### [x] T03b — Eksikten başlayan rota ve uçuşlar arası aktarım
- **Kararlar:** D-021 (rota başlangıcı), D-022 (sonu olmayan uçuş dizisi).
- **Kod:** Aynı şerit rotası eksikliğin en yoğun olduğu yerden başlar ve başa sarar. `Season` tarlayı uçuştan uçuşa ilerletir, her aralıkta yeni kötüleşme olabilir. `FlightMemory` tahmini, varyansı ve kaç uçuştur taranmadığını taşır. Bakılmaya değerlik şimdilik atlanan uçuş sayısıdır; olay riski T06'da eklenir.
- **Doğrula:** Yalnız başlangıç değişir; tek seferlik eksikte her eksik hücre bir sonraki uçuşta taranır; stres uzun dizide birikmez; hafıza toplu filtreyle birebir aynıdır; sıra dışı uçuş reddedilir.
- **İnceleme:** Tek yardımlı ve her uçuşta yardımlı zincirde eksik kalan ve telafi edilen hücreler.
- **Durum:** Onaylandı (D-021, D-022).

**Kapsama sözleşmesi (0.3):** Hücreyi hangi drone tararsa tarasın taranmış sayılır. Zaten taranmış hücreye harcanan Survey tekrar kaybıdır ve ayrı raporlanır. Kapsama, plana uygunlukla değil gerçekten taranan hücrelerle kaydedilir.

#### [x] T04 — Local observation ve yardım protokolü
- **Kararlar:** D-023 (sürekli yayın), D-024 (yardım çağrısı), D-025 (actor girdisi).
- **Kod:** Actor gözlemi, merkezi eğitim state'i, merkezi değerlendirme haritası ve mesaj kuralları ayrı. Asgari mesaj: olay kimliği, konum, zaman, yönlü sapma, güven, geçerlilik süresi. Öneri: `t` adımında üretilen ölçüm ve çağrı en erken `t+1` kararında görünür. Özet çağrı bağımsız sensör ölçümü sayılmaz ve belief'e ölçüm gibi işlenmez; ham gözlem paylaşılacaksa ölçüm kimliğiyle tekilleştirilir.
- **Karar ayrımı:** A için yerinde inceleme ve çağrı gönderme **ayrı** kararlardır. B üç seçenekten birini seçer: planını sürdürmek, yakınındayken daha sonra bakmak, hemen yardıma gitmek. B'nin adayları aynı noktaya kilitlenmez: kümenin olası sınırı, belirsiz bir komşu veya kendi bölgesinde yayılımı sınayacak bir nokta. B'nin katkısı, A'nın merkez incelemesinin tekrarından ve B'nin olağan Survey'inden **fazla** ne öğrenildiğiyle ölçülür; olağan rota ile beklenen örtüşme düşülür.
- **Zamanlama varsayımı:** Uçuş sırasında konumla eşlenmiş hızlı bir ön değerlendirme vardır. Sonuç ancak inişten sonra üretiliyorsa çağrıyı bir sonraki sortiye erteleyen **ayrı varyant** tanımlanır. Simülasyon gerçek uçuş veya hastalık tanısı gibi sunulmaz.
- **Doğrula:** Tensor boyutları sabit; aynı izinli gözlemlere sahip iki farklı gizli gerçeklik eş actor girdisi üretir; bir adımın kararında o adım sonundaki ölçüm yoktur; mesaj kesilince diğer drone'un yerel haritası kendiliğinden değişmez; süresi dolan çağrı düşer; aynı ölçüm iki yoldan gelince bir kez sayılır; değerlendirme haritası actor girdisinde yoktur.
- **İnceleme:** Çağrı öncesi, sırası ve sonrası için iki drone'un gözlemi ile merkezi state karşılaştırması.
- **0.5 notu:** A artık yerinde inceleyemez (D-054); A'nın kararı yalnız çağrıdır.
- **Uygulanan kapsam:** Bilgi ve mesaj katmanı. B'nin üç seçeneği ve A'nın ne zaman çağıracağı politika işidir (T09, T10/T13); çağrıyı sonraki sortiye erteleyen varyant yazılmadı.
- **Durum:** Onaylandı (D-023–D-025).

#### [x] T05 — Multi-agent ortam API'si
- **Kararlar:** D-026 (bitiş ve inmiş drone), D-027 (çağrı eylemi), D-028 (reset ve uçuş dizisi).
- **Kod:** `reset(seed)`, eşzamanlı `step(actions)`, observations, rewards, terminations, truncations, infos ve state arayüzleri. Bu görevde ödül için açıkça etiketlenmiş geçici bileşen kullanılabilir. `infos` gizli bilgi taşımaz.
- **Doğrula:** PettingZoo parallel API testleri, deterministic replay, terminal/truncation ayrımı, maskeler, geçersiz eylem ve çakışma durumları; temel uçuşta tam kapsama ve dönüş.
- **İnceleme:** İki drone ile 10 adımlık okunabilir terminal rollout.
- **Durum:** Onaylandı (D-026–D-028).

### Faz II — Teşvikleri ve simülasyonu görünür yap

#### [x] T06 — Karar riski ve general-sum ödül
- **Kararlar:** D-029 (olay ve hata maliyeti), D-030 (ödül sinyali), D-031 (ağırlıklar), D-032 (çift yönlü olay), D-033 (bilgi değeri), D-034 (erken dönüş).
- **Kod:** §2'deki `p`, `L(p)`, `G`, `G_i`, `E_i`, `ΔU_i` ve `W` tanımlarını ortamdan ayrı, saf ve test edilebilir fonksiyonlar olarak yaz. `p`, iki tarihin belirsizliğini ve aralarındaki ilişkiyi hesaba katar; bugünkü ve önceki tahminin varyansları bağımsızmış gibi toplanmaz (T02c'deki `w` posterior'u bunu sağlar). Genel toplamlı ve tam ortak ödül ayrı modlardır; gerçek hata, model riski ve eski belirsizlik ayrı sinyallerdir. Merkezi değerlendiricinin bilgi seti §2'deki tanımla sabittir.
- **Doğrula:** S1–S3 tablosu birebir; r_A ≠ r_B olabilir; eşzamanlı ölçümde ortak kazanç bir kez sayılır; `G = G_A + G_B`; negatif gerçekleşen fark korunur; aynı varyans, farklı değer örneğinde kontrol ödülü eşit, risk ödülü farklı; tam ortak modda ödüller eşit; aktör girdisinde ödül veya maske üzerinden sızıntı yok; gerçek etiketi yalnız `error_cost` sinyali kullanır.
- **İnceleme:** S1–S3'te bileşenler, ΔU_A/ΔU_B ayrışması ve ΔW.
- **Durum:** Onaylandı (D-029–D-034).

#### [x] T07 — Random, sabit şerit ve varyans odaklı baseline'lar
- **Kararlar:** D-035 (WAIT), D-036 (tekrar tarama), D-037 (rota yönü), D-038 (baseline'lar).
- **Kod:** Maskeli random, sabit şerit (temel uçuş) ve bataryayı en yüksek varyansa yönelten politika. Hepsi aynı batarya ve dönüş kısıtına tabidir.
- **Doğrula:** Aynı seed/config; yasak eylemler engellenir; episode hatasız biter; tam kapsama ve dönüş gerçekleşen hücrelerle kaydedilir.
- **İnceleme:** Rota, kapsama ve enerji karşılaştırması. Bu henüz MARL sonucu değildir.
- **Durum:** Onaylandı (D-035–D-038).

#### [x] T08 — İzlenebilir görev animasyonu (ilk demo)
- **Sor:** Önce terminal/Matplotlib animasyonu mu, HTML replay mi? Hangi bilgi katmanları gösterilsin?
- **Kod:** Gizli gerçek harita (debug), iki drone'un yerel haritası, belirsizlik, rotalar, batarya, mod ve ödül bileşenleri. Olay kaydı: çağrı, alınma, karar, önerilen hedef, asıl rota, sapma, kendi bölgesinde kalan taranmamış yer. Çağrı alanları önce elle yazılmış bir senaryoyla doğrulanır. **İlk demonstrasyon öğrenme gerektirmez.**
- **Doğrula:** Replay aynı kaydedilmiş episode'u yeniden canlandırır; gizli harita yalnız gözlemci/debug katmanındadır; çağrı ile alınma arasındaki gecikme görünür.
- **İnceleme:** Kullanıcıya ilk çalışır demo ve görsel kontrol için onay noktası sun.

#### [x] T08b — Ortak çıkarlı ortam (0.4)
- **Kararlar:** D-042 (bölge yok, ortak oyun), D-043 (çağrı ölçüm taşır), D-045 (az bataryalı geçer, batarya yayınlanır), D-046 (bölge girdileri kalkar).
- **Kod:** Dönüş maskesi bütün tarladaki taranmamış yere bakar. Çağrı, tetikleyen çekimin ölçümlerini taşır; alıcı bunları ölçüm kimliğiyle bir kez kendi haritasına işler. Ortak ödül varsayılan olur. Kayıt ve replay bölge dilinden arındırılır.
- **Doğrula:** Çağrısız ölçüm diğer drone'un haritasını değiştirmez; çağrıdaki ölçüm bir adım gecikir ve iki kez sayılmaz; merkezi harita değişmez; iki ödül eşittir; dönüş her zaman mümkündür.
- **İnceleme:** Çağrı öncesi ve sonrası B'nin haritası; A'nın B tarafındaki yeri tarayabildiği bir uçuş.

#### [x] T08c — Takım ödülünün ağırlıkları (0.4)
- **Kararlar:** D-044 (terimlerin biçimi).
- **Sor:** `c_u`, `f`, olay hücresi ağırlığı ve `λ` (ölçümlerle birlikte).
- **Kod:** İki yeni terim saf fonksiyon olarak; bileşenler ayrı loglanır.
- **Doğrula:** Yan yollar ölçülür: olaysız yerde inceleme, aynı hücreyi yineleme, yeri bilerek bekletme, hiç inceleme yapmama, her çağrıya gitme. Ağırlıklar doğrulama seed'lerinde seçilir.
- **İnceleme:** Aynı tarlalarda tam tarama, seçici inceleme ve her çağrıya gitme karşılaştırması.

#### [x] T08d — Baseline'ların ve replay senaryosunun yenilenmesi (0.4)
- **Not:** Kendi yarısını bitirenin öteki yarıya geçmesi T08b'de eklendi; yeni dönüş kuralı bunu gerektiriyordu.
- **Kod:** İki politika da kendi tarafı bitince öteki tarafa geçer. Varyans politikası baştan bütün tarladan seçer ve diğerine daha yakın yeri ona bırakır; böylece diğeri ayrılınca bıraktığı yere gidebilir. Şerit sabit karşılaştırma olarak kalır. Yardım senaryosu yeni kurallara uyarlanır.
- **Doğrula:** T07 testlerinin yeni kurala göre karşılıkları; T07 tablosu yeniden ölçülür.
- **İnceleme:** Eski ve yeni tablo yan yana. T09'dan önce değişim modelinin yanlış alarmları kullanıcıya ayrıca sorulur.

#### [x] T09 — Eşik ve beklenen karar değeri politikaları
- **Sor:** Eşik politikasının `z` değeri ve komşuluğu? Aday hedef kümesi ve planlama ufku?
- **Kod:** (a) Eşik aşılınca komşuları tarayan basit kural; bilinçli bir sabit-eşik karşılaştırmasıdır. (b) Maliyete duyarlı beklenen karar değeri: ölçüm öncesi riskten olası ölçümler sonrası **beklenen** riski çıkarır, planlı Survey'in zaten sağlayacağı bilgiyi düşer, kalan değeri maliyetle karşılaştırır. Çağrıya cevap, takımın en iyi uygulanabilir alternatifiyle ortak ödül farkı üzerinden değerlendirilir. Doğrusal Gauss modelde gelecekteki tahmin ortalamasının dağılımı kapalı biçimde bilindiğinden hücre başına tek boyutlu sayısal integral yeterlidir.
- **Doğrula:** Gizli haritaya erişmez; beklenen kazanç sayısal hata payı içinde negatif değildir; elle kurulmuş kabul ve ret örneklerinde beklenen kararı verir; planlı Survey'in hemen göreceği hücreye ek değer yazmaz; aynı seed ve bütçeyle T07 karşılaştırması.
- **İnceleme:** Bir çağrının kabul, bir çağrının ret hesabı adım adım. Onay verilirse §5'teki 2 × 2 matrisin küçük pilotu burada koşulabilir; pilot diye etiketlenir ve T14 protokolünün yerine geçmez.

#### [x] T09b — İnceleme sensörü yalnız B'de (0.5)
- **Karar:** D-054; kod öncesi ölçüm ve yan yollar `docs/PROGRESS.md`'de.
- **Kod:** Config'te `inspectors`; A'nın Inspection eylemi maskede kapalıdır. Beklenen değer politikasında A, incelemeye değer her hücre için çağırır; B cevabı eskisi gibi hesaplar. Eşik politikası çağrı yapmaz, B yalnız kendi gördüğünü inceler.
- **Doğrula:** A inceleyemez; `[0, 1]` ayarı T09 sonuçlarını aynen verir.
- **İnceleme:** Bir kabul ve bir ret hesabı (`scripts/show_answers.py`).

### Faz III — MARL'yi küçük parçalarla inşa et

#### [x] T10 — Actor/critic ağları ve model sözleşmesi
- **Kararlar:** D-055 (MLP, 2 × 128), D-056 (ayrı actor'lar), D-057 (critic'te tam harita; özet yerine).
- **Sor:** MLP ile mi başlayalım, harita için CNN gerekli mi? Actor'lar ayrı ağlar mı? Ortak getiriyi tahmin eden merkezi critic'in girdisi nasıl küçültülsün?
- **Kod:** Actor girdisi: yerel belief penceresi, dondurulmuş beklentiden sapma, batarya ve tarlada kalan taranmamış yer, ulaşmış mesajlar ve **mesaj maskesi**. Çıktı: logits + geçerli eylem maskesi. Critic girdisi: iki yerel gözlem ve izinli merkezi state; tek ortak getiriyi tahmin eder. İlk aşamada A'nın bildirimi otomatik ve sınırlıdır, yalnız yardım ve inceleme kararları öğrenilir. İlk öneri: ayrı, küçük MLP'ler; paylaşımlı ağ sonraki ablasyon. Drone'lar özdeş değildir (D-054); ağ paylaşılırsa girdiye sensör rolü eklenmelidir.
- **Doğrula:** Batch/tensor boyutu, maskelenmiş olasılık, mesaj yokken girdinin tanımlı kalması, value çıktısı, finite değer/gradient; execution sadece actor ile çalışır.
- **İnceleme:** Ağ şeması, parametre sayısı ve tek forward-pass çıktısı.

#### [x] T11 — Rollout buffer, GAE ve PPO
- **Kararlar:** D-058 (`gamma` 1, `lambda` 0,95), D-059 (tam uçuşlar: 16 / 8), D-060 (ölçekli critic hedefi), D-061 (PPO ayarları).
- **Sor:** GAE (`gamma`, `lambda`), rollout uzunluğu, clipping, entropy ve value loss ağırlıkları için başlangıç değerleri? Critic'in hedefi ölçeklensin mi? (T10: kalan ödül yüzlerle ölçülüyor.)
- **Kod:** Etmen kimliği korunarak observation/action/reward/log-prob/value/eylem maskesi/mesaj maskesi/done sakla. Ortak ödülden GAE ve PPO policy + value update yaz.
- **Doğrula:** Küçük elle hesaplanmış return/GAE örneği (ortak getiri; inmiş drone'un seçeneksiz adımları dahil); gerçek terminal ile time-limit truncation bootstrap ayrımı; clipped objective; log-prob oranı ve gradient testleri; maskeler rollout ve update'te tutarlı.
- **İnceleme:** Merkezileştirilmiş critic ile yerel actor güncellemesini ve tensor akışını formüllerle açıkla.

#### [ ] T12 — Training loop ve ilk smoke run
- **Sor:** Eğitimde A'nın otomatik çağrı kuralı hangisi olsun? (T11: kayıt, kuralı dışarıdan alır.) Eğitim hangi gridde? (T09b: 16 × 12'de yardımın ölçülebilir katkısı yok. D-057: critic bir gridden diğerine taşınamaz.) Kısa CPU smoke eğitim bütçesi ve checkpoint sıklığı? Loglama yöntemi?
- **Kod:** Seed, config, rollout, optimizer, checkpoint ve log döngüsü; her agent'ın ödül bileşenleri ile çağrı/karar olayları ayrı kaydedilir.
- **Doğrula:** Birkaç kısa rollout/update tamamlanır; loss/gradient finite; checkpoint yükleme ve actor-only replay çalışır. Uzun eğitime geçilmez.
- **İnceleme:** Gerçek smoke run logları ve ölçülen adım/saniye (T14 bütçesinin girdisi). Birkaç update'in başarısını öğrenme kanıtı olarak sunma.

#### [ ] T13 — IPPO, iletişim ve talep kararı kontrolleri
- **Sor:** Karşılaştırma için ağ boyutu ve bütçe nasıl eşitlensin? Haberleşme sınırı mı, dikkat maliyeti mi? Config'ler nasıl ayrıştırılsın?
- **Kod:** Aynı ortam ve PPO altyapısında IPPO local critic seçeneği ve bütün ölçümlerin paylaşıldığı kol; genel toplamlı ödül isteğe bağlı kontroldür. İletişim ücretsiz ve sınırsızsa sürekli bildirim rasyonel olabilir. Bu yüzden A'nın talep kararı ancak B'nin kararı ayrı incelendikten sonra ve gerçekçi bir haberleşme sınırı veya dikkat maliyeti altında öğrenilir.
- **Doğrula:** IPPO critic global state'i kullanmaz; ortak ödül iki etmen için gerçekten eşittir; talep ve kabul istatistikleri ayrı raporlanır.
- **İnceleme:** Algoritma farklarının tablo ve küçük smoke run ile açıklaması.

### Faz IV — Bilimsel deney ve sonuç analizi

#### [ ] T14 — Deney protokolünü dondur
- **Sor:** Seed sayısı ve held-out parsel/tarih kümesi? Tek değişkenli kontrollerin değerleri ve sırası? CPU bütçesi ve adil örnek bütçesi?
- **Kod:** Deney manifesti, sabit değerlendirme senaryoları, config snapshot, ortak metrikler. Karar anından dallanan **eşleştirilmiş kollar**: aynı durum kaydından ve aynı çağrıdan başlanır; bir kolda B yardım eder, diğerinde kendi fırsatını izler. Gürültü uçuş, hücre, zaman, sensör ve ölçüm kimliğiyle eşlenir, rastgele sayı tüketim sırasına bağlanmaz.
- **Doğrula:** Train/validation/test parselleri ayrı, tarih pencereleri örtüşmez; bütün yöntemler aynı dış etiketle ölçülür; aynı çevre adım bütçesi; iki kolda aynı kimlikli ölçüm aynı gürültüyü alır; uygulanamaz yardımlar gönüllü ret sayılmaz.
- **İnceleme:** Kullanıcı uzun koşunun planını ve kaynak maliyetini onaylar. Protokol sonradan güncellenirse bu açıkça kaydedilir.

#### [ ] T15 — Kontrollü eğitim, değerlendirme ve ablasyonlar
- **Sor:** §5'teki fazlardan hangisi koşulsun? Süre/CPU bütçesi? Hangi başarısızlık eşiğinde duralım?
- **Kod:** Önce öğrenmesiz 2 × 2 matris ve çağrı kolları, sonra onaylanan eğitimler; gerçek metriklerle grafik ve seed bazlı tablolar.
- **Doğrula:** Başarılı ve başarısız koşular kayıtlı, checkpoint/config/seed ile izlenebilir; eşlenmiş farklar ve dağılımlar raporlanır; sonuç yoksa hipotez doğrulanmış denmez.
- **İnceleme:** Farkın kaynağı (geçmiş, mekânsal aktarım, bilgi, yardım), başarısızlık davranışları, teşvik dengesi ve sınırlamalar. Gerekirse bağımsız, küçük revizyon görevi ekle.

### Faz V — Portföy ve yeniden üretilebilirlik

#### [ ] T16 — Replay ve araştırma dashboard'u
- **Sor:** Yerel araştırma arayüzü mü, tek HTML demo mu? Hangi politikalar yan yana olsun? Görsel estetik?
- **Kod:** Gerçek çalıştırma çıktılarıyla görev replay'i, harita katmanları, çağrı/kabul zaman çizgisi, taranmadan kalan yer, policy olasılıkları, ödül bileşenleri. **Aynı bulguya farklı maliyetlerle verilen farklı kararlar** ve başarısız örnekler yan yana; talep ve kabul olasılığının beklenen fayda, mesafe ve alternatif maliyete göre değişimi.
- **Doğrula:** Replay sonuçları loglarla aynı; örnek animasyonlar ve gerçek deney sonuçları açıkça etiketli; çalıştırma hataları raporlanır.
- **İnceleme:** Kullanıcı görsel demo ve metrikleri onaylar.

#### [ ] T17 — GitHub araştırma paketi ve LinkedIn hikâyesi
- **Sor:** Repo açıklaması, lisans, paylaşılacak dosyalar ve LinkedIn dili? GitHub paylaşımı kamuya açık mı, özel mi?
- **Kod:** README (problem, matematiksel model, mimari, kurulum, train/eval/replay komutları, doğrulanmış sonuçlar, **başarısız örnekler ve geçerlilik sınırları**), küçük demo medyası, config'ler, testler ve kaynakça. Tek bir evrensel alarm eşiği bulunduğu ima edilmez. Büyük çıktıları ve gizli bilgileri dışarıda bırak; bağımlılık/lisans uyumluluğunu kontrol et.
- **Doğrula:** Temiz kurulum yönergesiyle smoke run ve test; Markdown ve bağlantılar; sonuçlar gerçek çıktı ile uyumlu.
- **İnceleme:** Kullanıcı GitHub push/yayın ve LinkedIn paylaşım taslağını ayrı ayrı onaylar. Açık onay olmadan commit/push veya paylaşım yapma.

---

## 5. Deney matrisi (T14'te kesinleştirilecek)

Bütün deneylerde batarya, dönüş kısıtı, sensör ve senaryo aynıdır. Sonuçlar bütün yöntemler için aynı dış etiketle ölçülür.

### 5.1 Öğrenmesiz ilk deney: 2 × 2 matris (H4)

Aynı beklenen karar değeri politikası (B2c), yalnız iki bileşen değişir:

| ID | Geçmiş | Uçuş içi mekânsal aktarım |
|---|---|---|
| M00 | Yok | Yok |
| M10 | Var | Yok |
| M01 | Yok | Var |
| M11 | Var | Var |

Geçmişsiz kollar da aynı `|w| > δ` olay tanımını kullanır; bilinmeyen `s_(d−1)` nüfus öncülüyle (ortalama ve geniş varyans) temsil edilir.

### 5.2 Çağrı kolları (H5)

| ID | Kol | Ayırdığı etki |
|---|---|---|
| Ç0 | Çağrısız | Referans |
| Ç1 | Yalnız bilgi aktarımı; yardım eylemi kapalı | Bilginin kendi değeri |
| Ç2 | Her uygulanabilir çağrıya zorunlu yardım | Koşulsuz yardımın değeri |
| Ç3 | Seçici cevap (ölçüm taşıyan çağrı) | Seçici cevabın değeri |
| Ç4 | Bütün ölçümler anında paylaşılır | İletişim sınırının bedeli (D-043) |
| D1 | Karar anından dallanan eşleştirilmiş kollar (T14) | Tek bir yardımın nedensel farkı |

**Tek değişkenli kontroller:** taranmamış yer cezası / olay ağırlığı oranı, batarya, iki drone arası uzaklık, rakip inceleme fırsatı, mesaj gecikmesi. Önce sezgisel politikayla; her kombinasyon baştan MARL ile eğitilmez.

### 5.3 Politika ve öğrenme karşılaştırmaları

| ID | Politika | Critic | Ödül | Amaç |
|---|---|---|---|---|
| B0 | Maskeli random | Yok | Metrik amaçlı | Asgari kontrol |
| B1 | Sabit şerit (temel uçuş) | Yok | Metrik amaçlı | Geleneksel tarama |
| B2a | Varyans odaklı | Yok | Metrik amaçlı | Belirsizlik temelli aktif algılama |
| B2b | Eşik sonrası komşu tarama | Yok | Metrik amaçlı | Sabit eşik kuralı |
| B2c | Beklenen karar değeri | Yok | Metrik amaçlı | Öğrenmesiz ana karşılaştırma |
| L1 | IPPO | Local | Tam ortak | Bağımsız öğrenme kontrolü (H1) |
| L2 | MAPPO | Centralized | Tam ortak | Ana yöntem |
| L3 | Ayrı getirili CTDE-PPO | Centralized, etmene özgü | Ortak + bölgesel (0.3 ödülü) | İsteğe bağlı kontrol |
| A1 | L2 | Aynı | Taranmamış yer / olay ağırlığı sweep | H2 |
| A2 | L2 | Aynı | Aynı; adaptif mod seçimi kapalı | H3 |
| A3 | L2 | Aynı | Eski belirsizlik azalması ödülü | Ödül kontrolü |

**Ödül ablasyonu:** Taranmamış yer cezası ile olay hücresi ağırlığının oranı düşük/orta/yüksek değiştirilir. `λ` ayrı deneyde incelenir. Sweep sayısı eğitim bütçesine göre onaylanır.

**Fazlandırma (CPU):** (1) M00–M11; (2) Ç0–Ç3 ve D1; (3) tek değişkenli kontroller, B2c ile; (4) L1, L2; (5) L3 ve kaynak uygunsa A1–A3 ve öğrenilen talep kararı. Her faz ayrı onay ister. İlk smoke run bilimsel karşılaştırma sayılmaz.

**Genelleme:** Eğitimde görülmeyen parsel/tarih, farklı ölçüm gürültüsü ve farklı batarya. Rüzgâr benzeri maliyet değişimi daha sonra tek değişkenli stres testi olarak eklenebilir.

**Tekrarlanabilirlik:** Seed'ler önceden seçilir; örneğin 3 seed pilot, nihai koşular için bütçe elverirse 5–10 bağımsız eğitim seed'i. Yöntemler aynı senaryolarda eşlenir; eşlenmiş farkın dağılımı ve belirsizliği raporlanır. RL koşuları aynı çevre etkileşim bütçesiyle karşılaştırılır.

---

## 6. Başarı metrikleri

Metrikler öncelik sırasındadır. İlk grup sağlanmadan diğerleri başarı sayılmaz.

| Grup | Metrik | Açıklama |
|---|---|---|
| 1. Görev | Güvenli dönüş, doğrudan kapsama, tekrar taranan hücre | Dönüş her zaman sağlanmalıdır. Kapsama bir başarı eşiği değil, ödünleşimin ölçülen bedelidir; atlanan uçuş sayısına göre dağılımı da verilir. |
| 2. Olay | Kaçırılan yeni kötüleşme, yanlış alarm, ortak hata maliyeti | Dış etiket `\|w\| > δ`, sabit `C_FN`/`C_FP`; kötüleşme ve iyileşme ayrı raporlanır. Kalıcı yüksek stres ayrı satırda. |
| 2. Olay | `p` kalibrasyonu | Güvenilirlik eğrisi/Brier skoru; doğrudan ölçülen ve ölçülmeyen hücreler ayrı. |
| 2. Olay | Yama sınırı başarısı | D-007 nedeniyle nominal merkez değil, gerçekleşen olay alanı kullanılır (warp ve doku merkezi kaydırır). |
| 3. Harita | MAE/RMSE, toplam belirsizlik azalması | Gözlemlenmiş ve tüm alan ayrı; ortak haritada çifte sayım yok. |
| 3. Maliyet | Toplam/bireysel enerji, ertelenen tarama, gecikme | Tüketim birimi ve model varsayımı açık olmalı. |
| 4. Yardım | Çağrı, uygulanabilir çağrı, kabul, fiili inceleme | Dört sayı ayrı; uygulanamaz yardım gönüllü ret değildir. |
| 4. Yardım | Gereksiz tekrar, ertelenen yer, takımın ek kazancı | Hedefe gitmek tek başına başarı değildir; `ΔW` ile ölçülür. |
| 5. Öğrenme | Return, loss, entropy, KL, clip fraction | Eğitim göstergeleri, görev performansının yerine geçmez. |

Ödül yapıları farklı modellerde aynı olmayabilir. **Model karşılaştırmasının ana metrikleri ortak, ödülden bağımsız görev metrikleri olmalıdır.** Episode return'u sadece aynı ödül tanımı içinde doğrudan kıyasla. Olay, yardım ve bölge kaybı metriklerinin matematiksel tanımını T06/T14 sırasında sabitle. Sadece ortalamayı değil, seed/senaryo bazlı değişkenliği ve güvenlik ihlallerini de göster.

---

## 7. Teknik borcu kontrol eden iterasyon kayıtları

`docs/DECISIONS.md` her önemli karar için:

```markdown
### D-001 | Tarih | Txx
- Karar:
- Kullanıcının seçimi:
- Alternatif:
- Gerekçe:
- Etkilenen config/dosya:
- Geçerlilik / yeniden gözden geçirme koşulu:
```

`docs/PROGRESS.md` her görevin sonunda:

```markdown
## Txx — [Görev başlığı]
- Durum:
- Onaylanan parametreler:
- Değiştirilen dosyalar:
- Çalıştırılan komutlar:
- Test sonucu (gerçek):
- Açık sorunlar:
- Sıradaki görev:
- Kullanıcı onayı:
```

`docs/EXPERIMENTS.md` eğitim aşamasında:

```markdown
## Run ID
- Algoritma / config / git revizyonu:
- Seed / eğitim ve değerlendirme harita seti:
- Eğitim çevre adımları / donanım:
- Sonuç dosyaları / checkpoint:
- Ortak metrikler:
- Sapmalar, başarısızlıklar ve yorum:
```

---

## 8. Hedef komut arayüzü (henüz uygulanmadı)

Her komut ilgili görevde geliştirildikten sonra gerçek örneklerle README'ye girer. Kurulum, pytest ve `visualization` dışındakiler hedef sözleşmedir; şu an çalıştıkları iddiası yoktur.

```bash
# Kurulum (T00'da doğrulandı; Windows komutları README'de)
python -m venv .venv
python -m pip install -e ".[dev]"

# Unit/integration testleri
python -m pytest -q

# İlk ortam kontrolü ve baseline (T05–T09)
python -m agriswarm.evaluate --config configs/debug.yaml --policy lawnmower --seed 42

# Kısa eğitim (T12)
python -m agriswarm.train --config configs/debug.yaml --algorithm mappo --seed 42

# Dondurulmuş bilimsel deney (T14–T15, açık onaydan sonra)
python -m agriswarm.train --config configs/experiment.yaml --algorithm mappo --seed 42
python -m agriswarm.evaluate --config configs/experiment.yaml --policy mappo --checkpoint <path> --seed 1001

# Kaydedilmiş episode (T08'de uygulandı; T16'da genişler)
python -m agriswarm.visualization --episode <episode.json>
```

Not: Venv etkinleştirme komutu işletim sistemine göre değişir; bu depodaki kesin komutlar README'dedir. Placeholder yollar gerçek çalıştırma çıktısı ile değiştirilmelidir.

---

## 9. Sıradaki oturuma hazır soru seti

T00'ın üç başlangıç kararı (teknoloji, ortam, isim) D-001, D-002 ve D-003 ile kapandı; T01 kararları D-004, D-006 ve D-007'dir. Bunlar yeniden sorulmaz.

T02a kararları D-008–D-010, T02b kararları D-011–D-013 ile kapandı.

T02c kararları D-014–D-016, T03a kararları D-017–D-020, T03b kararları D-021–D-022, T04 kararları D-023–D-025, T05 kararları D-026–D-028, T06 kararları D-029–D-034, T07 kararları D-035–D-038, T08 kararları D-039–D-041, 0.4 revizyonu D-042–D-044, T08b kararları D-045–D-046, T08c kararları D-047–D-050, T09 kararları D-051–D-053, T09b kararı D-054, T10 kararları D-055–D-057, T11 kararları D-058–D-061 ile kapandı. İlk eksik görev **T12**'dir; yalnız §4'teki T12 kararları sorulur ve **beklenir**. Tüm parametreler tek turda toplanmaz.

---

## 10. Akademik kaynak başlangıç noktaları ve sınırlamalar

- Yu et al. (2022), *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games*: https://arxiv.org/abs/2103.01955 — CTDE ve PPO tabanlı cooperatif kontrol için referans.
- MAPPO resmi referans kodu: https://github.com/marlbenchmark/on-policy — uygulama karşılaştırması için; projeye kod alınması gerekirse lisans ve atıf koşulları kontrol edilir.
- PettingZoo: https://pettingzoo.farama.org/ — çok etmenli ortam arayüzü için resmi dokümantasyon; kullanılan sürümle uyumluluk kurulum sırasında kontrol edilir.

### İlişkili çalışmalar ve örtüşen fikirler

Künyeler DOI kayıtlarından, içerik notları özetlerden alınmıştır; tam metin okuması ilgili görevde yapılır.

- Low, Gordon, Dolan ve Khosla (2007), *Adaptive Sampling for Multi-Robot Wide-Area Exploration*, https://doi.org/10.1109/ROBOT.2007.363077 — Robot ekibini sıcak noktalara yönlendiren uyarlanabilir küme örneklemesi. Örtüşme: ilginç gözlem sonrası komşuları örnekleme (B2b).
- Sadat, Wawerla ve Vaughan (2014), *Recursive Non-Uniform Coverage of Unknown Terrains for UAVs*, https://doi.org/10.1109/IROS.2014.6942790 — Kümelenmiş ilgi alanları için düzgün olmayan kapsama; şerit taramayla karşılaştırma. Örtüşme: kaba tarama ve seçici ayrıntı. Fark: burada iki drone aynı bataryayı kendi taraması ile diğerine yardım arasında paylaştırır.
- Albani, Nardi ve Trianni (2017), *Field Coverage and Weed Mapping by UAV Swarms*, özellikle §II-C, https://doi.org/10.1109/IROS.2017.8206296 — Diğer İHA'lardan gelen bilginin hareketi yönlendirdiği merkezsiz tarama. Örtüşme: bulguyla diğer drone'u bir bölgeye çekme. **§II-C'nin tam metni okunamadı (T04'te açık erişimli kopya 403 verdi); ayrıntılı karşılaştırma açık iştir.**
- de Bruin, Ballari ve Bregt (2012), *Where and When Should Sensors Move? Sampling Using the Expected Value of Information*, https://doi.org/10.3390/s121216274 — Ölçüm yerini beklenen yanlış sınıflandırma maliyetine ve taşıma maliyetine göre seçme. Örtüşme: `L(p)` ve beklenen karar değeri (T06, B2c) bu fikrin devamıdır.
- Carbone vd. (2022), *Monitoring and Mapping of Crop Fields with UAV Swarms Based on Information Gain*, https://doi.org/10.1007/978-3-030-92790-5_24 — Beklenen bilgi kazancıyla hedef seçen ve diğer İHA'ların olası hedeflerini hesaba katan tarla haritalama. Örtüşme: B2a ve gereksiz tekrarın azaltılması.
- Westheider, Rückin ve Popović (2023), *Multi-UAV Adaptive Path Planning Using Deep Reinforcement Learning*, https://doi.org/10.1109/IROS55552.2023.10342516 — Karşı-olgusal katkıyla iş birlikçi çoklu İHA öğrenmesi. Örtüşme: öğrenilen uyarlanabilir izleme. Fark: burada geçmişe göre sürpriz, sınırlı ölçüm paylaşımı ve çağrıya cevap vermeme seçeneği incelenir.
- Kailas, Deolasee, Luo, Kim ve Sycara (2025), *Integrating Multi-Robot Adaptive Sampling and Informative Path Planning for Spatiotemporal Natural Environment Prediction*, https://doi.org/10.1109/ICRA55743.2025.11128099 — Uzay-zaman tahmini, yol uzunluğu kısıtı ve eşler arası iletişim. Örtüşme: zamansal tahminle örnekleme kararını bağlama (T02b, T02c).
- Ahmad vd. (2026), *DTSM: A UAV-Based Framework for Temporal Rice Stress Detection and Growth Analysis*, https://doi.org/10.1016/j.atech.2026.102141 — Çok tarihli İHA görüntülerinde stres değişimi ve kalıcılığı. Örtüşme: yeni değişim ile kalıcı stresin ayrılması. Uçuş içi karar veya çoklu drone yardımı özetin konusu değildir.

**Katkı ifadesi:** Temel tarama, komşu örnekleme, diğer drone'u çağırma ve zaman serisi kullanımı tek başına yeni değildir. Karşılaştırmalı deneyle sınanacak hipotez şudur: yardımın bedeli takımın taramadan bıraktığı yer olduğunda, geçmişe göre sürprizin değeri ile bu bedeli birlikte hesaba katan **seçici** cevap, sabit eşik ve her çağrıya gitme kurallarından belirli koşullarda daha iyidir. Bu koşulların dışında fark olmaması da geçerli bir sonuçtur.

**Bilimsel şeffaflık:** Bu projedeki tarımsal ortam, geçmiş uçuşlar ve sensörler sentetiktir. Bitki stresi doğrudan hastalık türünü belirlemez; NDVI/NDRE benzeri indeksler stres için dolaylı vekil olabilir. Gerçek drone uçuşu, multispektral kamera kalibrasyonu ve saha doğrulaması yapılmadıkça gerçek dünyada aynı başarının elde edileceği söylenmez. Özgün katkı ve performans iddiaları deney sonuçlarına göre değerlendirilir.

**Son hedef:** Sadece hareket eden iki drone göstermek ya da tek bir evrensel alarm eşiği bulmak değil; talep ve kabul olasılıklarının beklenen fayda, mesafe ve alternatif maliyetle nasıl değiştiğini ölçülebilir, tekrarlanabilir ve görsel olarak açıklanabilir biçimde ortaya koymak.

---

## 11. Revizyon kaydı

### 0.5 — 2026-12-30 — inceleme sensörü yalnız B'de

Kullanıcı kararıyla (D-054). T09'da özdeş drone'lar büyük gridde 121 çağrının hiçbirini kabul etmedi: bulanın yerinde incelemesi hep daha ucuzdu. Artık A yalnız tarar ve çağırır; B, çağrı ile ertelediği tarama arasında seçer. Ödül, batarya ve mesaj kuralları değişmedi. T09'un ölçümleri özdeş drone'larla yapılmıştır; `inspectors: [0, 1]` ile yinelenebilir. H3 bundan sonra yalnız B'nin Survey/Inspection seçimini sınar.

### 0.4 — 2026-12-29 — ortak çıkarlı takım oyunu

Kullanıcı kararıyla (D-042–D-044). Aşağıdaki kayıtlar tarihsel olarak korunur; çeliştiği yerde bu bölüm geçerlidir. Bu revizyonda yalnız belgeler değişti; ortam ve ödül kodu T08b–T08d'de değişecek.

| Konu | 0.3 | 0.4 |
|---|---|---|
| Ana soru | Hangi bilgi kendi görevinden feragat etmeye değer? | Hangi bilgi takımın tarama planını bozmaya değer? |
| Oyun | Genel toplamlı; `α G + β G_i − λ E_i` | Tam ortak ödül; genel toplamlı yalnız kontrol |
| Bölge | Sabit sahiplik | Yalnız başlangıç yönü |
| Yardımın bedeli | Yardım edenin bölgesinde kalan yer | Tarlada taranmadan kalan yer |
| Çağrı | Konum, sapma, olasılık | Ayrıca tetikleyen çekimin ölçümleri |
| Taranmamış yer | Yalnız kaçırılan bilgi (zayıf) | Uçuş sonunda, atlandıkça büyüyen ceza |
| Ana yöntem | L3 (ayrı getirili) | L2 (MAPPO) |
| H2, H5 | Ağırlık oranı; gönüllü yardım | Ceza/olay oranı; seçici cevap |

**Geçerliliği değişen sonuçlar:** T07 tablosu ve T08'in ödül sayıları eski ödül ve bölge kuralıyla ölçüldü; T08d'de yenilenir. Tarla, sensör, belief ve değişim modeli ölçümleri (T01–T03b) etkilenmez.

### 0.3 — 2026-12-28 — ek bütçe kalkar, yardımın bedeli kendi taramasıdır

Kullanıcı kararıyla (D-017–D-020). 0.2'nin aşağıdaki kaydı tarihsel olarak korunur; çeliştiği yerde bu bölüm geçerlidir.

| Konu | 0.2 | 0.3 |
|---|---|---|
| Ana soru | Sürpriz gözlem hangi koşulda yardımı değerli kılar? | Hangi bilgi kendi görevinden feragat edip yardım etmeye değer? |
| Enerji | Zorunlu rota + dönüş + rezerv + ek bütçe | Batarya = temel uçuş; rezerv ve ek bütçe yok |
| Sert kısıt | Tam tarama ve dönüş | Yalnız dönüş |
| Kapsama | Yalnız sahibinin taraması sayılır | Kim tararsa sayılır; tekrar kayıptır |
| Uçuşlar | Geçmiş + bugün | Sonu olmayan dizi, her aralıkta yeni anomali olabilir; rota eksikten başlar; episode tek uçuş |
| Geçmişin eksikleri | Rastgele yarım rota (D-011) | Geçmiş tam; eksikler oyundaki kararlardan doğar |
| T03 | Tek görev | T03a, T03b |

**Sonuçları etkilenen önceki ölçümler:** T02b ve T02c'deki örnek hata ve yakalama oranları eksik hücreli geçmişle ve eski öncüllerle ölçülmüştü; tekrarlanmadı. `belief` ve `change` öncülleri T03b'de sonu olmayan diziden yeniden hesaplandı (D-022).

### 0.2 — 2026-12-27 — araştırma sorusu ve T02 sonrası tasarım

**Kapsam:** Yalnızca bu dosya değişti. Kod, config, test ve karar günlüğü değişmedi; yeni karar onaylanmadı. Revizyon anında T00 ve T01 uygulanmış, test edilmiş ve onaylanmıştı (`docs/PROGRESS.md`); T02'ye ait kod yoktu. T02 ve sonrasındaki bütün teknik değerler öneridir.

**Korunanlar:** §0 protokolü ve onay kapıları, T00–T17 kimlikleri, D-001–D-007, T01 üreticisi ve tek günlü tekrar üretilebilirlik, IPPO / tam ortak MAPPO / ayrı getirili CTDE-PPO karşılaştırması, mevcut kaynakça.

| Konu | 0.1 | 0.2 |
|---|---|---|
| Ana soru | Teşvik ağırlığı iş birliğini nasıl etkiler? | Sürpriz gözlem hangi koşulda yardımı değerli kılar; ağırlıklar talep ve kabulü nasıl değiştirir? |
| Tarama | Öğrenilen kapsama | Zorunlu şerit rota garanti; seçim yalnız ek bütçede |
| Zaman | Tek gün | Kayıtlı geçmiş + bugünkü uçuş; öğrenme yalnız bugün |
| Ödül | Belirsizlik azalması | Karar riski azalması; eskisi kontrol (A3) |
| Deney gridi (tablo) | 40 × 30 önerisi | 80 × 60 (D-004) |
| T02 | Tek görev | T02a, T02b, T02c |
| İlk deney | B1, B2, L1–L3 | Öğrenmesiz 2 × 2, sonra çağrı kolları, sonra MARL |

**Kimlik eşleşmesi:** H1 → H1 (ölçüt çağrı/yardım koordinasyonu). H2 → H2 (talep ve kabul eklendi). H3 → H3 (yalnız ek bütçe, ölçüt ortak hata maliyeti). H4 ve H5 yeni. B2 → B2a, B2b, B2c. B0, B1, L1–L3, A1, A2 aynı kimlikle sürer; M, Ç, D1 ve A3 yeni.

**Henüz karara bağlanmayan varsayımlar** (onaylandıkça `docs/DECISIONS.md`'ye yeni D numarasıyla taşınır):

| ID | Varsayım | Karar yeri |
|---|---|---|
| V1 | Hücre başına bağımsız ölçüm, kırpılmamış Gauss gürültüsü | T02a — onaylandı (D-008) |
| V2 | Survey 3 × 3 / σ 0,15; Inspection 1 × 1 / σ 0,05 | T02a — onaylandı (D-009) |
| V3 | Geçmişsiz başlangıç öncülü ayrılmış seed kümesinden | T02a — onaylandı (D-010) |
| V4 | 3 geçmiş uçuş, 7 gün aralık, rota kaynaklı eksikler, dört eşit katsayılı senaryo türü, `q` | T02b — onaylandı (D-011–D-013) |
| V5 | Değişimde yerel Gauss karışımı, ilişki uzunluğu, 16 ölçüm sınırı | T02c — onaylandı (D-014–D-016) |
| V6 | Üsler, maliyetler, batarya, çakışma ve dönüş kuralı | T03a — onaylandı (D-017–D-020) |
| V7 | Bir adım mesaj gecikmesi; uçuş içi ön değerlendirme mümkün | T04 — gecikme onaylandı (D-024) |
| V8 | `δ`, `C_FN`, `C_FP`, `α`, `β`, `λ` | T06 — onaylandı (D-029, D-031) |
| V9 | Önce otomatik bildirim, sonra öğrenilen talep | T10/T13 |
| V10 | 2 × 2 matrisin T09 sonrasında pilot koşulması | T09 |

**Bilinen model riskleri:** Stres [0, 1] ile sınırlı ve yeni kötüleşme seyrek/sıçramalıdır; Gauss belief ikisini de yaklaşık temsil eder, bu yüzden `p` kalibrasyonu ayrı ölçülür. 48 ha'da temel uçuş 1138 adımdır (T03a); eğitim bütçesi T14'te D-004 koşuluyla birlikte yeniden değerlendirilir.
