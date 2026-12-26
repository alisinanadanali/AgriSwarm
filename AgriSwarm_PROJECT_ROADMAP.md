# AgriSwarm — Iteratif Araştırma ve Geliştirme Roadmap'i

> **Proje:** Adaptive Crop Health Monitoring with General-Sum Multi-Agent PPO  
> **Sürüm:** 0.1 — araştırma taslağı  
> **Amaç:** İki multispektral drone'un belirsizlik altında bitki sağlığı haritalaması, görev paylaşımı ve adaptif tarama kararlarını öğrenmesini modellemek.  
> **Yaklaşım:** General-sum stokastik oyun, CTDE, etmene özgü ödüller ve merkezi critic'ler içeren MAPPO varyantı.  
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

İki farklı sorumluluk bölgesine atanmış, multispektral algılama yeteneğine sahip otonom drone aynı tarım arazisinde çalışır. Hem arazinin ortak sağlık haritasını tamamlamak hem de kendi bölgesindeki görev başarısını ve enerji maliyetini yönetmek isterler.

Drone'lar gerçek bitki sağlığını başlangıçta bilmez. Ölçümlerinden belirsizliği azaltacak bir **belief map** (tahmin ve güven haritası) oluşturur; geniş alanlı tarama ile detaylı inceleme arasında karar verirler. Diğer drone'un görev bölgesine yardım etmeleri mümkündür, zorunlu değildir.

**Araştırma sorusu:** Ortak ve bireysel teşviklerin ağırlığı, kısmi gözlem altında öğrenen drone'ların iş birliği, görev paylaşımı, bilgi edinme stratejileri ve toplam sistem performansını nasıl etkiler?

**Hipotezler — kanıtlanacak sonuç değil:**

- H1 — CTDE kullanımı, eşdeğer bağımsız öğrenme (IPPO) yaklaşımına göre koordinasyonu iyileştirebilir.
- H2 — Ortak/bireysel teşvik oranı değiştikçe karşılıklı yardım, mükerrer tarama ve bölgesel görev başarısı değişebilir.
- H3 — Öğrenilmiş Survey/Inspection seçimi, sabit tarama moduna kıyasla enerji başına daha fazla doğrulanabilir bilgi kazanımı sağlayabilir.

**MVP kapsamı:** 2D, ayrık grid, tam iki drone, sentetik bitki stres haritası, basit sensör ölçüm modeli, ayrık hareket/ölçüm eylemleri, sınırlı görev süresi ve batarya, yerel gözlem ve ayrı ödüller. Bitki sağlığı, bir uçuş görevi sırasında sabit kabul edilir.

**MVP dışı:** Gerçek drone kontrolü, fiziksel uçuş doğrulaması, gerçek hastalık teşhisi, gerçek kamera kalibrasyonu, sürekli kontrol, gerçek zamanlı telemetri, 3D uçuş motoru, çok günlü bitki gelişimi. Bunlar MVP'nin sonuçları değerlendirilmeden eklenmez.

---

## 2. Teknik tasarım — karar bekleyen başlangıç önerileri

| Alan | Önerilen başlangıç | İlk karar noktası |
|---|---|---|
| İsim | AgriSwarm | T00 |
| Dil / ML | Python + NumPy + PyTorch | T00 |
| Ortam arayüzü | PettingZoo Parallel API | T00/T05 |
| Harita | 40 × 30 grid, 10 m/hücre, 12 ha (debug: daha küçük grid) | T01 |
| Sağlık durumu | Normalize edilmiş sentetik stres değişkeni; 0 sağlıklı, 1 maksimum stres | T01 |
| Stres deseni | Mekânsal kümeler, farklı şiddet ve rastgele konum | T01 |
| Bölge | İki sorumluluk bölgesi; sınır geçişi serbest | T01 |
| Kamera | İki ölçüm modu; kaba/geniş ve detaylı/dar; farklı gürültü | T02 |
| Ölçüm modeli | İlk aşamada sentetik indeks/severity proxy, sonra Red/NIR/Red Edge opsiyonu | T02 |
| Uçuş | Ayrık hareket + ölçüm; iki etmen eşzamanlı karar verir | T03 |
| Enerji / zaman | Normalize batarya, mod bazlı maliyet, güvenli dönüş kontrolü | T03 |
| Bilgi | Yerel belief ve seçilmiş mesajlar; merkezi state yalnızca eğitimde | T04 |
| Öğrenme | Ayrı actor ve merkezi value critic'ler ile PPO | T10 |
| Görselleştirme | Önce Matplotlib/animasyon; web arayüzü sonra | T08/T15 |

Bir değer onaylandığında `configs/` içindeki yapılandırmaya ve karar günlüğüne yazılır. Testlerde küçük grid ve kısa görev; araştırma çalıştırmalarında ayrı konfigürasyon kullanılır. Gerçek uçuş menzili ya da tarama hassasiyeti iddiası yoktur.

### State, observation, action ayrımı

- **Gizli gerçeklik (simülatör):** Sağlık/stres haritası, ortam koşulları, konumlar, bataryalar ve fiziksel durum.
- **Belief map:** Yalnızca toplanmış ölçümlerden tahmin edilen stres, belirsizlik ve ziyaret bilgisi. Birleşme/iletişim kuralları açıkça tanımlanır.
- **Local observation oᵢ:** Drone'un kendi konumu, bataryası, kalan süre, yerel belief bilgisi ve izin verilen mesajlar. Gizli gerçek sağlık haritası, gelecekteki ölçümler veya diğer drone'un gizli bilgileri actor'a verilmez.
- **Centralized training state s:** İki etmenin gözlemleri/izinli birleşik belief ve görev durumu. İlk sürümde critic'e de gerçek stres haritası verilmemesi önerilir; daha sonra ayrı privileged-critic ablasyonu yapılabilir. Execution'da critic kullanılmaz.
- **Action mask:** Sınırlar, batarya, güvenli dönüş ve seçilen çarpışma kuralıyla geçerliliği hesaplanır. Maskenin gizli gerçeklik kullanmamasını test et.

### Ödül taslağı

Genel toplamlı oyun için ayrı ödüller:

```math
r_i(t) = alpha * delta_I_global(t)
       + beta  * delta_I_zone_i(t)
       - lambda_e * energy_i(t)
       - lambda_p * penalty_i(t)
```

- `delta_I_global`: Ortak belief haritasındaki normalize edilmiş belirsizlik azalması.
- `delta_I_zone_i`: Etmenin sorumluluk alanındaki bilgi kazanımı. İlk öneri: katkıyı hangi drone yaparsa yapsın, bölgenin başarısı sahibine fayda sağlar. Böylece yardım ve bedavacılık davranışları analiz edilebilir.
- `energy_i`: Etmenin kendi hareket ve tarama maliyeti.
- `penalty_i`: Onaylanmış görev hedefi, süre veya geçersiz eylem için tanımlı ceza. Güvenli dönüş gibi sert kısıtları yalnız cezaya bırakma.
- Ortak bilgi kazanımı bir adımda bir kez hesaplanır; iki drone'un eşzamanlı ölçümleri aynı belirsizlik azalmasını iki kez üretmez. Aynı ortak ödül bileşeni iki drone'un hedefinde bulunabilir.
- Ölçekleri normalize et. Her bileşeni ayrı logla. Başlangıçta ağırlıklar öneri olarak sunulur; kullanıcı onayından sonra config'e yazılır.

Tam iş birlikçi kontrol deneyinde **tek bir ortak ödül** kullanılacak: ortak bilgi kazanımı eksi toplam enerji ve ortak görev maliyetleri, iki drone'a da aynı şekilde verilecek. Yalnızca `alpha` değerini büyütmek, bireysel enerji maliyeti varlığında otomatik olarak tam iş birlikçi oyun yaratmaz.

Gerçek sağlık haritası tespit doğruluğu ve harita hatası hesaplarında **değerlendirme** için kullanılır. Ölçüm güveninin haksız büyümesini (ör. tekrar tekrar aynı hücreyi ölçerek ödül toplama) engellemek için bilgi kazanımının doygunluğu ve belirsizlik kalibrasyonu test edilir.

### Algoritma notu

Orijinal MAPPO, iş birlikçi çok etmenli deneylerdeki PPO yaklaşımını inceler. Bu proje ayrı getiriler, actor'lar ve centralized value critic'ler kullanan **general-sum MAPPO varyantıdır**; kendiliğinden Nash dengesi garantisi iddia edilmez. Her actor kendi avantaj tahmini ile PPO clipped objective üzerinden güncellenir. Her critic ilgili etmenin iskonto edilmiş getirisini tahmin eder.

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
│   │   ├── sensor.py         # ölçüm ve belief güncellemesi
│   │   ├── drone.py          # hareket, batarya, süre
│   │   ├── observation.py   # actor/critic bilgi ayrımı
│   │   ├── reward.py         # bileşenler ve teşvik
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

#### [ ] T00 — Ortam kontrolü ve proje sözleşmesi
- **Sor:** Python/venv tercihi ve donanım durumu? Proje adı AgriSwarm olarak kalsın mı? Kütüphane tercihi PettingZoo/PyTorch uygun mu?
- **Kod:** Mevcut dizini incele; gerekli minimum paket ve yapılandırmayı, README başlangıcını, karar/ilerleme günlüklerini hazırla.
- **Doğrula:** Temiz import ve test çalıştırma; Git durumu; dosya yolları. Paket yüklemeye izin gerekip gerekmediğini açıkla.
- **İnceleme:** Kullanıcıya proje yapısını göster, faz I onayı al.

#### [ ] T01 — Sentetik tarla ve gerçek sağlık haritası
- **Sor:** Grid ölçüsü ve hücre boyutu? Stres bölgesi sayısı/şiddeti? İki sorumluluk bölgesi nasıl ayrılmalı?
- **Kod:** Seed kontrollü mekânsal stres kümeleri ve bölge maskesi üret; debug ve deney config'ine ayır.
- **Doğrula:** Aynı seed aynı haritayı, farklı seed farklı haritaları üretsin; değer aralığı ve etmen bölgesi maskeleri geçerli olsun.
- **İnceleme:** Örnek PNG/terminal çıktısı; ilk bitki sağlık haritasının mantığını anlat.

#### [ ] T02 — Multispektral sensör ve belief map
- **Sor:** İlk model tek sentetik stres indeksi mi, NDVI/NDRE proxy'leri mi? Survey ve Inspection footprint, gürültü ve ölçüm doğruluğu nasıl farklılaşsın?
- **Kod:** Gizli sağlık haritasından gürültülü ölçüm üret; ölçümlerle tahmin/belirsizlik güncelle. Başlangıçta basit, açıklanabilir precision update uygun.
- **Doğrula:** Ölçüm dışında gizli bilgi sızmasın; daha hassas modun varyansı daha düşük; tekrarlı ölçümde bilgi kazanımı azalsın; seed tekrar üretilebilir olsun.
- **İnceleme:** Aynı hücrede iki modun ölçüm örneklerini, tahmin/belirsizlik grafiğini göster. Bu modelin fiziksel kalibrasyon olmadığını belirt.

#### [ ] T03 — Drone hareketi, batarya ve güvenlik
- **Sor:** Başlangıç konumları/üsler? Eylem ve zaman modeli (sabit timestep + maliyet mi)? Batarya rezervi ve çarpışma çözüm kuralı?
- **Kod:** N/S/E/W, Survey, Inspection, Wait, Return gibi ayrık eylemleri yapılandır. Dönüş kuralı, sınırlar ve batarya maliyetini açıkça tanımla; eşzamanlı hareket çakışmalarını belirlenmiş kuralla çöz.
- **Doğrula:** Grid dışına çıkılmaz; batarya maliyeti doğru; maskeler tutarlı; izinli hareket güvenli dönüş rezervini ihlal etmez; eşzamanlı eylem testi geçer.
- **İnceleme:** Basit elle verilmiş rota ve adım bazlı batarya tablosu göster.

#### [ ] T04 — Local observation ve iletişim
- **Sor:** Drone'lar ölçüm/tarama bilgisini anlık mı, gecikmeli mi, hiç mi paylaşsın? Diğer etmenin hangi bilgilerini görebilsin? Yerel pencere boyutu?
- **Kod:** Actor gözlemi, merkezi eğitim state'i, mesaj/harita paylaşım kuralları ve normalizasyonu ayrıştır. İlk öneri: sınırlı mesaj + yerel belief, global critic girdisi ayrı.
- **Doğrula:** Tensor boyutları sabit; gizli harita actor girdisine sızmıyor; aynı izinli gözlemlere sahip iki farklı gizli gerçeklik eş actor girdisi üretiyor.
- **İnceleme:** Tek episode adımındaki iki drone observation ve merkezi state örneğini kıyasla.

#### [ ] T05 — Multi-agent ortam API'si
- **Sor:** Görev bitişi: maksimum adım, hedef belirsizlik/kapsama eşiği veya iki drone'un dönüşü? Bataryası biten drone'un episode davranışı?
- **Kod:** `reset(seed)`, eşzamanlı `step(actions)`, observations, rewards, terminations, truncations, infos ve state arayüzlerini kur. Bu görevde ödül için açıkça etiketlenmiş geçici bileşen kullanılabilir.
- **Doğrula:** Seçilen API'nin uygunluk testleri (PettingZoo ise parallel API testleri), deterministic replay, terminal/truncation ayrımı ve geçersiz eylem durumları.
- **İnceleme:** İki drone ile 10 adımlık okunabilir terminal rollout.

### Faz II — Teşvikleri ve simülasyonu görünür yap

#### [ ] T06 — General-sum ödül fonksiyonu
- **Sor:** Ortak/bölgesel bilgi kazancı ağırlıkları? Bireysel enerji ve görev cezası ölçekleri? Yardım katkısını bölge sahibi mi, ölçümü yapan mı almalı?
- **Kod:** Ödül fonksiyonunu merkezi ortamdan ayrı, saf ve test edilebilir biçimde yaz; bireysel ve ortak ödül modları tanımla.
- **Doğrula:** Elle hesaplanabilir bir örnek; r_A ≠ r_B olabilsin ve toplam ödül sabit olmak zorunda olmasın; tekrarlı taramada azalan kazanç; çifte sayım yok.
- **İnceleme:** A'nın B'ye yardım ettiği/etmediği iki kısa senaryoda ödül bileşenlerini göster.

#### [ ] T07 — Random ve sabit rota baseline'ları
- **Sor:** Sabit rota nasıl oluşturulsun (lawnmower/paralel şerit)? Baseline'lar hangi izinli bilgileri kullansın?
- **Kod:** Maskeli random ve sabit rota politikalarını tamamla; ortak başlangıç koşullarında çalıştır.
- **Doğrula:** Aynı seed/config; yasak eylemler engellenir; episode hatasız biter; metrikler kaydedilir.
- **İnceleme:** İki baseline'ın rota ve batarya karşılaştırması. Bu henüz MARL sonucu değildir.

#### [ ] T08 — İzlenebilir görev animasyonu (ilk demo)
- **Sor:** Önce terminal/Matplotlib animasyonu mu, HTML replay mi? Hangi bilgi katmanları gösterilsin?
- **Kod:** Oynatma sırasında gizli gerçek harita (debug), iki drone'un keşfettiği harita, belirsizlik, rotalar, batarya, mod ve ödül bileşenlerini ayrı görselleştir. Baseline replay'i dosyadan oynat.
- **Doğrula:** Replay aynı kaydedilmiş episode'u yeniden canlandırsın; gizli harita yalnız gözlemci/debug katmanında.
- **İnceleme:** Kullanıcıya ilk çalışır demo ve görsel kontrol için onay noktası sun.

#### [ ] T09 — Belirsizlik odaklı sezgisel politika
- **Sor:** Skor yalnız beklenen bilgi kazanımı mı, mesafe/enerji ve bölgesel öncelik de olsun mu? Hangi mod seçim kuralı?
- **Kod:** İzinli belief üzerinden greedy information-gain/energy politikası; gerekiyorsa çakışmayı azaltan açık görev paylaşımı kuralı.
- **Doğrula:** Gizli haritaya erişmesin; aynı seed ve görev bütçesiyle T07 karşılaştırması.
- **İnceleme:** Sezgisel politikanın karar hesabını adım bazında anlat.

### Faz III — MARL'yi küçük parçalarla inşa et

#### [ ] T10 — Actor/critic ağları ve model sözleşmesi
- **Sor:** MLP ile mi başlayalım, harita için CNN gerekli mi? Actor'lar ayrı ağlar mı? Critic'ler ayrı mı, iki çıkışlı ortak omurga mı?
- **Kod:** Actor logits + geçerli eylem maskesi; her etmenin kendi ödülünü tahmin eden centralized critic. İlk öneri: ayrı, küçük MLP'ler; daha sonra paylaşımlı ağ ablasyonu.
- **Doğrula:** Batch/tensor boyutu, maskelenmiş olasılık, value çıktısı, finite değer/gradient; execution sadece actor ile çalışabilsin.
- **İnceleme:** Ağ şeması, parametre sayısı ve tek forward-pass çıktısı.

#### [ ] T11 — Rollout buffer, GAE ve PPO
- **Sor:** GAE (`gamma`, `lambda`), rollout uzunluğu, clipping, entropy ve value loss ağırlıkları için başlangıç değerleri?
- **Kod:** Etmen kimliği korunarak observation/action/reward/log-prob/value/mask/done sakla. Etmene özgü GAE ve PPO policy + value update yaz.
- **Doğrula:** Küçük elle hesaplanmış return/GAE örneği; gerçek terminal ile time-limit truncation bootstrap ayrımı; clipped objective; log-prob oranı ve gradient testleri; maskeler rollout ve update'te tutarlı.
- **İnceleme:** Merkezileştirilmiş critic ile yerel actor güncellemesini ve tensor akışını formüllerle açıkla.

#### [ ] T12 — Training loop ve ilk smoke run
- **Sor:** İlk deney CPU mu GPU mu? Kısa smoke eğitim bütçesi ve checkpoint sıklığı? Loglama yöntemi?
- **Kod:** Seed, config, rollout, optimizer, checkpoint ve log döngüsü; her agent reward bileşenleri ayrı kaydedilir.
- **Doğrula:** Birkaç kısa rollout/update tamamlanır; loss/gradient finite; checkpoint yükleme ve actor-only replay çalışır. Uzun eğitime geçilmez.
- **İnceleme:** Gerçek smoke run logları. Birkaç update'in başarısını öğrenme kanıtı olarak sunma.

#### [ ] T13 — IPPO ve tamamen ortak ödüllü MAPPO kontrolleri
- **Sor:** Karşılaştırma için ağ boyutu ve bütçe nasıl eşitlensin? Genel toplamlı ve team reward deneyleri için config'ler nasıl ayrıştırılsın?
- **Kod:** Aynı ortam ve PPO altyapısında IPPO local critic seçeneği ve tam ortak ödüllü MAPPO kontrolü; general-sum CTDE mevcut kalır.
- **Doğrula:** IPPO critic global state'i kullanmaz; team reward iki etmen için gerçekten eşit; etmene özgü getiri değerlendirmeleri ayrıştırılmış.
- **İnceleme:** Algoritma farklarının tablo ve küçük smoke run ile açıklaması.

### Faz IV — Bilimsel deney ve sonuç analizi

#### [ ] T14 — Deney protokolünü dondur
- **Sor:** Eğitim seed sayısı, held-out haritalar ve sensor-noise seviyeleri? Teşvik sweep değerleri? Adil sample bütçesi?
- **Kod:** Deney manifesti, sabit değerlendirme seed'leri, config snapshot, ortak sistem/etmen metrikleri ve görselleştirme komutları. Kısa eğitim koşullarını debug'dan ayır.
- **Doğrula:** Train/validation/test haritaları ayrı; karşılaştırma için aynı held-out senaryolar, aynı çevre adım bütçesi ve aynı metrik tanımı; loglar tekrarlanabilir.
- **İnceleme:** Kullanıcı uzun koşunun planını ve kaynak maliyetini onaylar. İlk smoke değerlendirmelerinden sonra protokolü güncellemek gerekirse bunu açıkça kaydet.

#### [ ] T15 — Kontrollü eğitim, değerlendirme ve ablasyonlar
- **Sor:** Hangi deney önce koşulsun? Uzun koşu süre/GPU bütçesi? Hangi başarısızlık eşiğinde duralım?
- **Kod:** Onaylanan çalıştırmaları yürüt; gerçek metriklerle karşılaştırma grafikleri ve seed bazlı sonuç tabloları üret.
- **Doğrula:** Başarılı ve başarısız koşular kayıtlı, checkpoint/config/seed ile izlenebilir; dağılımlar raporlanır; sonuç yoksa hipotez doğrulanmış denmez.
- **İnceleme:** Kullanıcı ile öğrenme eğrileri, başarısızlık davranışları, teşvik dengesi ve sınırlamaları yorumla. Gerekirse bağımsız, küçük revizyon görevi ekle.

### Faz V — Portföy ve yeniden üretilebilirlik

#### [ ] T16 — Replay ve araştırma dashboard'u
- **Sor:** Yerel araştırma arayüzü mü, tek HTML demo mu? Hangi algoritmalar yan yana olsun? Görsel estetik?
- **Kod:** Gerçek çalıştırma çıktılarıyla görev replay'i, harita katmanları, rota, batarya, mod seçimi, policy olasılıkları, ödül bileşenleri ve karşılaştırma.
- **Doğrula:** Replay sonuçları loglarla aynı; örnek animasyonlar ve gerçek deney sonuçları açıkça etiketli; çalıştırma hataları raporlanır.
- **İnceleme:** Kullanıcı görsel demo ve metrikleri onaylar.

#### [ ] T17 — GitHub araştırma paketi ve LinkedIn hikâyesi
- **Sor:** Repo adı/açıklaması, lisans, paylaşılacak dosyalar ve LinkedIn dili? GitHub paylaşımı kamuya açık mı, özel mi?
- **Kod:** README (problem, matematiksel model, mimari, kurulum, train/eval/replay komutları, doğrulanmış sonuçlar, sınırlamalar), küçük demo medyası, config'ler, testler ve kaynakça. Büyük çıktıları ve gizli bilgileri dışarıda bırak; bağımlılık/lisans uyumluluğunu kontrol et.
- **Doğrula:** Temiz kurulum yönergesiyle smoke run ve test; Markdown ve bağlantılar; sonuçlar gerçek çıktı ile uyumlu.
- **İnceleme:** Kullanıcı GitHub push/yayın ve LinkedIn paylaşım taslağını ayrı ayrı onaylar. Açık onay olmadan commit/push veya paylaşım yapma.

---

## 5. Deney matrisi (T14'te kesinleştirilecek)

| ID | Politika | Critic | Ödül | Amaç |
|---|---|---|---|---|
| B0 | Maskeli random | Yok | Metrik amaçlı | Asgari kontrol |
| B1 | Sabit rota | Yok | Metrik amaçlı | Geleneksel tarama |
| B2 | Belief-based heuristic | Yok | Metrik amaçlı | Öğrenmesiz aktif algılama |
| L1 | IPPO | Local | Bireysel/general-sum | Bağımsız öğrenme kontrolü |
| L2 | MAPPO | Centralized | Tam ortak | İş birlikçi kontrol |
| L3 | General-sum MAPPO | Centralized, etmene özgü | Ortak + bireysel | Ana yöntem |
| A1 | L3 | Aynı | Teşvik ağırlığı sweep | H2 |
| A2 | L3 | Aynı | Aynı | Adaptif modların kapatılması (H3) |

**Önerilen teşvik ablasyonu:** Ortak/bölgesel bilgi bileşenlerinin ağırlıklarını, toplam ölçeği karşılaştırılabilir tutarak düşük/orta/yüksek ortak fayda senaryolarında değiştir. Bireysel enerji ağırlığını ayrı deneyde incele. Sweep sayısı eğitim bütçesine göre onaylanır.

**Sensör ve genelleme:** Eğitimde görülmeyen hotspot haritaları, farklı ölçüm gürültüsü, farklı başlangıç bataryaları. Rüzgâr benzeri maliyet değişimi veya iletişim gecikmesi daha sonra tek değişkenli stres testi olarak eklenebilir.

**Minimal ilk araştırma koşusu:** B1, B2, L1, L2, L3; ardından kaynak uygunsa B0 ve ablasyonlar. İlk smoke run'u bilimsel karşılaştırma sayma.

**Tekrarlanabilirlik:** Seed'ler önceden seçilir; örneğin 3 seed pilot, nihai koşular için bütçe elverirse 5–10 bağımsız eğitim seed'i. Ortalama, dağılım ve belirsizlik raporlanır. RL koşuları aynı çevre etkileşim bütçesiyle karşılaştırılır; aynı held-out haritalar ve görev kısıtları kullanılır.

---

## 6. Başarı metrikleri

| Grup | Metrik | Açıklama |
|---|---|---|
| Sağlık | Stress recall / precision / yanlış alarm | Simülatör ground truth ve dondurulmuş karar eşiği; görülmemiş hücreleri nasıl değerlendireceğini önceden tanımla. |
| Harita | MAE/RMSE ve kalibrasyon | Harita hatasını gözlemlenmiş ve tüm alan için ayrı raporla; görülmemiş hücrelerde prior kullan. |
| Bilgi | Toplam belirsizlik azalması | Ortak belief üzerinden, çifte sayım olmadan. |
| Görev | Kapsama, bölgesel başarı, dönüş | Her drone ve tüm arazi için; güvenli dönüş başarısı ayrı. |
| Enerji | Toplam/bireysel tüketim, bilgi/enerji | Tüketim birimi ve model varsayımı açık olmalı. |
| İş birliği | Diğer bölgeye yardım ve doğrulanabilir katkı | Bölge sınırını geçmek tek başına başarılı yardım sayılmaz. |
| Verim | Mükerrer tarama ve görev adımı | Yararlı detaylı incelemeyi gereksiz tekrardan ayır. |
| Öğrenme | Return, loss, entropy, KL, clip fraction | Eğitim göstergeleri, görev performansının yerine geçmez. |

Ödül yapıları farklı modellerde aynı olmayabilir. **Model karşılaştırmasının ana metrikleri ortak, ödülden bağımsız görev metrikleri olmalıdır.** Episode return'u sadece aynı ödül tanımı içinde doğrudan kıyasla.

Marjinal bilgi kazanımı ve bölge katkısı gibi metriklerin tanımını T06/T14 sırasında matematiksel olarak sabitle. Sadece ortalama performansı değil, seed/senaryo bazlı değişkenliği ve güvenlik ihlallerini de göster.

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

Her komut ilgili görevde geliştirildikten sonra gerçek örneklerle README'ye girer. Aşağıdakiler hedef sözleşmedir; şu an çalıştıkları iddiası yoktur.

```bash
# Kurulum (T00 ile kesinleşecek)
python -m venv .venv
python -m pip install -e ".[dev]"

# Unit/integration testleri
python -m pytest -q

# İlk ortam kontrolü ve baseline (T05–T09)
python -m agriswarm.evaluate --config configs/debug.yaml --policy lawnmower --seed 42

# Kısa eğitim (T12)
python -m agriswarm.train --config configs/debug.yaml --algorithm gs_mappo --seed 42

# Dondurulmuş bilimsel deney (T14–T15, açık onaydan sonra)
python -m agriswarm.train --config configs/experiment.yaml --algorithm gs_mappo --seed 42
python -m agriswarm.evaluate --config configs/experiment.yaml --policy gs_mappo --checkpoint <path> --seed 1001

# Kaydedilmiş episode (T08/T16)
python -m agriswarm.visualization --episode <episode.json>
```

Not: Venv etkinleştirme komutu işletim sistemine göre değişir; kesin komut T00'da seçilir. Placeholder yollar gerçek çalıştırma çıktısı ile değiştirilmelidir.

---

## 9. İlk oturuma hazır soru seti

T00'da kullanıcıya yalnızca şu üç kararı sor:

1. **Teknoloji:** Python + NumPy + PyTorch + PettingZoo ve başlangıçta Matplotlib tabanlı simülasyon uygun mu, yoksa farklı bir geliştirme ekosistemi mi tercih ediyorsun?
2. **Uygulama ortamı:** Hangi işletim sisteminde ve hangi Python/CPU/GPU donanımıyla çalışacağız? Mevcut bir Git deposu varsa onu koruyalım mı, yeni repo mu açalım?
3. **İsim:** AgriSwarm kalsın mı, başka bir araştırma projesi adı mı seçelim?

Ardından **bekle**. T01'in grid ve stres haritası kararları T00 tamamlanmadan sorulmaz; tüm parametreleri ilk turda toplama.

---

## 10. Akademik kaynak başlangıç noktaları ve sınırlamalar

- Yu et al. (2022), *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games*: https://arxiv.org/abs/2103.01955 — CTDE ve PPO tabanlı cooperatif kontrol için referans.
- MAPPO resmi referans kodu: https://github.com/marlbenchmark/on-policy — uygulama karşılaştırması için; projeye kod alınması gerekirse lisans ve atıf koşulları kontrol edilir.
- PettingZoo: https://pettingzoo.farama.org/ — çok etmenli ortam arayüzü için resmi dokümantasyon; kullanılan sürümle uyumluluk kurulum sırasında kontrol edilir.

**Bilimsel şeffaflık:** Bu projedeki tarımsal ortam ve sensörler başlangıçta sentetiktir. Bitki stresi doğrudan hastalık türünü belirlemez; NDVI/NDRE benzeri indeksler stres için dolaylı vekil olabilir. Gerçek drone uçuşu, multispektral kamera kalibrasyonu ve saha doğrulaması yapılmadıkça gerçek dünyada aynı başarının elde edileceği söylenmez. MAPPO yaklaşımı genel toplamlı oyuna uyarlanacaktır; özgün katkı ve performans iddiaları deney sonuçlarına göre değerlendirilir.

**Son hedef:** Sadece hareket eden iki drone göstermek değil; hangi ilkelere göre hareket eden iki etmenin, hangi koşullarda iş birliğini öğrendiğini ölçülebilir, tekrarlanabilir ve görsel olarak açıklanabilir biçimde ortaya koymak.
