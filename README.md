# AgriSwarm

**Adaptive Crop Health Monitoring with Cooperative Multi-Agent PPO** — araştırma prototipi.

İki multispektral drone'un, belirsizlik altında bitki sağlığı haritalaması, görev paylaşımı ve
adaptif tarama kararlarını öğrenmesini ortak çıkarlı bir takım problemi olarak modelleyen bir MARL
(CTDE, MAPPO) projesi. Yol haritası 0.4 ile genel toplamlı oyundan ortak ödüle geçildi;
taranmamış yer cezası ve gerçek olay hücresi ağırlığı eklendi (T08c).

> **Durum:** T11 — sentetik tarla, sensör, belief haritası, geçmişten başlangıç tahmini, sürpriz/değişim modeli, drone hareketi, uçuştan uçuşa ilerleyen tarla, yerel gözlem, yardım çağrısı, yalnız B'de inceleme sensörü, PettingZoo ortamı, ortak takım ödülü, öğrenmesiz üç baseline, kayıttan oynayan HTML replay, actor/critic ağları ve tek bir PPO güncellemesi. Henüz eğitim döngüsü veya öğrenmiş politika yoktur;
> herhangi bir sonuç iddiası bulunmaz. Ortam ve sensörler sentetiktir.

Plan ve çalışma protokolü: [`AgriSwarm_PROJECT_ROADMAP.md`](AgriSwarm_PROJECT_ROADMAP.md) ·
Kararlar: [`docs/DECISIONS.md`](docs/DECISIONS.md) · İlerleme: [`docs/PROGRESS.md`](docs/PROGRESS.md)

## Kurulum (Windows, Python 3.12, CPU)

```powershell
# uv ile (önerilen)
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"

# veya standart venv + pip
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Doğrulanmış tam sürümler `requirements-lock.txt` içindedir.

## Testler

```powershell
$env:OPENBLAS_NUM_THREADS = 1   # test dosyaları paralel çalışırken önemli
.venv\Scripts\python.exe -m pytest
```

## Tarla haritasını görselleştirme (T01)

```powershell
.venv\Scripts\python.exe scripts\plot_field.py --config configs\experiment.yaml --seed 42
```

PNG `outputs/` altına yazılır (git dışı). Harita simülatörün gizli gerçekliğidir; yalnızca debug/değerlendirme içindir.

## Ölçüm ve belief haritasını görselleştirme (T02a)

```powershell
.venv\Scripts\python.exe scripts\plot_belief.py --config configs\experiment.yaml --seed 42
```

## Geçmişten bugünün tahminini görselleştirme (T02b)

```powershell
.venv\Scripts\python.exe scripts\plot_forecast.py --config configs\experiment.yaml --seed 42
```

## Sürpriz ve değişim tahminini görselleştirme (T02c)

```powershell
.venv\Scripts\python.exe scripts\plot_change.py --config configs\experiment.yaml --seed 42
```

## Temel uçuş ve örnek yardım uçuşu (T03a)

```powershell
.venv\Scripts\python.exe scripts\plot_flight.py --config configs\experiment.yaml
```

## Uçuş dizisi: eksik kalan ve telafi edilen hücreler (T03b)

```powershell
.venv\Scripts\python.exe scripts\plot_season.py --config configs\experiment.yaml --seed 42
```

## Çağrı: hangi drone ne biliyor? (T04)

```powershell
.venv\Scripts\python.exe scripts\plot_call.py --config configs\experiment.yaml --seed 44
```

## Kısa terminal rollout (T05)

```powershell
.venv\Scripts\python.exe scripts\rollout.py --config configs\debug.yaml --seed 1 --steps 10
```

## Yardım örnekleri ve ödül bileşenleri (T06)

```powershell
.venv\Scripts\python.exe scripts\show_reward.py --config configs\experiment.yaml --seed 100000 --flights 5
```

Ana ödül gizli gerçeği kullanır; bu yüzden yalnız simülasyonda hesaplanabilir ve drone'ların girdisine girmez.

## Baseline karşılaştırması (T07)

```powershell
$env:OPENBLAS_NUM_THREADS = 1
.venv\Scripts\python.exe scripts\compare_baselines.py --config configs\experiment.yaml --fields 4 --flights 2
```

Yaklaşık 1–2 dakika sürer.

## Uçuş replay'i: B yardıma gider / gitmez (T08)

```powershell
.venv\Scripts\python.exe scripts\demo_help.py --config configs\experiment.yaml --seed 44
start outputs\help_experiment_s44.html
```

Senaryo elle yazılmıştır, politika değildir. Kaydedilmiş uçuştan HTML'i yeniden üretmek için:

```powershell
.venv\Scripts\python.exe -m agriswarm.visualization --episode outputs\help_experiment_s44.json
```

## Eğitilmemiş ağlar: şema, bir karar anı ve tam uçuş (T10)

```powershell
.venv\Scripts\python.exe scripts\show_networks.py --config configs\experiment.yaml --seed 110001 --step 100
```

## Uçuş kaydı ve tek bir PPO güncellemesi (T11)

```powershell
.venv\Scripts\python.exe scripts\show_ppo.py --config configs\debug.yaml --seed 120000
```

Tek güncelleme öğrenme kanıtı değildir; eğitim döngüsü T12'dedir.

Diğer komutlar (`evaluate`, `train`) ilgili görevlerde uygulanıp doğrulandıkça buraya eklenecek.
