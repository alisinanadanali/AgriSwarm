"""T04 inceleme çıktısı: çağrı öncesi, sırası ve sonrasında kim ne biliyor?

İki drone da temel uçuşu izler; yardım veya politika yoktur. A'nın çağrı kuralı yalnız
gösterim içindir: olay olasılığı 0,9'u geçen ilk pozitif sürprizde bir kez çağırır.

Kullanım:
    python scripts/plot_call.py --config configs/experiment.yaml --seed 42
"""

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_flight import fly

from agriswarm.config import load_config
from agriswarm.env.belief import BeliefConfig
from agriswarm.env.change import ChangeConfig
from agriswarm.env.drone import DroneConfig, Flight, follow, home_tasks
from agriswarm.env.field import FieldConfig
from agriswarm.env.forecast import FlightMemory
from agriswarm.env.observation import CENTRAL_LAYERS, VECTOR_FIELDS, ObservationConfig, TeamInfo
from agriswarm.env.scenario import ScenarioConfig, Season
from agriswarm.env.sensor import SURVEY, SensorConfig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--past", type=int, default=3, help="önceki temel uçuş sayısı")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    raw = load_config(args.config)
    fc, sensor = FieldConfig.from_dict(raw["field"]), SensorConfig.from_dict(raw["sensor"])
    dc, shape, fp = DroneConfig.from_dict(raw["drone"]), (fc.height, fc.width), sensor.footprint[SURVEY]
    home = [home_tasks(*shape, i, fp) for i in (0, 1)]
    season = Season(ScenarioConfig.from_dict(raw["scenario"]), fc, args.seed)
    memory = FlightMemory(shape, BeliefConfig.from_dict(raw["belief"]), float(raw["belief"]["process_var_per_day"]))
    for f in range(args.past):
        shots = fly(Flight(*shape, dc, fp), home)["shots"]
        memory.absorb(f, season.day, [o for s in shots for o in season.observe(sensor, **s._asdict())])
        season.advance()

    flight = Flight(*shape, dc, fp)
    info = TeamInfo(flight, season.flight, memory.forecast(season.day), memory.missed,
                    ChangeConfig.from_dict(raw["change"]), ObservationConfig.from_dict(raw["observation"]), fp)  # fmt: skip
    plans, pending, call = [list(t) for t in home], None, None
    snaps, last, map_s, obs_s = {}, None, 0.0, 0.0

    def snapshot():
        maps = [(v.belief.event_prob.copy(), v.scanned.copy()) for v in info.views]
        return dict(t=info.t, state=info.central_state(flight), maps=maps, other=[v.other for v in info.views])

    while not flight.done:
        if call is None:
            last = snapshot()  # her adımda üzerine yazılır; çağrı kararındaki hali kalır
        elif info.t == call.t + 1:
            snaps["çağrı ulaştı"] = snapshot()
        elif info.t == call.expires + 1:
            snaps["süresi doldu"] = snapshot()
        send = None
        if pending is not None and call is None:
            call = send = info.make_call(0, pending)
            snaps["çağrı gönderiliyor"] = last
        start = time.perf_counter()
        for i in (0, 1):
            info.actor_obs(i, flight.drones[i])
        obs_s += time.perf_counter() - start
        shots, _ = flight.step([follow(flight, i, plans[i]) for i in (0, 1)])
        for s in shots:
            plans[s.drone].pop(0)
        obs = [o for s in shots for o in season.observe(sensor, **s._asdict())]
        start = time.perf_counter()
        inn, _ = info.advance(flight, shots, obs, (send, None))
        map_s += time.perf_counter() - start
        if call is None:
            prob = info.views[0].belief.event_prob
            hits = [k for k in inn if k.z > 0 and prob[k.id.y, k.id.x] > 0.9]
            pending = max(hits, key=lambda k: k.z, default=None)

    print(f"uçuş {season.flight + 1}, gizli tür (yalnız debug): {season.kind}, {flight.t} adım")
    print(f"süre: harita güncelleme {map_s:.1f} s, iki drone'un gözlemi {obs_s:.1f} s")
    if call is None:
        print("Bu uçuşta gösterim kuralı hiç çağrı üretmedi; başka seed deneyin.")
        return
    print(f"çağrı: ölçüm t={call.event.t}, gönderim t={call.t}, konum ({call.event.y}, {call.event.x}), "
          f"z={call.z:.2f}, olay olasılığı {call.event_prob:.2f}, son geçerli adım {call.expires}")
    for name, s in snaps.items():
        central = s["state"].maps[CENTRAL_LAYERS.index("scanned")]
        print(f"\n{name} (karar t={s['t']}) | merkezde taranmış {int(central.sum())} hücre")
        for i, who in enumerate("AB"):
            o = s["state"].actors[i]
            print(f"  {who}: taranmış bildiği {s['maps'][i][1].sum()} hücre, çağrı noktasında kendi olay olasılığı "
                  f"{s['maps'][i][0][call.event.y, call.event.x]:.2f}, diğerinin son konumu {s['other'][i].pos}")
            print("     " + ", ".join(f"{n} {v:.2f}" for n, v in zip(VECTOR_FIELDS, o.vector) if v and "call" in n))

    fig, axes = plt.subplots(len(snaps), 3, figsize=(15, 3.6 * len(snaps)), squeeze=False)
    for row, (name, s) in zip(axes, snaps.items()):
        c = s["state"].maps
        cols = [*s["maps"], (c[CENTRAL_LAYERS.index("event_prob")], c[CENTRAL_LAYERS.index("scanned")] > 0)]
        for ax, who, (prob, scanned) in zip(row, ("A'nın bildiği", "B'nin bildiği", "Merkezi (yalnız eğitim)"), cols):
            im = ax.imshow(prob, cmap="Reds", vmin=0, vmax=1)
            ax.imshow(np.where(scanned, 0.25, np.nan), cmap="Blues", vmin=0, vmax=1, alpha=0.35)
            ax.plot(call.event.x, call.event.y, "k+", ms=10)
            ax.axvline(fc.width / 2 - 0.5, color="k", ls="--", lw=0.8)
            ax.set_title(f"{who}, t={s['t']} ({name})", fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Kırmızı: olay olasılığı, mavi: taranmış bilinen yer, +: çağrı noktası")
    fig.tight_layout()
    out = Path(args.out or f"outputs/call_{Path(args.config).stem}_s{args.seed}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    print(f"\nPNG: {out}")


if __name__ == "__main__":
    main()
