"""İki drone'lu ortam: PettingZoo Parallel API (T05).

Bir episode bir uçuştur ve iki drone da inince, ikisi için aynı anda biter. Erken inen drone
yerde bekler: tek geçerli eylemi RETURN'dür, enerji harcamaz. Süre sınırı yoktur; her uçuş
adımı enerji harcadığından batarya uçuşu bitirir (D-018), ``truncations`` hep False'tur.

    reset(seed=s)   yeni tarla: ``n_past`` tam geçmiş uçuş, sonra oyun
    reset()         aynı tarlanın bir sonraki uçuşu; tahmin ve eksikler taşınır

Uçuş eylemlerinin fiziksel sınırları ``Flight``'tadır; bu ortam ayrıca şunları kapatır:
    WAIT     hiç seçilemez; yalnız çakışmada zorunlu bekleme olur (1 enerji)
    SURVEY   ayak izinde drone'un taranmamış bildiği yer yoksa; tekrar bakmak Inspection işidir
    RETURN   tarlada bataryanın yettiği yeni bir çekim varken (erken dönüş)
Bölge sahipliği yoktur (D-042): sol/sağ yalnız başlangıç yönüdür, iki drone her yeri tarayabilir.

Eylem: [uçuş eylemi (Action), çağrı (0/1)]. Çağrı enerji ve adım harcamaz.

Ödül ``reward.py``'dedir (T06, T08c). Ana ödül gizli gerçeği kullanır, ama yalnız ödül olarak döner;
gözlemlere, maskelere ve ``infos``'a girmez.
"""

from typing import NamedTuple

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from agriswarm.env.belief import BeliefConfig
from agriswarm.env.change import ChangeConfig, Innovation
from agriswarm.env.drone import LANDED, Action, Drone, DroneConfig, Flight, home_tasks
from agriswarm.env.field import FieldConfig
from agriswarm.env.forecast import FlightMemory
from agriswarm.env.observation import (
    COARSE_LAYERS,
    VECTOR_FIELDS,
    WINDOW_LAYERS,
    CentralState,
    ObservationConfig,
    TeamInfo,
)
from agriswarm.env.reward import RewardConfig, cost_map, rewards, unscanned_penalty, zone_sums
from agriswarm.env.scenario import ScenarioConfig, Season, split_of
from agriswarm.env.sensor import SURVEY, Observation, SensorConfig

AGENTS = ("drone_a", "drone_b")


class StepRecord(NamedTuple):
    """Son adımda olanlar; yalnız gözlemci ve kayıt içindir, politikaya verilmez."""

    actions: tuple[Action | None, ...]  # inmiş drone: None
    blocked: tuple[int, ...]
    calls: tuple
    new_cells: int  # bu adımda ilk kez taranan hücre
    gain: tuple[float, float]  # karar maliyetindeki azalma, sol ve sağ yarı
    info_gain: tuple[float, float]  # ağırlıklı belirsizlik azalması, sol ve sağ yarı
    energy: tuple[int, int]  # E_A, E_B
    penalty: tuple[float, float]  # taranmamış yer cezası, sol ve sağ yarı; yalnız son adımda


class AgriSwarmEnv(ParallelEnv):
    metadata = {"name": "agriswarm_v0", "render_modes": []}

    def __init__(self, raw: dict):
        self.field = FieldConfig.from_dict(raw["field"])
        self.scenario = ScenarioConfig.from_dict(raw["scenario"])
        self.sensor = SensorConfig.from_dict(raw["sensor"])
        self.drone = DroneConfig.from_dict(raw["drone"])
        self.change = ChangeConfig.from_dict(raw["change"])
        self.obs_cfg = ObservationConfig.from_dict(raw["observation"])
        self.reward = RewardConfig.from_dict(raw["reward"])
        self.prior = BeliefConfig.from_dict(raw["belief"])
        self.q = float(raw["belief"]["process_var_per_day"])
        self.shape = (self.field.height, self.field.width)

        self.possible_agents = list(AGENTS)
        self.agents: list[str] = []
        side = 2 * self.obs_cfg.window_radius + 1
        box = lambda *s: spaces.Box(-np.inf, np.inf, s, np.float32)  # noqa: E731
        self._observation_spaces = {
            a: spaces.Dict(
                window=box(len(WINDOW_LAYERS), side, side),
                coarse=box(len(COARSE_LAYERS), *self.obs_cfg.coarse_blocks),
                vector=box(len(VECTOR_FIELDS)),
                action_mask=spaces.Tuple((spaces.MultiBinary(len(Action)), spaces.MultiBinary(2))),
            )
            for a in AGENTS
        }
        self._action_spaces = {a: spaces.MultiDiscrete([len(Action), 2]) for a in AGENTS}
        self._season: Season | None = None  # GİZLİ gerçeklik

    def observation_space(self, agent: str) -> spaces.Dict:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.MultiDiscrete:
        return self._action_spaces[agent]

    # --- episode ---

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._new_field(seed)
        elif self._season is None:
            raise ValueError("ilk reset seed ister")
        elif self.flight.done:
            self.memory.absorb(self._season.flight, self._season.day, self._observations)
            self._season.advance()
        elif self.flight.t > 0:
            raise ValueError("uçuş bitmeden sonraki uçuşa geçilemez; yeni tarla için seed verin")

        self.flight = Flight(*self.shape, self.drone, self.sensor.footprint[SURVEY])
        self.info = TeamInfo(
            self.flight,
            self._season.flight,
            self.memory.forecast(self._season.day),
            self.memory.missed,
            self.change,
            self.obs_cfg,
            self.sensor.footprint[SURVEY],
        )
        self._observations: list[Observation] = []
        self._last_shot: list[list[Innovation]] = [[], []]  # henüz çağrısı yapılmamış son çekim
        self.last_step: StepRecord | None = None
        self._cost = self._cost_map()
        self.agents = list(AGENTS)
        return self._observe(), {a: {} for a in AGENTS}

    def _new_field(self, seed: int) -> None:
        split_of(seed)  # hiçbir kümede olmayan seed'i reddeder
        self._season = Season(self.scenario, self.field, seed)
        self.memory = FlightMemory(self.shape, self.prior, self.q)
        for _ in range(self.scenario.n_past):
            obs = []
            for i in (0, 1):
                for t, task in enumerate(home_tasks(*self.shape, i, self.sensor.footprint[SURVEY])):
                    obs += self._season.observe(self.sensor, t=t, drone=i, **task._asdict())
            self.memory.absorb(self._season.flight, self._season.day, obs)
            self._season.advance()

    def step(self, actions: dict):
        if not self.agents:
            raise ValueError("episode bitti; önce reset çağrılmalı")
        if set(actions) != set(self.agents):
            raise ValueError("her drone için tam bir eylem gerekir")
        moves, calls = [], []
        for i, name in enumerate(AGENTS):
            move, call = (int(v) for v in actions[name])
            if not self.action_space(name).contains(np.array([move, call])):
                raise ValueError(f"{name}: eylem uzayının dışında")
            move_mask, call_mask = self.action_mask(i)
            if not (move_mask[move] and call_mask[call]):
                raise ValueError(f"{name}: geçersiz eylem {Action(move).name}, çağrı {call}")
            moves.append(None if self.flight.drones[i].status == LANDED else Action(move))
            calls.append(self.info.make_call(i, self.call_candidate(i)) if call else None)

        covered = int(self.info.central.covered.sum())
        battery = [d.battery for d in self.flight.drones]
        shots, blocked = self.flight.step(moves)
        obs = [o for s in shots for o in self._season.observe(self.sensor, **s._asdict())]
        innovations = self.info.advance(self.flight, shots, obs, calls)
        self._observations += obs
        for i in (0, 1):
            if calls[i] is not None:
                self._last_shot[i] = []
            if innovations[i]:
                self._last_shot[i] = innovations[i]

        new_cells = int(self.info.central.covered.sum()) - covered
        gains = np.zeros((2, 2))  # (karar, bilgi) x (A, B)
        if obs:  # harita yalnız ölçümle değişir; iki drone'un ölçümleri birlikte sayılır
            cost = self._cost_map()
            gains = zone_sums(self._cost - cost, self.info.zones)
            self._cost = cost
        energy = tuple(b - d.battery for b, d in zip(battery, self.flight.drones))
        done, penalty = self.flight.done, np.zeros(2)
        if done:
            penalty = zone_sums(unscanned_penalty(self.info.central.covered, self.memory.missed, self.reward), self.info.zones)
        self.last_step = StepRecord(
            tuple(moves), tuple(blocked), tuple(calls), new_cells, *map(tuple, gains.tolist()), energy, tuple(penalty.tolist())
        )
        if done:
            self.agents = []
        return (
            self._observe(),
            dict(zip(AGENTS, rewards(gains.sum(0) - penalty, energy, self.reward))),
            {a: done for a in AGENTS},
            {a: False for a in AGENTS},
            {a: {} for a in AGENTS},
        )

    def _cost_map(self) -> np.ndarray:
        return cost_map(self.info.central, np.abs(self._season.true_change) > self.reward.delta, self.reward)

    # --- drone'un seçenekleri ---

    def call_candidate(self, drone: int) -> Innovation | None:
        """Çağrının konusu: son çekimde olay olasılığı en yüksek hücre (iki yönde de).

        Drone'un yalnız kendi haritasını kullanır. Her çekim için en fazla bir çağrı yapılır.
        """
        p = self.info.views[drone].belief.event_prob
        return max(self._last_shot[drone], key=lambda k: p[k.id.y, k.id.x], default=None)

    def action_mask(self, drone: int) -> tuple[np.ndarray, np.ndarray]:
        """(uçuş eylemi, çağrı) maskeleri. Diğer drone'un konumunu kullanmaz."""
        d = self.flight.drones[drone]
        landed = d.status == LANDED
        allowed = {Action.RETURN} if landed else set(self.flight.valid_actions(drone))
        if len(allowed) > 1:  # Inspection sürmüyor, dönüş başlamadı
            new = ~self.info.views[drone].scanned
            allowed.discard(Action.WAIT)
            if not self._shot_sees(new)[d.pos]:
                allowed.discard(Action.SURVEY)
            if len(allowed) > 1 and self._can_reach(d, self._shot_sees(new)):
                allowed.discard(Action.RETURN)
        move = np.zeros(len(Action), dtype=np.int8)
        move[list(allowed)] = 1
        can_call = not landed and self.call_candidate(drone) is not None
        return move, np.array([1, can_call], dtype=np.int8)

    def _shot_sees(self, cells: np.ndarray) -> np.ndarray:
        """Survey merkezi başına: ayak izinde ``cells``'ten en az biri var mı?"""
        r = self.sensor.footprint[SURVEY] // 2
        h, w = cells.shape
        padded = np.pad(cells, r)
        return np.any([padded[i : i + h, j : j + w] for i in range(2 * r + 1) for j in range(2 * r + 1)], axis=0)

    def _can_reach(self, d: Drone, centers: np.ndarray) -> bool:
        """Batarya, merkezlerden birine gidip Survey yapıp dönmeye yetiyor mu?"""
        y, x = np.nonzero(centers)
        steps = abs(y - d.pos[0]) + abs(x - d.pos[1]) + abs(y - d.base[0]) + abs(x - d.base[1])
        return bool(len(y)) and self.drone.move * int(steps.min()) + self.drone.survey <= d.battery

    def _observe(self) -> dict:
        return {
            a: {**self.info.actor_obs(i, d)._asdict(), "action_mask": self.action_mask(i)}
            for i, (a, d) in enumerate(zip(AGENTS, self.flight.drones))
        }

    def state(self) -> CentralState:
        """Merkezi critic girdisi. PettingZoo'nun tek dizi önerisinden farklı olarak yapılıdır."""
        return self.info.central_state(self.flight)
