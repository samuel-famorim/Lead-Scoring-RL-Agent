"""
Ambiente customizado Gymnasium para Auto-Scaling Inteligente em Nuvem.

Modela o gerenciamento elastico de instancias virtuais (VMs) como um
Processo de Decisao de Markov (MDP), buscando equilibrar disponibilidade
(evitar downtime por saturacao de CPU) e eficiencia financeira (minimizar
o numero de servidores ativos).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from utils.traffic import generate_traffic_profile


class CloudAutoScalingEnv(gym.Env):
    """
    Ambiente Gymnasium para otimizacao de auto-scaling em infraestrutura de nuvem.

    Espaco de Observacao (MultiDiscrete([11, 101])):
        - obs[0]: Numero de servidores (VMs) ligados no instante t (0 a 10).
        - obs[1]: Carga media de CPU (%) no instante t (0 a 100).

    Espaco de Acoes (Discrete(3)):
        - 0: Scale In  (Desligar 1 servidor)
        - 1: Manter    (Nao alterar a frota)
        - 2: Scale Out (Ligar 1 servidor)

    Funcao de Recompensa:
        - Se CPU > 100% (ou 0 servidores com trafego ativo): -100 e fim do episodio (Downtime).
        - Caso contrario (servico disponivel, SLA cumprido):
            +50 (guarda-corpo de disponibilidade contra reward hacking)
            +10 se 40% <= CPU <= 75% (Operacao Ideal)
            -5 * servidores_ligados (Custo operacional da infraestrutura)
    """

    metadata = {"render_modes": ["human"]}

    ACTION_SCALE_IN = 0
    ACTION_KEEP = 1
    ACTION_SCALE_OUT = 2

    ACTION_NAMES = {
        0: "Scale In (-1 VM)",
        1: "Manter (0 VM)",
        2: "Scale Out (+1 VM)",
    }

    def __init__(
        self,
        max_servers: int = 10,
        episode_steps: int = 48,
        initial_servers: int = 2,
        base_load: float = 310.0,
        amplitude: float = 230.0,
        noise_std: float = 22.0,
        sla_uptime_reward: float = 50.0,
        ideal_cpu_reward: float = 10.0,
        server_cost_penalty: float = 5.0,
        downtime_penalty: float = -100.0,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.max_servers = max_servers
        self.episode_steps = episode_steps
        self.initial_servers = initial_servers
        self.base_load = base_load
        self.amplitude = amplitude
        self.noise_std = noise_std

        # Parametros da funcao de recompensa
        self.sla_uptime_reward = sla_uptime_reward
        self.ideal_cpu_reward = ideal_cpu_reward
        self.server_cost_penalty = server_cost_penalty
        self.downtime_penalty = downtime_penalty

        self.render_mode = render_mode

        # Espaco de observacao S: [servidores (0..10), cpu_media (0..100)]
        self.observation_space = spaces.MultiDiscrete([self.max_servers + 1, 101])

        # Espaco de acoes A: 0 = Scale In, 1 = Manter, 2 = Scale Out
        self.action_space = spaces.Discrete(3)

        # Variaveis internas do estado do simulador
        self.num_servers: int = self.initial_servers
        self.current_step: int = 0
        self.traffic_profile: np.ndarray = np.zeros(self.episode_steps, dtype=np.float32)
        self.current_traffic: float = 0.0
        self.raw_cpu: float = 0.0

    def _compute_cpu(self, traffic: float, servers: int) -> float:
        """
        Calcula a carga media de CPU (%) pela formula:
            Carga Atual = Trafego do step / Servidores Ligados.

        Se nao houver servidores ligados e existir trafego, retorna 101.0%
        (saturacao imediata / indisponibilidade do servico).
        """
        if servers <= 0:
            return 101.0 if traffic > 0.0 else 0.0
        return float(traffic) / float(servers)

    def _get_obs(self) -> np.ndarray:
        """Converte o estado interno para o formato MultiDiscrete([11, 101])."""
        cpu_discrete = int(np.clip(round(self.raw_cpu), 0, 100))
        return np.array([self.num_servers, cpu_discrete], dtype=np.int64)

    def _get_info(self, status: str = "ok") -> Dict[str, Any]:
        """Retorna metricas auxiliares para monitoramento, avaliacao e plots."""
        hour = (self.current_step / self.episode_steps) * 24.0
        return {
            "step": self.current_step,
            "hour": hour,
            "traffic": float(self.current_traffic),
            "servers": int(self.num_servers),
            "raw_cpu": float(self.raw_cpu),
            "in_ideal_zone": bool(40.0 <= self.raw_cpu <= 75.0),
            "downtime": bool(self.raw_cpu > 100.0),
            "status": status,
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reinicia o ambiente para o inicio de um novo ciclo de 24 horas (t = 0).
        """
        super().reset(seed=seed)

        self.current_step = 0
        self.num_servers = self.initial_servers
        self.traffic_profile = generate_traffic_profile(
            num_steps=self.episode_steps,
            base_load=self.base_load,
            amplitude=self.amplitude,
            noise_std=self.noise_std,
            rng=self.np_random,
        )
        self.current_traffic = float(self.traffic_profile[self.current_step])
        self.raw_cpu = self._compute_cpu(self.current_traffic, self.num_servers)

        return self._get_obs(), self._get_info(status="reset")

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Executa uma acao de auto-scaling, avanca o relogio em 1 passo e calcula a recompensa.
        """
        if not self.action_space.contains(action):
            raise ValueError(f"Acao invalida: {action}. Esperado: 0, 1 ou 2.")

        # 1. Aplica acao de elasticidade na frota de VMs
        if action == self.ACTION_SCALE_IN:
            self.num_servers = max(0, self.num_servers - 1)
        elif action == self.ACTION_SCALE_OUT:
            self.num_servers = min(self.max_servers, self.num_servers + 1)

        # 2. Avanca o tempo e observa o novo trafego exogeno
        self.current_step += 1
        traffic_idx = min(self.current_step, self.episode_steps - 1)
        self.current_traffic = float(self.traffic_profile[traffic_idx])
        self.raw_cpu = self._compute_cpu(self.current_traffic, self.num_servers)

        # 3. Avalia a funcao de recompensa e condicoes de termino
        if self.raw_cpu > 100.0:
            reward = float(self.downtime_penalty)
            terminated = True
            truncated = False
            status = "downtime_crash"
        else:
            ideal_bonus = self.ideal_cpu_reward if (40.0 <= self.raw_cpu <= 75.0) else 0.0
            operational_cost = self.server_cost_penalty * self.num_servers
            reward = float(self.sla_uptime_reward + ideal_bonus - operational_cost)
            terminated = False
            truncated = self.current_step >= (self.episode_steps - 1)
            status = "ideal" if ideal_bonus > 0.0 else (
                "overprovisioned" if self.raw_cpu < 40.0 else "high_load"
            )

        obs = self._get_obs()
        info = self._get_info(status=status)
        info["action"] = int(action)
        info["action_name"] = self.ACTION_NAMES[int(action)]

        return obs, reward, terminated, truncated, info

    def render(self) -> None:
        if self.render_mode == "human":
            hour = (self.current_step / self.episode_steps) * 24.0
            print(
                f"Hora {hour:05.2f}h | Trafego: {self.current_traffic:6.1f} req/s | "
                f"VMs: {self.num_servers:2d} | CPU: {self.raw_cpu:5.1f}%"
            )


class RandomPolicy:
    """Linha de base aleatoria: escolhe acoes uniformemente sem observar o estado."""

    name = "Aleatoria"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(self, obs: np.ndarray, greedy: bool = True) -> int:
        return int(self.rng.integers(0, 3))


class HeuristicHPAPolicy:
    """
    Linha de base heuristica baseada em limiares fixos (estilo Kubernetes HPA / AWS Auto Scaling):
        - Se CPU > 75%: Scale Out (+1 VM)
        - Se CPU < 40% e servidores > 1: Scale In (-1 VM)
        - Caso contrario: Manter
    """

    name = "Heuristica HPA (40%-75%)"

    def __init__(
        self,
        low_threshold: int = 40,
        high_threshold: int = 75,
        name: Optional[str] = None,
    ) -> None:
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.name = name or f"Heuristica HPA ({low_threshold}%-{high_threshold}%)"

    def select_action(self, obs: np.ndarray, greedy: bool = True) -> int:
        servers, cpu = int(obs[0]), int(obs[1])
        if cpu > self.high_threshold:
            return CloudAutoScalingEnv.ACTION_SCALE_OUT
        if cpu < self.low_threshold and servers > 1:
            return CloudAutoScalingEnv.ACTION_SCALE_IN
        return CloudAutoScalingEnv.ACTION_KEEP
