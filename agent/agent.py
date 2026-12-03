"""
Agente de Aprendizado por Reforco (Q-Learning Tabular) para Auto-Scaling em Nuvem.

Implementa o algoritmo Q-Learning off-policy com exploracao Epsilon-Greedy,
registro estruturado de metricas de treinamento (CSV), salvamento do melhor
modelo por avaliacao periodica e rotina de avaliacao deterministica em
multiplas sementes de teste (inspirado em agent-dedoverde e bloonstd-ai).
"""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from env.cloud_env import CloudAutoScalingEnv


class QLearningAgent:
    """
    Agente Q-Learning Tabular para o ambiente CloudAutoScalingEnv.

    A tabela Q mapeia (servidores, faixa_cpu, acao) -> valor esperado de retorno.
    O parametro `cpu_bin_size` permite controlar a discretizacao interna da CPU
    (padrao: 2%, resultando em 51 faixas e 11 x 51 = 561 estados discretos),
    acelerando a convergencia e melhorando a generalizacao sob ruido gaussiano.
    """

    name = "Agente Q-Learning (Off-Policy)"

    def __init__(
        self,
        num_servers_states: int = 11,
        num_actions: int = 3,
        cpu_bin_size: int = 2,
        learning_rate: float = 0.12,
        discount_factor: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.02,
        epsilon_decay: float = 0.9993,
        seed: int = 42,
    ) -> None:
        self.num_servers_states = num_servers_states
        self.num_actions = num_actions
        self.cpu_bin_size = cpu_bin_size
        self.num_cpu_bins = (100 // cpu_bin_size) + 1

        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon_start = epsilon_start
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)

        # Inicializacao levemente otimista encoraja exploracao inicial uniforme
        self.q_table = np.zeros(
            (self.num_servers_states, self.num_cpu_bins, self.num_actions),
            dtype=np.float64,
        )

    def _state_to_idx(self, obs: np.ndarray) -> Tuple[int, int]:
        """Mapeia a observacao (servidores, cpu) para indices da tabela Q."""
        servers = int(np.clip(obs[0], 0, self.num_servers_states - 1))
        cpu_bin = int(np.clip(int(obs[1]) // self.cpu_bin_size, 0, self.num_cpu_bins - 1))
        return servers, cpu_bin

    def select_action(self, obs: np.ndarray, greedy: bool = False) -> int:
        """
        Seleciona uma acao segundo a politica Epsilon-Greedy (treino)
        ou puramente gulosa (avaliacao).
        """
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.num_actions))

        s_idx, c_idx = self._state_to_idx(obs)
        q_values = self.q_table[s_idx, c_idx]
        # Desempate aleatorio entre acoes com mesmo valor Q maximo
        max_q = np.max(q_values)
        best_actions = np.flatnonzero(np.isclose(q_values, max_q))
        return int(self.rng.choice(best_actions))

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> float:
        """
        Atualiza Q(s, a) usando a equacao de Bellman (Temporal Difference):
            Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
        """
        s_idx, c_idx = self._state_to_idx(obs)
        ns_idx, nc_idx = self._state_to_idx(next_obs)

        current_q = self.q_table[s_idx, c_idx, action]
        # Em termino por crash (terminated=True), o valor futuro e 0.
        # Em truncamento de fim de dia (truncated=True), mantemos o bootstrap.
        next_max_q = 0.0 if terminated else float(np.max(self.q_table[ns_idx, nc_idx]))
        td_target = reward + self.gamma * next_max_q
        td_error = td_target - current_q

        self.q_table[s_idx, c_idx, action] = current_q + self.alpha * td_error
        return abs(td_error)

    def decay_epsilon(self) -> None:
        """Aplica decaimento exponencial a taxa de exploracao epsilon."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train(
        self,
        env: CloudAutoScalingEnv,
        episodes: int = 8000,
        eval_every: int = 200,
        eval_seeds: int = 30,
        log_path: Optional[str] = "results/training_log.csv",
        save_path: Optional[str] = "results/q_table.npy",
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """
        Executa o ciclo completo de treinamento do agente Q-Learning.

        Salva o historico episodio a episodio em CSV e preserva a melhor
        tabela Q encontrada durante as avaliacoes periodicas.
        """
        eval_env = CloudAutoScalingEnv(
            max_servers=env.max_servers,
            episode_steps=env.episode_steps,
            initial_servers=env.initial_servers,
            base_load=env.base_load,
            amplitude=env.amplitude,
            noise_std=env.noise_std,
            sla_uptime_reward=env.sla_uptime_reward,
            ideal_cpu_reward=env.ideal_cpu_reward,
            server_cost_penalty=env.server_cost_penalty,
            downtime_penalty=env.downtime_penalty,
        )

        history: Dict[str, List[float]] = {
            "episode": [],
            "reward": [],
            "steps": [],
            "avg_servers": [],
            "ideal_pct": [],
            "downtime": [],
            "epsilon": [],
        }

        csv_file = None
        writer = None
        if log_path is not None:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            csv_file = open(log_path, "w", newline="", encoding="utf-8")
            writer = csv.writer(csv_file)
            writer.writerow(
                ["episode", "reward", "steps", "avg_servers", "ideal_pct", "downtime", "epsilon"]
            )

        best_eval_reward = -np.inf
        best_q_table = self.q_table.copy()

        try:
            for ep in range(1, episodes + 1):
                obs, info = env.reset(seed=ep + 10000)
                total_reward = 0.0
                steps_taken = 0
                servers_sum = 0.0
                ideal_steps = 0
                had_downtime = 0

                done = False
                while not done:
                    action = self.select_action(obs, greedy=False)
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    self.update(obs, action, reward, next_obs, terminated)

                    obs = next_obs
                    total_reward += reward
                    steps_taken += 1
                    servers_sum += info["servers"]
                    if info["in_ideal_zone"]:
                        ideal_steps += 1
                    if info["downtime"]:
                        had_downtime = 1

                    done = terminated or truncated

                self.decay_epsilon()

                avg_servers = servers_sum / max(steps_taken, 1)
                ideal_pct = 100.0 * ideal_steps / max(steps_taken, 1)

                history["episode"].append(ep)
                history["reward"].append(total_reward)
                history["steps"].append(steps_taken)
                history["avg_servers"].append(avg_servers)
                history["ideal_pct"].append(ideal_pct)
                history["downtime"].append(had_downtime)
                history["epsilon"].append(self.epsilon)

                if writer is not None:
                    writer.writerow(
                        [
                            ep,
                            round(total_reward, 2),
                            steps_taken,
                            round(avg_servers, 3),
                            round(ideal_pct, 2),
                            had_downtime,
                            round(self.epsilon, 4),
                        ]
                    )

                if ep % eval_every == 0 or ep == episodes:
                    eval_metrics = self.evaluate(eval_env, num_episodes=eval_seeds, start_seed=0)
                    mean_r = eval_metrics["mean_reward"]
                    is_best = mean_r > best_eval_reward
                    if is_best:
                        best_eval_reward = mean_r
                        best_q_table = self.q_table.copy()

                    if verbose:
                        marker = " <- melhor" if is_best else ""
                        print(
                            f"Ep {ep:5d}/{episodes} | eps={self.epsilon:.3f} | "
                            f"Avaliacao ({eval_seeds} dias): retorno={mean_r:7.1f} | "
                            f"sobrevivencia={eval_metrics['survival_rate']:5.1f}% | "
                            f"CPU ideal={eval_metrics['mean_ideal_pct']:5.1f}% | "
                            f"VMs media={eval_metrics['mean_servers']:.2f}{marker}"
                        )
        finally:
            if csv_file is not None:
                csv_file.close()

        # Restaura a melhor politica encontrada durante o treinamento
        self.q_table = best_q_table
        if save_path is not None:
            self.save(save_path)

        return history

    def evaluate(
        self,
        env: CloudAutoScalingEnv,
        num_episodes: int = 100,
        start_seed: int = 0,
    ) -> Dict[str, Any]:
        """Avalia o agente com politica gulosa (sem exploracao) em `num_episodes` dias."""
        return evaluate_policy(self, env, num_episodes=num_episodes, start_seed=start_seed)

    def save(self, path: str) -> None:
        """Salva a tabela Q treinada em disco (.npy)."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.save(path, self.q_table)

    def load(self, path: str) -> None:
        """Carrega uma tabela Q previamente treinada."""
        self.q_table = np.load(path)


class SARSAAgent(QLearningAgent):
    """
    Agente SARSA Tabular (On-Policy Temporal Difference) para comparacao direta
    com o Q-Learning (Off-Policy).

    Diferenca teorica (Equacao de Bellman On-Policy):
        Q(s, a) <- Q(s, a) + alpha * [r + gamma * Q(s', a') - Q(s, a)]
    onde a' e efetivamente a proxima acao escolhida pela politica epsilon-greedy.
    Em ambientes com penalidade severa de 'penhasco' (CPU > 100% -> -100),
    o SARSA tende a aprender politicas mais conservadoras durante a exploracao.
    """

    name = "Agente SARSA (On-Policy)"

    def update_sarsa(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_action: int,
        terminated: bool,
    ) -> float:
        """Atualiza Q(s, a) usando o valor da proxima acao efetivamente escolhida (a')."""
        s_idx, c_idx = self._state_to_idx(obs)
        ns_idx, nc_idx = self._state_to_idx(next_obs)

        current_q = self.q_table[s_idx, c_idx, action]
        next_q = 0.0 if terminated else float(self.q_table[ns_idx, nc_idx, next_action])
        td_target = reward + self.gamma * next_q
        td_error = td_target - current_q

        self.q_table[s_idx, c_idx, action] = current_q + self.alpha * td_error
        return abs(td_error)

    def train(
        self,
        env: CloudAutoScalingEnv,
        episodes: int = 8000,
        eval_every: int = 200,
        eval_seeds: int = 30,
        log_path: Optional[str] = "results/sarsa_log.csv",
        save_path: Optional[str] = "results/sarsa_q_table.npy",
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """Executa o treinamento on-policy SARSA com validacao periodica."""
        eval_env = CloudAutoScalingEnv(
            max_servers=env.max_servers,
            episode_steps=env.episode_steps,
            initial_servers=env.initial_servers,
            base_load=env.base_load,
            amplitude=env.amplitude,
            noise_std=env.noise_std,
            sla_uptime_reward=env.sla_uptime_reward,
            ideal_cpu_reward=env.ideal_cpu_reward,
            server_cost_penalty=env.server_cost_penalty,
            downtime_penalty=env.downtime_penalty,
        )

        history: Dict[str, List[float]] = {
            "episode": [],
            "reward": [],
            "steps": [],
            "avg_servers": [],
            "ideal_pct": [],
            "downtime": [],
            "epsilon": [],
        }

        csv_file = None
        writer = None
        if log_path is not None:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            csv_file = open(log_path, "w", newline="", encoding="utf-8")
            writer = csv.writer(csv_file)
            writer.writerow(
                ["episode", "reward", "steps", "avg_servers", "ideal_pct", "downtime", "epsilon"]
            )

        best_eval_reward = -np.inf
        best_q_table = self.q_table.copy()

        try:
            for ep in range(1, episodes + 1):
                obs, info = env.reset(seed=ep + 10000)
                action = self.select_action(obs, greedy=False)
                total_reward = 0.0
                steps_taken = 0
                servers_sum = 0.0
                ideal_steps = 0
                had_downtime = 0

                done = False
                while not done:
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    next_action = self.select_action(next_obs, greedy=False)
                    self.update_sarsa(obs, action, reward, next_obs, next_action, terminated)

                    obs = next_obs
                    action = next_action
                    total_reward += reward
                    steps_taken += 1
                    servers_sum += info["servers"]
                    if info["in_ideal_zone"]:
                        ideal_steps += 1
                    if info["downtime"]:
                        had_downtime = 1

                    done = terminated or truncated

                self.decay_epsilon()

                avg_servers = servers_sum / max(steps_taken, 1)
                ideal_pct = 100.0 * ideal_steps / max(steps_taken, 1)

                history["episode"].append(ep)
                history["reward"].append(total_reward)
                history["steps"].append(steps_taken)
                history["avg_servers"].append(avg_servers)
                history["ideal_pct"].append(ideal_pct)
                history["downtime"].append(had_downtime)
                history["epsilon"].append(self.epsilon)

                if writer is not None:
                    writer.writerow(
                        [
                            ep,
                            round(total_reward, 2),
                            steps_taken,
                            round(avg_servers, 3),
                            round(ideal_pct, 2),
                            had_downtime,
                            round(self.epsilon, 4),
                        ]
                    )

                if ep % eval_every == 0 or ep == episodes:
                    eval_metrics = self.evaluate(eval_env, num_episodes=eval_seeds, start_seed=0)
                    mean_r = eval_metrics["mean_reward"]
                    is_best = mean_r > best_eval_reward
                    if is_best:
                        best_eval_reward = mean_r
                        best_q_table = self.q_table.copy()

                    if verbose:
                        marker = " <- melhor" if is_best else ""
                        print(
                            f"[SARSA] Ep {ep:5d}/{episodes} | eps={self.epsilon:.3f} | "
                            f"Avaliacao ({eval_seeds} dias): retorno={mean_r:7.1f} | "
                            f"sobrevivencia={eval_metrics['survival_rate']:5.1f}% | "
                            f"CPU ideal={eval_metrics['mean_ideal_pct']:5.1f}% | "
                            f"VMs media={eval_metrics['mean_servers']:.2f}{marker}"
                        )
        finally:
            if csv_file is not None:
                csv_file.close()

        self.q_table = best_q_table
        if save_path is not None:
            self.save(save_path)

        return history


def run_episode_trace(
    policy: Any,
    env: CloudAutoScalingEnv,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Executa um unico episodio completo de 24h registrando a serie temporal
    detalhada de trafego, servidores, CPU, acoes e recompensas para plotagem.
    """
    obs, info = env.reset(seed=seed)

    trace: Dict[str, Any] = {
        "hours": [info["hour"]],
        "traffic": [info["traffic"]],
        "servers": [info["servers"]],
        "cpu": [info["raw_cpu"]],
        "actions": [],
        "rewards": [],
        "total_reward": 0.0,
        "downtime": False,
        "ideal_steps": 0,
        "steps": 0,
    }

    done = False
    while not done:
        action = policy.select_action(obs, greedy=True)
        obs, reward, terminated, truncated, info = env.step(action)

        trace["hours"].append(info["hour"])
        trace["traffic"].append(info["traffic"])
        trace["servers"].append(info["servers"])
        trace["cpu"].append(info["raw_cpu"])
        trace["actions"].append(action)
        trace["rewards"].append(reward)
        trace["total_reward"] += reward
        trace["steps"] += 1
        if info["in_ideal_zone"]:
            trace["ideal_steps"] += 1
        if info["downtime"]:
            trace["downtime"] = True

        done = terminated or truncated

    trace["ideal_pct"] = 100.0 * trace["ideal_steps"] / max(trace["steps"], 1)
    trace["mean_servers"] = float(np.mean(trace["servers"][1:])) if len(trace["servers"]) > 1 else 0.0
    return trace


def evaluate_policy(
    policy: Any,
    env: CloudAutoScalingEnv,
    num_episodes: int = 100,
    start_seed: int = 0,
) -> Dict[str, Any]:
    """
    Avalia qualquer politica (Aleatoria, Heuristica HPA ou Q-Learning)
    ao longo de `num_episodes` sementes deterministicas de teste.
    """
    rewards: List[float] = []
    survivals: List[int] = []
    ideal_pcts: List[float] = []
    mean_servers_list: List[float] = []
    steps_list: List[int] = []

    for i in range(num_episodes):
        trace = run_episode_trace(policy, env, seed=start_seed + i)
        rewards.append(trace["total_reward"])
        survivals.append(0 if trace["downtime"] else 1)
        ideal_pcts.append(trace["ideal_pct"])
        mean_servers_list.append(trace["mean_servers"])
        steps_list.append(trace["steps"])

    return {
        "policy": getattr(policy, "name", policy.__class__.__name__),
        "episodes": num_episodes,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "survival_rate": 100.0 * float(np.mean(survivals)),
        "mean_ideal_pct": float(np.mean(ideal_pcts)),
        "mean_servers": float(np.mean(mean_servers_list)),
        "mean_steps": float(np.mean(steps_list)),
    }
