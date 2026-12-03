"""
Geracao de graficos academicos para comprovacao de aprendizado e analise
comportamental do agente de Auto-Scaling em Nuvem (Matplotlib).

Graficos gerados em `results/`:
    1. learning_curve.png  : Curva de recompensa acumulada por episodio + baselines
    2. episode_timeline.png: Linha do tempo 24h com 3 paineis (Trafego, Servidores, CPU%)
    3. policy_heatmap.png  : Mapa de decisao da politica aprendida pi*(servidores, cpu)
"""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np


# Paleta limpa de alto contraste para apresentacoes e relatorios academicos
COLOR_PRIMARY = "#1D4ED8"     # Azul royal (Q-Learning Off-Policy)
COLOR_SARSA = "#0E7490"       # Ciano escuro (SARSA On-Policy)
COLOR_SECONDARY = "#0F766E"   # Verde petroleo (Servidores)
COLOR_TRAFFIC = "#7C3AED"     # Roxo (Trafego HTTP)
COLOR_HPA = "#D97706"         # Ambar (Baseline HPA Padrao 40-75%)
COLOR_HPA_CONS = "#9333EA"    # Roxo escuro (Baseline HPA Conservadora 30-65%)
COLOR_RANDOM = "#DC2626"      # Vermelho (Baseline Aleatoria / Downtime)
COLOR_IDEAL_BG = "#22C55E"    # Verde faixa ideal 40%-75%


def _load_training_csv(log_path: str) -> Dict[str, np.ndarray]:
    """Le o arquivo CSV de treinamento gerado pelo agente."""
    data: Dict[str, List[float]] = {
        "episode": [],
        "reward": [],
        "steps": [],
        "avg_servers": [],
        "ideal_pct": [],
        "downtime": [],
        "epsilon": [],
    }
    with open(log_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in data:
                data[key].append(float(row[key]))
    return {k: np.array(v, dtype=np.float64) for k, v in data.items()}


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Calcula a media movel centrada/causal com janela `window`."""
    if len(values) < window:
        return values.copy()
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(values, kernel, mode="valid")


def plot_learning_curve(
    log_path: str = "results/training_log.csv",
    sarsa_log_path: Optional[str] = "results/sarsa_log.csv",
    output_path: str = "results/learning_curve.png",
    window: int = 150,
    baseline_hpa_reward: Optional[float] = None,
    baseline_hpa_cons_reward: Optional[float] = None,
    baseline_random_reward: Optional[float] = None,
) -> str:
    """
    Gera o Grafico 1: Recompensa acumulada por episodio (Q-Learning vs SARSA)
    com media movel, comparacao com baselines HPA e taxa de sobrevivencia.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    data = _load_training_csv(log_path)

    episodes = data["episode"]
    rewards = data["reward"]
    survival = (1.0 - data["downtime"]) * 100.0
    epsilons = data["epsilon"]

    ma_rewards = _moving_average(rewards, window)
    ma_episodes = episodes[window - 1 :]
    ma_survival = _moving_average(survival, window)

    sarsa_data = None
    if sarsa_log_path is not None and os.path.exists(sarsa_log_path):
        sarsa_data = _load_training_csv(sarsa_log_path)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    # --- Painel Superior: Curvas de Recompensa Acumulada ---
    ax1.plot(
        episodes,
        rewards,
        color=COLOR_PRIMARY,
        alpha=0.11,
        linewidth=0.7,
        label="Q-Learning (bruto)",
    )
    ax1.plot(
        ma_episodes,
        ma_rewards,
        color=COLOR_PRIMARY,
        linewidth=2.3,
        label=f"Q-Learning Off-Policy (media movel {window})",
    )

    if sarsa_data is not None:
        sarsa_ma_r = _moving_average(sarsa_data["reward"], window)
        sarsa_ma_ep = sarsa_data["episode"][window - 1 :]
        ax1.plot(
            sarsa_ma_ep,
            sarsa_ma_r,
            color=COLOR_SARSA,
            linewidth=2.0,
            linestyle="-.",
            label=f"SARSA On-Policy (media movel {window})",
        )

    if baseline_hpa_cons_reward is not None:
        ax1.axhline(
            baseline_hpa_cons_reward,
            color=COLOR_HPA_CONS,
            linestyle="--",
            linewidth=1.6,
            label=f"HPA Conservadora 30%-65% ({baseline_hpa_cons_reward:.1f})",
        )
    if baseline_hpa_reward is not None:
        ax1.axhline(
            baseline_hpa_reward,
            color=COLOR_HPA,
            linestyle="--",
            linewidth=1.6,
            label=f"HPA Padrao 40%-75% ({baseline_hpa_reward:.1f})",
        )
    if baseline_random_reward is not None:
        ax1.axhline(
            baseline_random_reward,
            color=COLOR_RANDOM,
            linestyle=":",
            linewidth=1.7,
            label=f"Politica Aleatoria ({baseline_random_reward:.1f})",
        )

    ax1.set_title(
        "Curva de Aprendizado: Q-Learning (Off-Policy) vs. SARSA (On-Policy) — Cloud Auto-Scaling",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Recompensa Acumulada por Episodio", fontsize=10.5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.8, framealpha=0.94, ncol=2)

    # --- Painel Inferior: Taxa sem Downtime e Decaimento de Epsilon ---
    ax2.plot(
        ma_episodes,
        ma_survival,
        color=COLOR_PRIMARY,
        linewidth=2.0,
        label=f"Sobrevivencia Q-Learning (media {window})",
    )
    if sarsa_data is not None:
        sarsa_surv = _moving_average((1.0 - sarsa_data["downtime"]) * 100.0, window)
        sarsa_ep = sarsa_data["episode"][window - 1 :]
        ax2.plot(
            sarsa_ep,
            sarsa_surv,
            color=COLOR_SARSA,
            linewidth=1.8,
            linestyle="-.",
            label=f"Sobrevivencia SARSA (media {window})",
        )
    ax2.set_ylabel("Sobrevivencia (%)", color=COLOR_PRIMARY, fontsize=10.5)
    ax2.set_ylim(-5, 108)
    ax2.set_xlabel("Episodio de Treinamento", fontsize=10.5)
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax2_eps = ax2.twinx()
    ax2_eps.plot(
        episodes,
        epsilons,
        color="#64748B",
        linestyle="--",
        linewidth=1.4,
        alpha=0.85,
        label="Exploracao (epsilon)",
    )
    ax2_eps.set_ylabel("Epsilon (exploracao)", color="#475569", fontsize=10)
    ax2_eps.set_ylim(-0.05, 1.08)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_eps.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.8, framealpha=0.94)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_episode_timeline(
    trace: Dict[str, Any],
    output_path: str = "results/episode_timeline.png",
    title_suffix: str = "Agente Q-Learning (Politica Gulosa)",
) -> str:
    """
    Gera o Grafico 2: Linha do tempo de 1 episodio completo (24h) com 3 eixos:
        1. Trafego HTTP (Onda senoidal com ruido gaussiano)
        2. Quantidade de Servidores Ligados (Grafico em degraus)
        3. Carga Media de CPU (%) estabilizando na faixa ideal (40% a 75%)
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    hours = np.array(trace["hours"], dtype=np.float64)
    traffic = np.array(trace["traffic"], dtype=np.float64)
    servers = np.array(trace["servers"], dtype=np.float64)
    cpu = np.array(trace["cpu"], dtype=np.float64)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11.5, 9.0), sharex=True)

    # --- Eixo 1: Trafego HTTP (Onda) ---
    ax1.plot(hours, traffic, color=COLOR_TRAFFIC, linewidth=2.2, label="Trafego HTTP (req/s)")
    ax1.fill_between(hours, 0, traffic, color=COLOR_TRAFFIC, alpha=0.12)
    ax1.set_ylabel("Trafego (req/s)", fontsize=10.5)
    ax1.set_ylim(0, max(float(np.max(traffic)) * 1.15, 650.0))
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=9.5)
    ax1.set_title(
        f"Simulacao de 24 Horas — {title_suffix}\n"
        f"Retorno: {trace['total_reward']:.1f}  |  "
        f"CPU na Faixa Ideal (40%-75%): {trace['ideal_pct']:.1f}%  |  "
        f"Media de VMs: {trace['mean_servers']:.2f}  |  "
        f"Downtime: {'SIM' if trace['downtime'] else 'NAO'}",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    # --- Eixo 2: Quantidade de Servidores (Degraus) ---
    ax2.step(
        hours,
        servers,
        where="post",
        color=COLOR_SECONDARY,
        linewidth=2.4,
        label="Servidores Ligados (VMs)",
    )
    ax2.fill_between(hours, 0, servers, step="post", color=COLOR_SECONDARY, alpha=0.14)
    ax2.set_ylabel("Servidores (VMs)", fontsize=10.5)
    ax2.set_ylim(-0.3, 10.6)
    ax2.set_yticks(range(0, 11, 2))
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=9.5)

    # --- Eixo 3: Carga de CPU (%) ---
    ax3.axhspan(40, 75, color=COLOR_IDEAL_BG, alpha=0.18, label="Faixa Ideal (40% - 75%)")
    ax3.axhline(100, color=COLOR_RANDOM, linestyle="--", linewidth=1.6, label="Limite de Downtime (100%)")
    ax3.axhline(75, color="#15803D", linestyle=":", linewidth=1.0, alpha=0.7)
    ax3.axhline(40, color="#15803D", linestyle=":", linewidth=1.0, alpha=0.7)
    ax3.plot(
        hours,
        cpu,
        color=COLOR_PRIMARY,
        linewidth=2.2,
        marker="o",
        markersize=3.2,
        label="Carga Media de CPU (%)",
    )
    ax3.set_ylabel("Carga de CPU (%)", fontsize=10.5)
    ax3.set_xlabel("Hora do Dia (Ciclo de 24h)", fontsize=10.5)
    ax3.set_ylim(0, max(112.0, float(np.max(cpu)) + 8.0))
    ax3.set_xlim(0, 24)
    ax3.set_xticks(range(0, 25, 2))
    ax3.set_xticklabels([f"{h:02d}h" for h in range(0, 25, 2)])
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="upper left", fontsize=9.5, ncol=2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_policy_heatmap(
    q_table: np.ndarray,
    cpu_bin_size: int = 2,
    output_path: str = "results/policy_heatmap.png",
) -> str:
    """
    Gera um mapa de decisao da politica gulosa aprendida pi*(servidores, cpu),
    ilustrando as fronteiras de decisao entre Scale In, Manter e Scale Out.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Exclui linha servidores=0 (estado critico degenerado) para visualizacao 1..10
    sub_q = q_table[1:, :, :]
    greedy_actions = np.argmax(sub_q, axis=2).astype(np.float64)
    # Marca estados nunca visitados durante o treino (todos Q == 0) como -1 (branco)
    unvisited = np.all(np.isclose(sub_q, 0.0), axis=2)
    plot_grid = greedy_actions.copy()
    plot_grid[unvisited] = -1.0

    cmap = ListedColormap(["#F1F5F9", "#38BDF8", "#94A3B8", "#F97316"])

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.imshow(
        plot_grid,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=-1,
        vmax=2,
        extent=[0, 100, 0.5, 10.5],
    )

    ax.axvline(40, color="#15803D", linestyle="--", linewidth=1.8)
    ax.axvline(75, color="#15803D", linestyle="--", linewidth=1.8)

    ax.set_yticks(range(1, 11))
    ax.set_xticks(range(0, 105, 10))
    ax.set_xlabel("Carga Media de CPU Observada (%)", fontsize=10.5)
    ax.set_ylabel("Servidores Ligados (VMs)", fontsize=10.5)
    ax.set_title(
        "Mapa da Politica Aprendida pi*(Servidores, CPU) — Fronteiras de Auto-Scaling",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    legend_handles = [
        Patch(facecolor="#38BDF8", label="Acao 0: Scale In (-1 VM)"),
        Patch(facecolor="#94A3B8", label="Acao 1: Manter (0 VM)"),
        Patch(facecolor="#F97316", label="Acao 2: Scale Out (+1 VM)"),
        Patch(facecolor="#F1F5F9", edgecolor="#CBD5E1", label="Estado inatingivel / nao visitado"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=9.0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    from agent.agent import QLearningAgent, evaluate_policy, run_episode_trace
    from env.cloud_env import CloudAutoScalingEnv, HeuristicHPAPolicy, RandomPolicy

    env = CloudAutoScalingEnv()
    q_path = "results/q_table.npy"
    log_path = "results/training_log.csv"

    if not os.path.exists(q_path) or not os.path.exists(log_path):
        raise FileNotFoundError(
            "Arquivos de treinamento nao encontrados em 'results/'. "
            "Execute primeiro: ./.venv/bin/python main.py"
        )

    q_table = np.load(q_path)
    cpu_bin_size = 100 // (q_table.shape[1] - 1)
    agent = QLearningAgent(cpu_bin_size=cpu_bin_size)
    agent.q_table = q_table

    hpa_metrics = evaluate_policy(HeuristicHPAPolicy(40, 75), env, num_episodes=100, start_seed=1000)
    hpa_cons_metrics = evaluate_policy(HeuristicHPAPolicy(30, 65), env, num_episodes=100, start_seed=1000)
    rand_metrics = evaluate_policy(RandomPolicy(seed=42), env, num_episodes=100, start_seed=1000)

    plot_learning_curve(
        log_path=log_path,
        sarsa_log_path="results/sarsa_log.csv",
        output_path="results/learning_curve.png",
        baseline_hpa_reward=hpa_metrics["mean_reward"],
        baseline_hpa_cons_reward=hpa_cons_metrics["mean_reward"],
        baseline_random_reward=rand_metrics["mean_reward"],
    )
    plot_episode_timeline(
        trace=run_episode_trace(agent, env, seed=1000),
        output_path="results/episode_timeline.png",
    )
    plot_policy_heatmap(
        q_table=agent.q_table,
        cpu_bin_size=cpu_bin_size,
        output_path="results/policy_heatmap.png",
    )
    print("Graficos regenerados em results/.")

