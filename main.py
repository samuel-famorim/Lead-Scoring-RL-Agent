"""
Script principal do projeto Cloud Auto-Scaling RL Agent (GBC063 - IA).

Executa o pipeline completo:
    1. Instancia o ambiente customizado CloudAutoScalingEnv (Gymnasium);
    2. Treina dois agentes de RL: Q-Learning (Off-Policy) e SARSA (On-Policy);
    3. Avalia e compara 5 politicas (Aleatoria, HPA 40%-75%, HPA Conservadora 30%-65%,
       SARSA e Q-Learning) em 100 episodios ineditos de teste (sementes 1000..1099);
    4. Gera os graficos comparativos de aprendizado, linha do tempo 24h e politica.
"""

from __future__ import annotations

import csv
import os

from agent.agent import QLearningAgent, SARSAAgent, evaluate_policy, run_episode_trace
from env.cloud_env import CloudAutoScalingEnv, HeuristicHPAPolicy, RandomPolicy
from utils.plot import (
    plot_episode_timeline,
    plot_learning_curve,
    plot_policy_heatmap,
)


def save_evaluation_csv(results: list[dict], output_path: str) -> None:
    """Salva o resumo comparativo das politicas em arquivo CSV."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fieldnames = [
        "policy",
        "episodes",
        "mean_reward",
        "std_reward",
        "survival_rate",
        "mean_ideal_pct",
        "mean_servers",
        "mean_steps",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(
                {
                    "policy": row["policy"],
                    "episodes": row["episodes"],
                    "mean_reward": round(row["mean_reward"], 2),
                    "std_reward": round(row["std_reward"], 2),
                    "survival_rate": round(row["survival_rate"], 2),
                    "mean_ideal_pct": round(row["mean_ideal_pct"], 2),
                    "mean_servers": round(row["mean_servers"], 2),
                    "mean_steps": round(row["mean_steps"], 2),
                }
            )


def main() -> None:
    os.makedirs("results", exist_ok=True)

    env = CloudAutoScalingEnv()

    print("=" * 84)
    print("TREINAMENTO DOS AGENTES DE RL (Q-LEARNING & SARSA) — CLOUD AUTO-SCALING (GBC063)")
    print("=" * 84)
    print(
        f"Espaco de Observacao: {env.observation_space} | "
        f"Espaco de Acoes: {env.action_space} | Passos/Dia: {env.episode_steps}\n"
    )

    shared_params = dict(
        num_servers_states=env.max_servers + 1,
        num_actions=env.action_space.n,
        cpu_bin_size=5,
        learning_rate=0.08,
        discount_factor=0.95,
        epsilon_start=1.0,
        epsilon_end=0.02,
        epsilon_decay=0.9994,
        seed=42,
    )

    # 1. Treinamento Q-Learning (Off-Policy)
    print("--- [1/2] Treinando Q-Learning (Off-Policy) ---")
    q_agent = QLearningAgent(**shared_params)
    q_agent.train(
        env=env,
        episodes=10000,
        eval_every=1000,
        eval_seeds=50,
        log_path="results/training_log.csv",
        save_path="results/q_table.npy",
        verbose=True,
    )

    # 2. Treinamento SARSA (On-Policy)
    print("\n--- [2/2] Treinando SARSA (On-Policy) ---")
    sarsa_agent = SARSAAgent(**shared_params)
    sarsa_agent.train(
        env=env,
        episodes=10000,
        eval_every=1000,
        eval_seeds=50,
        log_path="results/sarsa_log.csv",
        save_path="results/sarsa_q_table.npy",
        verbose=True,
    )

    # 3. Avaliacao comparativa rigorosa em 100 dias ineditos (sementes 1000..1099)
    # Separacao estrita: validacao usa sementes 0..49, treino usa 10001..20000
    policies = [
        RandomPolicy(seed=42),
        HeuristicHPAPolicy(low_threshold=40, high_threshold=75, name="HPA Padrao (40%-75%)"),
        HeuristicHPAPolicy(low_threshold=30, high_threshold=65, name="HPA Conservadora (30%-65%)"),
        sarsa_agent,
        q_agent,
    ]

    eval_results = []
    print("\n" + "=" * 88)
    print("AVALIACAO COMPARATIVA (100 EPISODIOS INEDITOS — SEMENTES 1000 A 1099)")
    print("=" * 88)
    print(
        f"{'Politica':<32} | {'Retorno Medio':>15} | {'Sem Downtime':>12} | "
        f"{'CPU Ideal':>10} | {'VMs Media':>9}"
    )
    print("-" * 88)

    for policy in policies:
        metrics = evaluate_policy(policy, env, num_episodes=100, start_seed=1000)
        eval_results.append(metrics)
        print(
            f"{metrics['policy']:<32} | "
            f"{metrics['mean_reward']:7.1f} +- {metrics['std_reward']:5.1f} | "
            f"{metrics['survival_rate']:11.1f}% | "
            f"{metrics['mean_ideal_pct']:9.1f}% | "
            f"{metrics['mean_servers']:9.2f}"
        )

    save_evaluation_csv(eval_results, "results/evaluation_summary.csv")

    random_mean = eval_results[0]["mean_reward"]
    hpa_std_mean = eval_results[1]["mean_reward"]
    hpa_cons_mean = eval_results[2]["mean_reward"]

    # 4. Geracao dos graficos academicos
    curve_path = plot_learning_curve(
        log_path="results/training_log.csv",
        sarsa_log_path="results/sarsa_log.csv",
        output_path="results/learning_curve.png",
        window=150,
        baseline_hpa_reward=hpa_std_mean,
        baseline_hpa_cons_reward=hpa_cons_mean,
        baseline_random_reward=random_mean,
    )

    trace = run_episode_trace(q_agent, env, seed=1000)
    timeline_path = plot_episode_timeline(
        trace=trace,
        output_path="results/episode_timeline.png",
        title_suffix="Agente Q-Learning (Politica Gulosa)",
    )

    heatmap_path = plot_policy_heatmap(
        q_table=q_agent.q_table,
        cpu_bin_size=q_agent.cpu_bin_size,
        output_path="results/policy_heatmap.png",
    )

    print("\n" + "=" * 88)
    print("ARTEFATOS GERADOS COM SUCESSO:")
    print(f"  - Logs de treino   : results/training_log.csv, results/sarsa_log.csv")
    print(f"  - Tabelas Q        : results/q_table.npy, results/sarsa_q_table.npy")
    print(f"  - Resumo 100 dias  : results/evaluation_summary.csv")
    print(f"  - Grafico 1 (Curva): {curve_path}")
    print(f"  - Grafico 2 (24h)  : {timeline_path}")
    print(f"  - Grafico 3 (Mapa) : {heatmap_path}")
    print("=" * 88)

    env.close()


if __name__ == "__main__":
    main()
