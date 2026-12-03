"""
Simulador de trafego HTTP ao longo de um ciclo de 24 horas.

Modela variacoes diurnas (picos comerciais) e noturnas (vales de madrugada)
por meio de uma funcao senoidal combinada com ruido gaussiano (distribuicao normal),
simulando flutuacoes estocasticas reais de requisicoes em nuvem.
"""

from __future__ import annotations

from typing import Optional
import numpy as np


def generate_traffic_profile(
    num_steps: int = 48,
    base_load: float = 310.0,
    amplitude: float = 230.0,
    noise_std: float = 22.0,
    peak_hour: float = 14.0,
    min_traffic: float = 35.0,
    max_traffic: float = 750.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Gera um perfil estocastico de requisicoes HTTP ao longo de 24 horas.

    Cada servidor (VM) tem capacidade nominal de 100 unidades de trafego
    (equivalente a 100% de CPU). Assim, trafego = 540 demanda ~8 VMs para
    operar dentro da faixa ideal de 40% a 75% de CPU.

    Args:
        num_steps: Numero de passos discretos no ciclo de 24h (padrao: 48, 30 min/passo).
        base_load: Nivel medio de trafego ao longo do dia.
        amplitude: Amplitude da oscilacao senoidal entre pico diurno e vale noturno.
        noise_std: Desvio padrao do ruido gaussiano adicionado a cada passo.
        peak_hour: Hora do dia (0-24) correspondente ao pico maximo da senoide.
        min_traffic: Limite inferior fisico do trafego (evita valores negativos).
        max_traffic: Limite superior de saturacao do trafego.
        rng: Gerador aleatorio NumPy para reprodutibilidade.

    Returns:
        Vetor 1D de tamanho `num_steps` com a carga de trafego por passo.
    """
    if rng is None:
        rng = np.random.default_rng()

    hours = np.linspace(0.0, 24.0, num_steps, endpoint=False)
    # Deslocamento de fase para alinhar o maximo do seno (pi/2) com `peak_hour`
    phase_shift = peak_hour - 6.0
    seasonal_wave = base_load + amplitude * np.sin(2.0 * np.pi * (hours - phase_shift) / 24.0)

    # Ruido gaussiano independente por passo
    gaussian_noise = rng.normal(loc=0.0, scale=noise_std, size=num_steps)

    traffic = np.clip(seasonal_wave + gaussian_noise, min_traffic, max_traffic)
    return traffic.astype(np.float32)
