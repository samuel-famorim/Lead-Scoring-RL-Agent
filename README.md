# Cloud Auto-Scaling RL Agent (GBC063 — Inteligência Artificial)

Projeto prático de Aprendizado por Reforço (Reinforcement Learning) desenvolvido para a disciplina **GBC063 — Inteligência Artificial** (FACOM / UFU). O sistema implementa um ambiente customizado no padrão `gymnasium` (`CloudAutoScalingEnv`) e compara dois algoritmos clássicos de Aprendizado por Reforço — **Q-Learning (Off-Policy)** e **SARSA (On-Policy)** — contra três linhas de base para o problema de **Auto-Scaling Inteligente em Nuvem** (*Cloud Resource Management*).

O objetivo do agente é ajustar dinamicamente o número de servidores virtuais (VMs) ao longo de ciclos de 24 horas submetidos a picos diurnos e vales noturnos de tráfego HTTP, maximizando a estabilidade operacional (evitando *downtime* por saturação de CPU) e minimizando os custos financeiros de infraestrutura.

---

## 1. Modelagem do Processo de Decisão de Markov (MDP)

O problema de controle elástico de servidores é formalizado pela tupla $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$:

### 1.1 Espaço de Estados ($\mathcal{S}$)

Definido em `gymnasium.spaces.MultiDiscrete([11, 101])`, composto por duas variáveis discretas observadas a cada passo $t$:

| Variável | Domínio | Papel na Formulação do MDP |
|---|---|---|
| `servidores` ($N_t$) | $\{0, 1, \dots, 10\}$ | Quantidade de máquinas virtuais (VMs) ativas no instante $t$; determina diretamente o custo operacional e a capacidade total de processamento. |
| `cpu_media` ($U_t$) | $\{0, 1, \dots, 100\}$ (%) | Utilização média de CPU da frota no instante $t$, sintetizando a razão instantânea entre demanda HTTP e capacidade alocada. |

Cada episódio representa um ciclo contínuo de **24 horas**, discretizado em **48 passos** (intervalos de 30 minutos).

### 1.2 Espaço de Ações ($\mathcal{A}$)

Definido em `gymnasium.spaces.Discrete(3)`:

| Ação ($a_t$) | Operação | Efeito na Frota |
|---|---|---|
| `0` | **Scale In** | Desliga 1 servidor: $N_{t+1} = \max(0, N_t - 1)$ |
| `1` | **Manter** | Mantém a frota atual: $N_{t+1} = N_t$ |
| `2` | **Scale Out** | Liga 1 servidor: $N_{t+1} = \min(10, N_t + 1)$ |

### 1.3 Dinâmica de Transição ($\mathcal{P}$) e Simulador de Tráfego

O tráfego exógeno de requisições HTTP ao longo das 24 horas é modelado por uma onda senoidal (capturando vales noturnos às 02h e picos comerciais às 14h) somada a ruído gaussiano independente:

$$T(h) = \text{clip}\left(B + A \cdot \sin\left(\frac{2\pi(h - 8)}{24}\right) + \varepsilon_t,\; T_{\min},\; T_{\max}\right), \quad \varepsilon_t \sim \mathcal{N}(0, \sigma^2)$$

com $B = 310$, $A = 230$ e $\sigma = 22$ req/s. Os parâmetros do simulador foram calibrados com base no perfil operacional de instâncias virtuais do **Google Cloud Compute Engine (GCP)** (ex.: instância padrão `e2-standard-2` sob *Managed Instance Group Autoscaler*, cujo alvo padrão de CPU é ~60%, dentro da faixa de 40%–75%, com capacidade nominal modelada em 100 req/s por VM e faturamento linear *pay-as-you-go*). Assim, a carga média de CPU após a ação $a_t$ é dada por:

$$U_{t+1} = \begin{cases} 101\% & \text{se } N_{t+1} = 0 \text{ e } T_{t+1} > 0 \\ \dfrac{T_{t+1}}{N_{t+1}} & \text{caso contrário} \end{cases}$$

### 1.4 Função de Recompensa ($\mathcal{R}$) e Guarda-Corpo contra *Reward Hacking*

A função de recompensa equilibra disponibilidade (SLA), eficiência térmica/computacional e custo de nuvem:

| Condição / Componente | Recompensa | Justificativa |
|---|---|---|
| Saturação crítica ($U_{t+1} > 100\%$) | `-100` e término (`terminated = True`) | Penalização severa por *Downtime / Crash* do serviço. |
| Operação na faixa ideal ($40\% \le U_{t+1} \le 75\%$) | `+10` | Incentiva dimensionamento eficiente sem subutilização nem risco de sobrecarga. |
| Custo operacional de infraestrutura | `-5` por VM ligada ($-5 \cdot N_{t+1}$) | Pressiona o agente a desligar instâncias ociosas durante vales de tráfego. |
| Disponibilidade / SLA cumprido ($U_{t+1} \le 100\%$) | `+50` (por passo sem *downtime*) | **Guarda-corpo contra *reward hacking*** (detalhado abaixo). |

- **Fator de desconto:** $\gamma = 0{,}95$, balanceando a economia imediata de VMs com o risco futuro de saturação diante de picos iminentes.
- **Guarda-corpo contra *reward hacking*:** Sem um termo base de disponibilidade (SLA), o custo operacional em horários de pico (ex.: $7 \text{ VMs} \times -5 = -35$ por passo, somado a $+10$ ideal $= -25$ por passo) acumularia retornos negativos inferiores a $-100$ ao longo das 24 horas. Nesse cenário, um agente racional descobriria que forçar um *crash* logo no passo 1 (recebendo $-100$ e encerrando o episódio) maximizaria o retorno total. O bônus de disponibilidade de $+50$ garante que manter o serviço operacional — mesmo na capacidade máxima de 10 VMs ($+50 - 50 = 0$) — jamais renda menos do que derrubar o sistema, preservando integralmente o gradiente de preferência entre os custos por VM e o bônus da faixa ideal.

---

## 2. Justificativa da Hipótese de Markov

Um processo satisfaz a **Propriedade de Markov** quando a distribuição de probabilidade do próximo estado e da próxima recompensa depende exclusivamente do estado e da ação atuais, sendo condicionalmente independente de toda a trajetória anterior:

$$\mathbb{P}(S_{t+1} = s', R_{t+1} = r \mid S_t = s, A_t = a, S_{t-1}, A_{t-1}, \dots, S_0, A_0) = \mathbb{P}(S_{t+1} = s', R_{t+1} = r \mid S_t = s, A_t = a)$$

No domínio de *Cloud Auto-Scaling* modelado em `CloudAutoScalingEnv`, a decisão de realizar *Scale Out*, *Scale In* ou *Manter* no instante $t$ depende unicamente do par de variáveis instantâneas $(N_t, U_t)$ — a quantidade de VMs ativas e a carga média de CPU no instante $t$:

1. **Suficiência física da transição de capacidade:** A nova alocação $N_{t+1}$ depende exclusivamente de $N_t$ e da ação $a_t \in \{-1, 0, +1\}$, não havendo inércia oculta ou fila de eventos pendentes de passos remotos.
2. **Estatística suficiente da carga instantânea:** O produto $N_t \cdot U_t$ recupera diretamente a demanda instantânea $T_t$ observada no instante $t$, dispensando o histórico acumulado de requisições passadas para avaliar se a frota atual está subdimensionada ou superdimensionada.
3. **Aproximação sob tráfego exógeno estocástico (MDP compacto vs. POMDP):** Rigorosamente, como a tendência média da onda senoidal varia entre subida matinal e descida noturna, a omissão do relógio introduz uma leve observabilidade parcial (*POMDP*). Contudo, a presença do ruído gaussiano $\varepsilon_t$ absorve a variabilidade local e a opção deliberada pelo estado compacto $(N_t, U_t)$ evita que a política decore horários fixos — garantindo generalização para picos atípicos fora de hora e atingindo **100% de disponibilidade** em 100 dias inéditos de teste.

---

## 3. Determinismo Computacional e Ausência de Intervenção Humana

Diferentemente de sistemas interativos que dependem de julgamento subjetivo, preferências estéticas ou comportamento humano imprevisível (que exigiriam validação empírica com usuários reais em produção), o gerenciamento elástico de infraestrutura em nuvem é regido por **determinismo computacional** e leis físicas/matemáticas bem estabelecidas de capacidade e filas:

- A relação $U_t = T_t / N_t$ entre taxa de requisições, número de instâncias e saturação de CPU é objetiva, mensurável por telemetria de sistema operacional e independente de fatores humanos diretos.
- As penalizações de indisponibilidade (*downtime* acima de 100% de CPU) e o faturamento proporcional ao número de VMs ativas (*pay-as-you-go*) refletem diretamente contratos reais de SLA e modelos de cobrança de provedores de nuvem (AWS, GCP, Azure).
- A ausência de intervenção humana no laço de controle (*closed-loop autonomous control*) permite que o simulador reproduza fielmente a dinâmica crítica do problema, possibilitando milhares de ciclos de treinamento acelerado, reprodutibilidade exata via sementes aleatórias (`seed`) e comparação estatística justa entre políticas sem risco de indisponibilidade em ambientes produtivos.

---

## 4. Arquitetura dos Agentes e Escolha Algorítmica (Q-Learning vs. SARSA vs. DQN)

Foram implementados e comparados dois algoritmos tabulares de Diferença Temporal (*Temporal Difference*) em `agent/agent.py`, compartilhando exatamente os mesmos hiperparâmetros ($\alpha = 0{,}08$, $\gamma = 0{,}95$, $\epsilon: 1{,}0 \to 0{,}02$ com decaimento $0{,}9994$/episódio) e a discretização interna de CPU em faixas de 5% ($11 \times 21 = 231$ estados, $693$ pares estado-ação, alinhados exatamente a 40%, 75% e 100%):

- **Q-Learning (*Off-Policy*):** atualiza $Q(s_t, a_t)$ assumindo a melhor ação gulosa futura:
  $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[ r_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \Big]$$
- **SARSA (*On-Policy*):** atualiza $Q(s_t, a_t)$ usando a próxima ação $a_{t+1}$ efetivamente escolhida pela política exploratória $\epsilon$-greedy:
  $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[ r_{t+1} + \gamma Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t) \Big]$$

- **Efeito *Cliff Walking* (Sutton & Barto) em nuvem:** como exceder 100% de CPU impõe uma penalidade abrupta de $-100$ (um "penhasco"), o **SARSA** converge mais rápido em sobrevivência durante a fase de alta exploração e aprende uma política mais conservadora (mais VMs, menor variância e maior tempo na faixa ideal), enquanto o **Q-Learning** descobre a fronteira mais enxuta de custo-benefício, obtendo o maior retorno acumulado final.
- **Justificativa sobre Tabular vs. DQN:** dado o espaço discreto e compacto (`MultiDiscrete([11, 101])`), métodos tabulares garantem convergência estável em ~4 segundos de CPU sem instabilidade de aproximação neural. A migração para **DQN (Deep Q-Network)** em PyTorch é a extensão natural caso o estado passe a incluir variáveis contínuas adicionais (RAM, latência p99, I/O de disco e fila de *cold start* de VMs).

---

## 5. Resultados Experimentais

Para garantir rigor metodológico, os experimentos utilizaram separação estrita de sementes aleatórias:
- **Treinamento:** 10.000 episódios (sementes `10001` a `20000`).
- **Validação periódica (seleção do melhor checkpoint):** 50 episódios (sementes `0` a `49`).
- **Avaliação final (teste inédito):** 100 episódios independentes (sementes `1000` a `1099`), comparando **5 políticas**:
  1. **Política Aleatória:** escolhe ações uniformemente ao acaso.
  2. **HPA Padrão (40%–75%):** regra reativa clássica (`CPU > 75%` $\to$ *Scale Out*; `CPU < 40%` e `VMs > 1` $\to$ *Scale In*).
  3. **HPA Conservadora (30%–65%):** regra reativa ajustada com margem extra de segurança contra picos de ruído.
  4. **Agente SARSA (*On-Policy*):** agente RL tabular conservador.
  5. **Agente Q-Learning (*Off-Policy*):** agente RL tabular focado no retorno ótimo.

### 5.1 Comparativo Quantitativo (100 Dias Inéditos de Teste)

| Política | Retorno Médio ($\pm$ DP) | Episódios sem Downtime | Tempo na Faixa Ideal (40%–75%) | Média de VMs Ligadas |
|---|---|---|---|---|
| Aleatória | `254,2 ± 312,6` | `7,0%` | `32,6%` | `2,60` |
| HPA Padrão (40%–75%) | `666,9 ± 649,2` | `42,0%` | `48,8%` | `3,15` |
| HPA Conservadora (30%–65%) | `1004,8 ± 433,3` | `79,0%` | `65,4%` | `5,28` |
| **Agente SARSA (On-Policy)** | **`1421,5 ± 21,3`** | **`100,0%`** | **`76,4%`** | **`5,48`** |
| **Agente Q-Learning (Off-Policy)** | **`1478,5 ± 28,6`** | **`100,0%`** | **`61,8%`** | **`4,95`** |

Mesmo quando a heurística fixa é calibrada com folga (**HPA Conservadora 30%–65%**), ela ainda sofre *downtime* em **21% dos dias** e consome **5,28 VMs em média** — mais caro do que o **Q-Learning (`4,95` VMs)**, que alcança **100% de disponibilidade** e **+47,1% de retorno acima da HPA Conservadora** (**+121,7% acima da HPA Padrão**). O **SARSA**, por sua vez, reproduz fielmente o comportamento clássico de *Cliff Walking*: mantém a menor variância (`±21,3`) e o maior tempo na faixa ideal (`76,4%`), ao custo de ~0,5 VM adicional em média.

### 5.2 Curva de Aprendizado

![Curva de Aprendizado](results/learning_curve.png)

### 5.3 Linha do Tempo de 1 Episódio Completo (24 Horas)

![Linha do Tempo 24h](results/episode_timeline.png)

### 5.4 Mapa da Política Aprendida $\pi^*(\text{Servidores}, \text{CPU})$

![Mapa da Politica Aprendida](results/policy_heatmap.png)

---

## 6. Estrutura do Repositório

```text
.
├── env/
│   ├── __init__.py
│   └── cloud_env.py            # Ambiente Gymnasium (CloudAutoScalingEnv) e baselines (Aleatoria e HPA)
├── agent/
│   ├── __init__.py
│   └── agent.py                # Agentes Q-Learning (Off-Policy) e SARSA (On-Policy)
├── utils/
│   ├── __init__.py
│   ├── traffic.py              # Simulador de trafego HTTP senoidal 24h com ruido gaussiano
│   └── plot.py                 # Geracao dos graficos academicos com Matplotlib
├── docs/
│   ├── apresentacao.html       # Slides interativos no padrao visual FACOM/UFU
│   └── apresentacao.pdf        # Apresentacao exportada em PDF (16:9)
├── results/
│   ├── training_log.csv        # Historico episodio a episodio (Q-Learning)
│   ├── sarsa_log.csv           # Historico episodio a episodio (SARSA)
│   ├── evaluation_summary.csv  # Resumo comparativo das 5 politicas em 100 dias ineditos
│   ├── q_table.npy             # Tabela Q treinada (Q-Learning)
│   ├── sarsa_q_table.npy       # Tabela Q treinada (SARSA)
│   ├── learning_curve.png      # Grafico 1: Q-Learning vs SARSA + baselines
│   ├── episode_timeline.png    # Grafico 2: Linha do tempo 24h (Trafego, VMs, CPU%)
│   └── policy_heatmap.png      # Grafico 3: Fronteiras de decisao da politica aprendida
├── main.py                     # Pipeline completo: treino, avaliacao comparativa e plots
├── requirements.txt            # Dependencias do projeto
└── README.md                   # Documentacao academica
```

---

## 7. Como Executar

### 7.1 Instalação das Dependências

Recomenda-se a utilização de um ambiente virtual Python (3.10+):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 7.2 Executar Treinamento, Avaliação e Geração dos Gráficos

Para rodar o pipeline completo (treino de 10.000 episódios, avaliação em 100 sementes de teste e geração dos 3 gráficos em `results/`):

```bash
./.venv/bin/python main.py
```

Para apenas regenerar os gráficos a partir dos artefatos salvos em `results/`:

```bash
./.venv/bin/python -m utils.plot
```
