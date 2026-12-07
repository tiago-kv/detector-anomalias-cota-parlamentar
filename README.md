# Detector de Anomalias e Priorização de Auditoria — Cota Parlamentar (CEAP 2024–2025)

[![CI — Testes de Detecção de Anomalias CEAP](https://github.com/tiago-kv/detector-anomalias-cota-parlamentar/actions/workflows/ci.yml/badge.svg)](https://github.com/tiago-kv/detector-anomalias-cota-parlamentar/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)
![Dados Oficiais](https://img.shields.io/badge/Dados-C%C3%A2mara%20dos%20Deputados%20CEAP%202024--2025-059669.svg)
![Compliance & Grafos](https://img.shields.io/badge/Stack-DuckDB%20%7C%20IF%20%7C%20LOF%20%7C%20SHAP%20%7C%20NetworkX-1d4ed8.svg)

Projeto ponta a ponta de **Compliance, Antifraude e Auditoria Pública** sobre **442.023 registros oficiais** da **Cota para o Exercício da Atividade Parlamentar (CEAP — Câmara dos Deputados, 2024 e 2025, R\$ 514,36 milhões em desembolsos positivos)**, combinando:
- **Engenharia de Features Comportamentais em DuckDB + Pandas** (separação auditável de 19.897 estornos, MAD Z-Score por subcota e subcota+UF, fracionamento no mesmo dia, concentração HHI de fornecedores e calendário de recesso/fim de semana);
- **Ensemble Não Supervisionado de Consenso:** Baseline **Robust MAD Z-Score** + **Isolation Forest** + **LOF estratificado por subcota (distância Manhattan L1)** combinados por fusão de cauda superior (`-log(1 - p)`);
- **Explicabilidade Individual via SHAP (`TreeExplainer`)** gerando *reason codes* auditáveis por nota fiscal;
- **Análise de Grafos Bipartidos (`NetworkX`)** `Parlamentar ↔ Fornecedor` mapeando *single-client vendors*, *hubs* nacionais e comunidades regionais.

> **Aviso de Ética e Compliance:** Anomalias estatísticas, escores de consenso e concentração em grafos são **sinais técnicos de priorização para revisão humana de auditoria**, e **não** configuram acusação ou comprovação de fraude. Casos exemplares exibem subcota, UF, valor, data e máscara parcial do identificador.

---

## Principais Resultados Executivos (CEAP 2024–2025)

| Pergunta de Auditoria / Negócio | Achado Quantificado (422.126 desembolsos positivos | R\$ 514,36 mi) |
| :--- | :--- |
| **Q1 — Redução do Esforço de Auditoria (`Lift@K` e `2024 → 2025`)** | Auditando apenas **2% das notas (`8.443` notas — redução de 98% do esforço manual)**, o **Ensemble de Consenso** captura **`47,7%` do volume financeiro de alto risco (`Lift 23,8x`)** e **`37,4%` dos casos multi-sinal (`Lift 18,7x`)**, superando todos os modelos isolados. No **Top 5% (−95% notas)** captura **`81,5%` do valor de risco (`Lift 16,3x`)**; no treino **2024 → teste 2025 *out-of-time*** mantém `Lift@5% = 13,0x` com **55/100 fornecedores** persistentes. |
| **Q2 — Consenso Anti-Ruído & Tipologias por Subcota** | Exigir consenso **`IF ∩ LOF`** no Top 5% reduz a fila de alertas em **−83,8%** (`21.107` → `3.410` notas) enquanto eleva a precisão de alto risco de **`19,8%` → `31,1%` (+57% relativo)**. *Divulgação Parlamentar* (`R$ 43,4 mi` no Top 2%) e *Manutenção de Escritório* (`R$ 15,2 mi`) concentram valores extremos e fornecedores exclusivos, enquanto *Alimentação* (`53,2%`) e *Locação de Veículos* (`42,7%`) destacam fracionamento/duplicidade. |
| **Q3 — Grafo Bipartido `Parlamentar ↔ Fornecedor` (`NetworkX`)** | Rede de **628 parlamentares ↔ 32.363 fornecedores (`72.390` arestas)** com estrutura bimodal e alta modularidade regional (`Q = 0,760`): **556 CNPJs exclusivos de alto valor (grau = 1, $\ge$ R\$ 100 mil)** movimentam **R\$ 107,81 milhões (`20,96%` de toda a CEAP)** — liderados por *Divulgação* (`324 CNPJs`, R\$ 67,4 mi) — enquanto apenas **183 *hubs* nacionais (`0,57%`)** movem **R\$ 132,10 mi (`25,68%`)**. |

---

## 1. Auditoria de Qualidade e Panorama Exploratório (`01_eda.ipynb`)

![Subcotas e Distribuição Heavy-Tailed](reports/figures/01_eda_distribuicao_subcotas_heavy_tail.png)
![Evolução Mensal e Heterogeneidade por UF](reports/figures/02_eda_concentracao_uf_temporal.png)
![Red Flags Exploratórios e Funil de Auditoria](reports/figures/03_eda_red_flags_exploratorios.png)

---

## 2. Benchmark de Detectores, Explicabilidade SHAP e Grafos (`02_model.ipynb`)

### Comparativo de Eficiência de Auditoria — Top 2% das Notas (`8.443` notas | −98% de esforço)

| Detector Não Supervisionado | Recall Alto Risco | Lift Alto Risco | Valor de Risco Capturado | Lift Valor Risco | Recall Duplicatas Exatas (*held-out*) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ensemble de Consenso (`IF + LOF + MAD`) ★** | **37,44%** | **18,72x** | **47,66%** | **23,83x** | **3,72%** |
| **Isolation Forest (global)** | 29,87% | 14,93x | 40,62% | 20,31x | 3,61% |
| **Baseline Estatístico (`Robust MAD`)** | 29,73% | 14,87x | 34,04% | 17,02x | 2,88% |
| **LOF Estratificado (`subcota, L1`)** | 6,66% | 3,33x | 6,72% | 3,36x | 2,40% |

![Curva de Captura de Auditoria e Estabilidade 2024->2025](reports/figures/04_model_lift_curva_captura_auditoria.png)
![Consenso Anti-Ruído e Tipologias por Subcota](reports/figures/05_model_consenso_subcotas.png)
![Explicabilidade Global e Local via SHAP](reports/figures/06_model_shap_explicabilidade.png)
![Análise de Grafo Bipartido Parlamentar <-> Fornecedor](reports/figures/07_grafo_parlamentar_fornecedor.png)

---

## 3. Estrutura do Repositório e Governança

```text
detector-anomalias-cota-parlamentar/
├── .github/workflows/ci.yml           # CI: pytest -v em Python 3.11 (base sintética CEAP)
├── data/
│   ├── raw/                           # Ignorado no Git (CSVs/ZIPs oficiais 2024–2025 ~150 MB)
│   └── processed/                     # Ignorado no Git (ceap_features.parquet e ceap_scored.parquet)
├── notebooks/
│   ├── 01_eda.ipynb                   # Auditoria de estornos, heavy-tail, sazonalidade e red flags
│   └── 02_model.ipynb                 # Lift@K, consenso IF∩LOF, SHAP e grafo bipartido NetworkX
├── reports/
│   ├── figures/                       # 7 figuras executivas 300 DPI (01 a 07)
│   ├── data_quality_summary.json      # Auditoria leve de estornos, contagens e prevalência
│   ├── anomaly_metrics.json           # Curvas Lift@K, OOT 2024->2025, concordância e SHAP
│   └── graph_metrics.json             # Métricas da rede NetworkX, exclusivos e comunidades
├── src/
│   ├── config.py                      # Caminhos portáteis pathlib e URLs oficiais da CEAP
│   ├── download_data.py               # Download idempotente ZIP/CSV com truststore + retry
│   ├── features.py                    # ETL DuckDB + Pandas, MAD, fracionamento e HHI
│   ├── models.py                      # MAD, Isolation Forest, LOF por subcota, Ensemble e SHAP
│   └── graph_analysis.py              # Rede bipartida NetworkX (exclusivos, hubs, modularidade)
├── tests/
│   └── test_pipeline.py               # Suíte pytest (portabilidade, estornos, ensemble, SHAP, grafo)
├── DECISOES.md                        # Decisões metodológicas, iteração do LOF e ética
├── PLANO_EXECUCAO.md                  # Escopo, perguntas de auditoria e critérios de aceite
├── RELATORIO_ENTREGA.md               # Balanço final consolidado e comandos de publicação
└── requirements.txt                   # Dependências fixadas (Python 3.11)
```

---

## 4. Como Reproduzir Localmente

```bash
# 1. Clonar e criar ambiente virtual isolado (Python 3.11)
git clone https://github.com/tiago-kv/detector-anomalias-cota-parlamentar.git
cd detector-anomalias-cota-parlamentar
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Baixar os dados oficiais da CEAP (2024–2025) e rodar o pipeline completo
python -m src.download_data
python -m src.features
python -m src.models
python -m src.graph_analysis

# 4. Executar suíte de testes automatizados (sem rede, base sintética)
pytest -v
```
