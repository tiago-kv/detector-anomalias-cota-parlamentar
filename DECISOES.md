# Registro de Decisões Técnicas — Detector de Anomalias na Cota Parlamentar (CEAP)

Este documento registra as decisões de engenharia de dados, modelagem não supervisionada, explicabilidade SHAP, análise de grafos e ética de compliance para defesa em entrevistas técnicas.

---

## 1. Tratamento Explícito de Estornos e Glosas (`vlrLiquido <= 0`)
- **Decisão:** Auditar e separar despesas com `vlrLiquido <= 0` antes da modelagem de anomalias, preservando sua contagem e volume no relatório `reports/data_quality_summary.json`.
- **Achado real:** Dos **442.023 registros oficiais (2024–2025)**, exatamente **19.897 (`4,50%`, total de −R\$ 23,62 milhões)** correspondem a estornos/reembolsos não positivos (majoritariamente bilhetes aéreos cancelados). Removê-los de forma auditável deixou **422.126 desembolsos positivos** somando **R\$ 514,36 milhões**.

## 2. LOF Estratificado por Subcota com Distância Manhattan (L1) e Escala Contínua
- **Decisão:** Executar o **Local Outlier Factor (LOF)** estratificado dentro de cada subcota (amostra de referência de até 20 mil notas + `novelty=True` nas subcotas mais volumosas) utilizando **StandardScaler + distância Manhattan (L1)** exclusivamente nas 9 features comportamentais contínuas, preservando o escore de intensidade global em vez de forçar cota fixa de 2% em subcotas de baixo risco (como *Combustíveis*).
- **Por quê (evidência de iteração empírica):** Em teste inicial usando `RobustScaler` sobre variáveis binárias (`0/1` com IQR zero) + percentil intra-subcota, o LOF teve `Lift@2% = 1,3x` porque distâncias colapsavam em notas idênticas de baixo valor. Ajustar a geometria (L1 + features contínuas + preservação global) elevou o LOF para `Lift@2% = 3,3x` / `Lift@5% = 6,1x` em valor e permitiu que o **Ensemble de Consenso superasse todos os detectores individuais**.

## 3. Fusão por Cauda Superior (`-log(1 - p)`) e Consenso Anti-Ruído (Perguntas 1 e 2)
- **Decisão:** Combinar **Isolation Forest (45%) + LOF Estratificado (30%) + Baseline Robust MAD (25%)** via transformação de cauda superior $-\log(1 - p)$ (que prioriza concordância genuína no Top 1%–5% em vez de médias lineares diluídas).
- **Achados empíricos:**
  - **Superação de todos os detectores individuais no Top 1% e Top 2%:** auditando apenas **2% das notas (`8.443` notas — redução de 98% do esforço)**, o **Ensemble** captura **`47,7%` do volume financeiro de alto risco (`Lift 23,8x`)** e **`37,4%` das notas multi-sinal (`Lift 18,7x`)**, superando Isolation Forest (`40,6%` / `29,9%`), Baseline MAD (`34,0%` / `29,7%`) e LOF (`6,7%` / `6,7%`), além de liderar em **duplicatas exatas *held-out*** (`3,72%` vs `3,61%` IF e `2,88%` MAD).
  - **Filtragem de ruído por interseção (`IF ∩ LOF`):** exigir consenso entre Isolation Forest e LOF no Top 5% corta a fila de `21.107` alertas para **`3.410` alertas prioritários (−83,8% de ruído)** enquanto eleva a precisão de alto risco multi-sinal de **`19,8%` → `31,1%` (+57% relativo)**.

## 4. Validação Sem Vazamento Circular, Generalização `2024 → 2025` e SHAP
- **Decisão:** Manter os *red flags* binários objetivos (incluindo `valor_duplicado_exato_flag`, 100% *held-out*) fora da matriz de treino dos detectores; validar a estabilidade *out-of-time* treinando Isolation Forest apenas em **2024 (`221.119` notas)** e pontuando **2025 (`201.007` notas)**; explicar as Top-500 anomalias com `shap.TreeExplainer`.
- **Achados:** O modelo treinado em 2024 manteve integralmente a capacidade de captura em 2025 (**`Lift@5%` em valor: `12,88x` em 2024 → `13,01x` em 2025**), com **55 de 100 fornecedores** do Top-100 de 2024 persistindo no Top-100 de 2025. No SHAP, os maiores vetores de risco foram **desvio robusto na subcota (MAD = 2,35)**, **desvio robusto na subcota+UF (1,71)** e **peso da nota no mês do parlamentar (1,57)**.

## 5. Grafo Bipartido NetworkX e Ética de Compliance (Pergunta 3)
- **Decisão:** Modelar a rede bipartida ponderada `Parlamentar ↔ Fornecedor` (`628` parlamentares, `32.363` fornecedores, `72.390` arestas) e detectar comunidades modulares no núcleo financeiro (arestas $\ge$ R\$ 20 mil). Nos relatórios públicos, adotar **máscara parcial de CNPJ/CPF** (`XX.XXX.***/****-XX`) e explicitar que anomalia estatística indica priorização de auditoria, não fraude comprovada.
- **Achado estrutural:** A rede exibe distribuição fortemente bimodal e alta modularidade regional (`Q = 0,760`): **556 CNPJs exclusivos de alto valor** (grau = 1 e receita $\ge$ R\$ 100 mil) concentram **R\$ 107,81 milhões (`20,96%` de toda a CEAP)** — liderados por *Divulgação Parlamentar* (`324 CNPJs`, R\$ 67,35 mi), *Locação de Veículos* (`117 CNPJs`, R\$ 21,88 mi) e *Manutenção de Escritório* (`95 CNPJs`, R\$ 15,69 mi) — enquanto apenas **183 *hubs* nacionais (0,57% dos fornecedores)** movimentam **R\$ 132,10 milhões (`25,68%`)**, dominados por companhias aéreas e telecomunicações.
