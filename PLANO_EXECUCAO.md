# Plano de Execução — Detector de Anomalias e Priorização de Auditoria na CEAP (2024–2025)

## 1. Contexto de Negócio e Compliance
- **Área:** Compliance, Auditoria Pública e Antifraude.
- **Problema:** A Cota para o Exercício da Atividade Parlamentar (CEAP) da Câmara dos Deputados registra centenas de milhares de notas fiscais por ano em dezenas de subcotas heterogêneas (de cafés/combustíveis a divulgação parlamentar e locação de aeronaves). Auditar manualmente 100% das notas é operacionalmente inviável.
- **Solução:** Motor não supervisionado de **priorização de auditoria** baseado em consenso entre múltiplos detectores (**Robust MAD Z-Score**, **Isolation Forest** e **Local Outlier Factor estratificado por subcota**), enriquecido com **explicabilidade SHAP por nota** (*reason codes*) e **análise de grafos bipartidos `Parlamentar ↔ Fornecedor` (NetworkX)**.
- **Princípio Ético de Compliance:** Anomalias estatísticas e estruturais representam **sinais técnicos de priorização para revisão humana**, e **não** comprovação de fraude ou ilícito. Todos os casos explicados utilizam subcota, UF, valor, data e máscara parcial de identificador.

---

## 2. As 3 Perguntas de Negócio / Auditoria
1. **Pergunta 1 (Eficiência de Auditoria — Lift@K):** Qual é o impacto da priorização pelo **ensemble não supervisionado de consenso** na redução do volume de notas auditadas para capturar os principais focos de risco financeiro e *red flags* objetivos (**Lift@1%, 2% e 5%**), e quão estável é essa captura de `2024 → 2025` (*out-of-time*)?
2. **Pergunta 2 (Tipologias e Filtragem de Ruído):** Quais tipologias de anomalia predominam por subcota (divulgação parlamentar, locação de veículos, consultorias, passagens, combustíveis) e como o **consenso entre Isolation Forest, LOF estratificado e MAD Z-Score** reduz falsos positivos de detectores isolados?
3. **Pergunta 3 (Estrutura de Rede — Grafos NetworkX):** O que a rede bipartida `Parlamentar ↔ Fornecedor (CNPJ/CPF)` revela sobre concentração de receita (HHI), **fornecedores exclusivos de alto valor (*single-client vendors*)**, *hubs* e comunidades estruturais?

---

## 3. Fonte Pública Oficial e Governança
- **Câmara dos Deputados — Dados Abertos da CEAP:**
  - `https://www.camara.leg.br/cotas/Ano-2024.csv.zip` (~7,20 MB compactado)
  - `https://www.camara.leg.br/cotas/Ano-2025.csv.zip` (~6,61 MB compactado)
- **Governança:** `data/raw/*`, `data/processed/*` (`*.parquet`) e `.venv/` são bloqueados no `.gitignore`. Apenas métricas leves em `reports/*.json` e gráficos executivos em `reports/figures/*.png` são versionados no Git.

---

## 4. Estratégia de Validação Sem Rótulos Verdadeiros
Como despesas públicas não dispõem de rótulos públicos de "fraude confirmada", o rigor metodológico apoia-se em **3 pilares independentes** (evitando vazamento circular — nenhum *red flag* de avaliação entra como feature nos modelos!):
1. **Proxies Objetivos de Risco de Auditoria (*Red Flags*):**
   - Notas duplicadas exatas ou fracionadas no mesmo dia/fornecedor/parlamentar;
   - Valor extremo na subcota ($|z_{\text{MAD}}| \ge 4{,}0$);
   - Fornecedor exclusivo de alto valor (*single-client vendor*: HHI $\ge 0{,}90$ e receita anual $\ge$ R\$ 100 mil);
   - Despesa de alto valor em fim de semana/recesso parlamentar ou emitida sem CNPJ válido.
2. **Concordância Entre Famílias de Detectores:** correlação de postos de Spearman e sobreposição de Jaccard nos Top 1%, 2% e 5% entre MAD Z-Score, Isolation Forest, LOF estratificado e Ensemble.
3. **Estabilidade Temporal *Out-of-Time* (`2024 → 2025`):** treinar o Isolation Forest exclusivamente nas despesas de **2024**, pontuar **2025** sem reajuste e medir preservação de Lift@1%/2%/5% e persistência de fornecedores de risco.

---

## 5. Etapas e Critérios de Aceite
- **Etapa 1 (Papel 1):** Estrutura do repositório, governança Git, `PLANO_EXECUCAO.md`, `DECISOES.md`, `requirements.txt`, `README.md` e commit inicial limpo na `main`.
- **Etapa 2 (Papel 2a):** `.venv` Python 3.11 + kernel `ceap-fraud-venv`, coleta real CEAP 2024–2025 em `data/raw/`, ETL DuckDB + features comportamentais em `data/processed/ceap_features.parquet`, execução de `notebooks/01_eda.ipynb` e figuras `01`–`03`.
- **Etapa 3 (Papel 2b):** `src/models.py` (MAD, Isolation Forest, LOF por subcota, Ensemble, `2024 → 2025`, SHAP e Lift@K), `src/graph_analysis.py` (NetworkX bipartido), execução de `notebooks/02_model.ipynb`, figuras `04`–`07` e consolidação de `DECISOES.md`.
- **Etapa 4 (Papel 3):** `tests/test_pipeline.py` (base sintética CEAP, 100% PASS), `.github/workflows/ci.yml` em Python 3.11, `README.md` executivo final, `RELATORIO_ENTREGA.md` e auditoria Git limpa.
