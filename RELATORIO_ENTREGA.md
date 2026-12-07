# Relatório de Entrega — Projeto 5 (`detector-anomalias-cota-parlamentar`)

**Repositório:** `detector-anomalias-cota-parlamentar` (branch `main`, ambiente Python `3.11.8` isolado)  
**Tema:** Compliance e Antifraude — Detecção Não Supervisionada de Anomalias, Explicabilidade SHAP e Análise de Grafos na Cota Parlamentar (CEAP 2024–2025)  
**Fonte Pública Oficial:** Câmara dos Deputados — Dados Abertos da CEAP (`Ano-2024.csv.zip` e `Ano-2025.csv.zip`)

---

## 1. Resumo das Etapas Concluídas (Papéis 1, 2 e 3)

1. **Papel 1 — Arquiteto de Dados e Compliance:**
   - Criada estrutura modular padrão, `.gitignore` rigoroso (bloqueando `.venv/`, `.env`, `data/raw/*`, `data/processed/*`, `*.parquet`, `*.duckdb`, `*.zip`, `*.csv` pesados e modelos binários), `PLANO_EXECUCAO.md` e `DECISOES.md`, com commit inicial limpo na `main`.
2. **Papel 2 — Engenheiro de Dados e Cientista de Antifraude:**
   - Criado `.venv` (Python `3.11.8`) + kernel dedicado `ceap-fraud-venv` (`--sys-prefix`), com 15 pacotes fixados em `requirements.txt` (`duckdb==2.0.1`, `scikit-learn==1.9.1`, `shap==0.51.0`, `networkx==3.6.1`, `pytest==9.2.0`, etc.).
   - Baixados os dados oficiais completos de **2024 (`78,06 MB` CSV)** e **2025 (`71,70 MB` CSV)** em `data/raw/` (ignorados no Git) e processados via DuckDB + Pandas (`src/features.py`): **442.023 registros brutos** → **19.897 estornos/não positivos (`4,50%`, −R\$ 23,62 mi)** auditados e separados → **422.126 desembolsos positivos (R\$ 514,36 milhões)** com 15 features comportamentais contínuas.
   - Implementados `src/models.py` (Baseline Robust MAD, Isolation Forest, LOF estratificado por subcota com distância L1, Ensemble de Consenso por fusão de cauda `-log(1-p)`, validação *out-of-time* `2024 → 2025` e explicabilidade `shap.TreeExplainer`) e `src/graph_analysis.py` (grafo bipartido `NetworkX` `Parlamentar ↔ Fornecedor`).
   - Executados de ponta a ponta `notebooks/01_eda.ipynb` e `notebooks/02_model.ipynb` no kernel `ceap-fraud-venv`, gerando e validando visualmente **7 figuras executivas 300 DPI** (`01` a `07`) em `reports/figures/`.
3. **Papel 3 — QA, Governança e Revisor de Portfólio:**
   - Criada suíte `tests/test_pipeline.py` (base sintética da CEAP, sem acesso a rede), workflow `.github/workflows/ci.yml` (Python 3.11), `README.md` executivo de portfólio e auditoria Git confirmando zero vazamento de dados pesados ou caminhos absolutos.

---

## 2. Respostas Quantificadas às 3 Perguntas de Auditoria

| Pergunta | Achados Validados (`reports/anomaly_metrics.json` & `reports/graph_metrics.json`) |
| :--- | :--- |
| **Q1 — Eficiência de Auditoria (`Lift@K` e `2024 → 2025`)** | Auditando **Top 1% (`4.221` notas, −99% esforço)**: Ensemble captura **`29,2%` do valor de alto risco (`Lift 29,2x`)**. No **Top 2% (`8.443` notas, −98% esforço)**: **`47,7%` do valor de alto risco (`Lift 23,8x`)** e **`37,4%` dos casos multi-sinal (`Lift 18,7x`)**, superando Isolation Forest (`40,6%` / `29,9%`), Baseline MAD (`34,0%` / `29,7%`) e LOF (`6,7%`), além de liderar em duplicatas exatas *held-out* (`3,72%`). No **Top 5% (−95% esforço)**: **`81,5%` do valor de risco (`Lift 16,3x`)**. No split *out-of-time* `2024 → 2025`: `Lift@5%` preservado (`12,88x` → `13,01x`) com **55/100 fornecedores** persistentes. |
| **Q2 — Consenso Anti-Ruído e Tipologias por Subcota** | A interseção **`IF ∩ LOF`** no Top 5% filtra a fila de `21.107` alertas para **`3.410` notas (−83,8% de ruído)** elevando a precisão multi-sinal de **`19,8%` → `31,1%` (+57% relativo)**. *Divulgação Parlamentar* (`R$ 43,39 mi` no Top 2%) e *Manutenção de Escritório* (`R$ 15,18 mi`) concentram valores extremos e fornecedores exclusivos; *Alimentação* (`53,2%`) e *Locação de Veículos* (`42,7%`) lideram fracionamento/duplicidade. |
| **Q3 — Grafo Bipartido `Parlamentar ↔ Fornecedor`** | **628 parlamentares ↔ 32.363 fornecedores (`72.390` arestas)** com modularidade regional `Q = 0,760`. **556 CNPJs exclusivos de alto valor (grau = 1, $\ge$ R\$ 100 mil)** recebem **R\$ 107,81 milhões (`20,96%` de toda a CEAP)** — sendo `324` CNPJs (`R$ 67,35 mi`) apenas em *Divulgação Parlamentar* — enquanto **183 *hubs* nacionais (`0,57%`)** concentram **R\$ 132,10 mi (`25,68%`)**. |

---

## 3. Auditoria de Governança, Ética e Isolamento

- **Ética de Compliance:** Todos os exemplos explicados via SHAP e tabelas de grafos utilizam subcota, UF, valor, data e máscara parcial do identificador (`XX.XXX.***/****-XX`), com aviso explícito de que anomalia estatística indica priorização técnica para auditoria, não fraude comprovada.
- **Governança Git:** `data/raw/*`, `data/processed/*.parquet` e `.venv/` 100% ignorados; 0 ocorrências de `C:\Users` em `src/`; Projetos 1, 2, 3 e 4 permaneceram intocados.

---

## 4. Comandos Manuais para Publicar no GitHub (`tiago-kv`)

> Nenhum `git push` foi executado automaticamente. Após criar o repositório vazio `detector-anomalias-cota-parlamentar` em `https://github.com/new`, execute:

```powershell
cd C:\Users\conta\Downloads\Estudos\detector-anomalias-cota-parlamentar
git remote add origin https://github.com/tiago-kv/detector-anomalias-cota-parlamentar.git
git branch -M main
git push -u origin main
```
