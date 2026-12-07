# Registro de Decisões Técnicas — Detector de Anomalias na Cota Parlamentar (CEAP)

Este documento registra as decisões de engenharia de dados, modelagem não supervisionada, grafos e ética de compliance para defesa em entrevistas técnicas.

---

## 1. Tratamento Explícito de Estornos e Glosas (`vlrLiquido <= 0`)
- **Decisão:** Auditar e separar despesas com `vlrLiquido <= 0` antes da modelagem de anomalias, preservando sua contagem e volume no relatório `reports/data_quality_summary.json`.
- **Por quê:** Na CEAP, valores negativos representam majoritariamente estornos/reembolsos de bilhetes aéreos não utilizados. Misturá-los à modelagem distorceria escalas logarítmicas e geraria falsos positivos artificiais.

## 2. LOF Estratificado por Subcota (Aderência de Domínio + Eficiência em CPU)
- **Decisão:** Executar o **Local Outlier Factor (LOF)** estratificado dentro de cada subcota (em vez de busca global única sobre ~400 mil notas).
- **Por quê:** Despesas de R\$ 15.000 são rotineiras em *Divulgação da Atividade Parlamentar*, mas anomalias extremas em *Combustíveis* ou *Alimentação*. Estratificar o LOF por subcota garante comparação local entre pares homogêneos e reduz o custo computacional em CPU para dezenas de segundos.

## 3. Validação Sem Vazamento Circular e Ética de Compliance
- **Decisão:** Separar estritamente as features de entrada dos detectores dos *red flags* objetivos usados para medir **Lift@1%, 2%, 5%**, complementando com validação temporal *out-of-time* (`treino 2024 → teste 2025`). Nos casos explicados via SHAP, exibir subcota, UF, valor, data e máscara parcial do identificador.
- **Por quê:** Evita circularidade avaliativa e assegura postura institucional responsável: escores estatísticos priorizam revisões técnicas de auditoria e nunca equivalem a acusação de fraude.
