"""Detecção não supervisionada de anomalias na CEAP, consenso, SHAP e Lift@K.

Compara 4 abordagens sobre as features comportamentais contínuas (sem vazamento circular):
1. Baseline Estatístico (Robust MAD Z-Score composto por subcota);
2. Isolation Forest (global + validação out-of-time 2024 -> 2025);
3. Local Outlier Factor (LOF) estratificado por subcota;
4. Ensemble de Consenso (Rank Averaging ponderado + filtro de concordância).

Gera métricas de eficiência de auditoria (Curva de Captura / Lift@1%, 2%, 5%) e
explicabilidade por transação via SHAP TreeExplainer.

Uso:
    python -m src.models
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.config import (
    CEAP_FEATURES_PARQUET,
    CEAP_SCORED_PARQUET,
    MODEL_FEATURE_COLS,
    MODEL_METRICS_JSON,
    PROJECT_ROOT,
    RANDOM_STATE,
)

FEATURE_LABELS_PT: dict[str, str] = {
    "log_vlr_liquido": "Valor líquido (escala log)",
    "robust_z_subcota": "Desvio robusto na subcota (MAD)",
    "robust_z_subcota_uf": "Desvio robusto na subcota+UF",
    "log_ratio_subcota": "Razão valor vs mediana da subcota",
    "log_ratio_fornecedor": "Razão valor vs mediana do fornecedor",
    "log_notas_mesmo_dia": "Fracionamento (notas no mesmo dia)",
    "log_soma_dia": "Valor acumulado no mesmo dia",
    "forn_concentracao_hhi": "Concentração HHI do fornecedor",
    "forn_share_top_parl": "Dependência de único parlamentar",
    "log_forn_total": "Volume total recebido pelo fornecedor",
    "parl_share_no_mes": "Peso da nota no mês do parlamentar",
    "eh_fim_de_semana": "Emissão em fim de semana",
    "eh_recesso_parlamentar": "Emissão em recesso parlamentar",
    "eh_cpf_ou_sem_cnpj": "Fornecedor CPF ou sem CNPJ válido",
    "ratio_glosa": "Proporção de glosa sobre a nota",
}


def _to_percentile_rank(values: np.ndarray) -> np.ndarray:
    """Converte escore contínuo em percentil padronizado [0, 1] (maior = mais anômalo)."""
    s = pd.Series(np.asarray(values, dtype=np.float64))
    return s.rank(pct=True, method="average").to_numpy(dtype=np.float64)


def compute_baseline_mad_score(df: pd.DataFrame) -> np.ndarray:
    """Baseline estatístico robusto combinando desvio na subcota, fracionamento e concentração."""
    z_pos = np.clip(df["robust_z_subcota"].to_numpy(dtype=np.float64), 0.0, 25.0)
    frac = df["log_notas_mesmo_dia"].to_numpy(dtype=np.float64)
    ratio_f = df["log_ratio_fornecedor"].to_numpy(dtype=np.float64)
    hhi = df["forn_concentracao_hhi"].to_numpy(dtype=np.float64)
    raw = 0.50 * (z_pos / 5.0) + 0.20 * frac + 0.15 * ratio_f + 0.15 * hhi
    return _to_percentile_rank(raw)


def fit_score_isolation_forest(
    X_scaled: np.ndarray,
    n_estimators: int = 200,
    max_samples: int = 2048,
    random_state: int = RANDOM_STATE,
) -> tuple[IsolationForest, np.ndarray, np.ndarray]:
    """Treina Isolation Forest e retorna (modelo, raw_anomaly_score, percentile_rank)."""
    eff_samples = min(max_samples, len(X_scaled))
    iso = IsolationForest(
        n_estimators=n_estimators,
        max_samples=eff_samples,
        contamination=0.02,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X_scaled)
    # decision_function: valores menores = mais anômalos -> invertemos sinal
    raw_anom = -iso.decision_function(X_scaled)
    return iso, raw_anom, _to_percentile_rank(raw_anom)


def score_lof_stratified_by_subcota(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    n_neighbors: int = 35,
    max_fit_per_subcota: int = 20_000,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Executa Local Outlier Factor estratificado dentro de cada subcota (domínio + CPU).

    Compara cada nota exclusivamente com vizinhos da mesma subcota usando métricas
    contínuas normalizadas (StandardScaler + distância Manhattan L1) e preserva a
    intensidade global de outlier (sem forçar a mesma cota de 2% em subcotas de baixo risco).
    """
    rng = np.random.default_rng(random_state)
    # Usa subconjunto contínuo de comportamento financeiro/concentração (evita colapso de distância em dummies 0/1)
    lof_cols = [
        "log_vlr_liquido",
        "robust_z_subcota",
        "log_ratio_subcota",
        "log_ratio_fornecedor",
        "log_notas_mesmo_dia",
        "log_soma_dia",
        "forn_concentracao_hhi",
        "log_forn_total",
        "parl_share_no_mes",
    ]
    X_lof_all = StandardScaler().fit_transform(
        df[lof_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
    )
    raw_global = np.ones(len(df), dtype=np.float64)

    for _, grp_idx in df.groupby("subcota").indices.items():
        idx = np.asarray(grp_idx, dtype=np.int64)
        n = len(idx)
        X_sub = X_lof_all[idx]

        if n < 20:
            raw_global[idx] = 1.0 + np.clip(df.iloc[idx]["robust_z_subcota"].to_numpy(dtype=np.float64), 0.0, 10.0) * 0.2
            continue

        k = min(n_neighbors, max(8, n // 5))
        if n <= max_fit_per_subcota:
            lof = LocalOutlierFactor(n_neighbors=k, metric="manhattan", novelty=False, n_jobs=-1)
            lof.fit(X_sub)
            raw = np.clip(-lof.negative_outlier_factor_, 1.0, 20.0)
        else:
            sample_pos = rng.choice(n, size=max_fit_per_subcota, replace=False)
            lof = LocalOutlierFactor(n_neighbors=k, metric="manhattan", novelty=True, n_jobs=-1)
            lof.fit(X_sub[sample_pos])
            # decision_function <= 0 indica outlier (quanto mais negativo, mais anômalo)
            raw = np.clip(1.5 - lof.decision_function(X_sub), 0.5, 20.0)

        # Pondera levemente pela intensidade financeira positiva para evitar falsos alertas em notas de centavos
        vlr_factor = np.log1p(df.iloc[idx]["vlr_liquido"].to_numpy(dtype=np.float64)) / 6.0
        raw_global[idx] = raw * np.clip(vlr_factor, 0.35, 2.5)

    return _to_percentile_rank(raw_global)


def compute_audit_lift_curve(
    df: pd.DataFrame,
    score_col: str,
    ks_pct: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0),
) -> list[dict[str, Any]]:
    """Calcula Curva de Captura de Valor e Lift@K para eficiência de auditoria."""
    order = np.argsort(-df[score_col].to_numpy(dtype=np.float64))
    n_total = len(df)

    high_risk = df["eh_alto_risco_proxy"].to_numpy(dtype=np.int64)[order]
    dup_flag = df["valor_duplicado_exato_flag"].to_numpy(dtype=np.int64)[order]
    vlr = df["vlr_liquido"].to_numpy(dtype=np.float64)[order]

    total_hr = max(1, int(high_risk.sum()))
    total_dup = max(1, int(dup_flag.sum()))
    total_hr_brl = max(1.0, float(vlr[high_risk == 1].sum()))
    total_brl = max(1.0, float(vlr.sum()))

    rows: list[dict[str, Any]] = []
    for k_pct in ks_pct:
        top_n = max(1, int(round(n_total * (k_pct / 100.0))))
        hr_cap = int(high_risk[:top_n].sum())
        dup_cap = int(dup_flag[:top_n].sum())
        hr_brl_cap = float(vlr[:top_n][high_risk[:top_n] == 1].sum())
        tot_brl_cap = float(vlr[:top_n].sum())

        recall_hr = hr_cap / total_hr
        recall_dup = dup_cap / total_dup
        recall_hr_brl = hr_brl_cap / total_hr_brl
        lift_hr = recall_hr / (k_pct / 100.0)
        lift_dup = recall_dup / (k_pct / 100.0)
        lift_hr_brl = recall_hr_brl / (k_pct / 100.0)

        rows.append(
            {
                "top_k_pct": k_pct,
                "notas_auditadas": top_n,
                "reducao_esforco_pct": round(100.0 - k_pct, 1),
                "recall_alto_risco_pct": round(recall_hr * 100.0, 2),
                "lift_alto_risco": round(lift_hr, 2),
                "recall_valor_risco_pct": round(recall_hr_brl * 100.0, 2),
                "lift_valor_risco": round(lift_hr_brl, 2),
                "recall_duplicatas_exatas_pct": round(recall_dup * 100.0, 2),
                "lift_duplicatas_exatas": round(lift_dup, 2),
                "share_gasto_total_pct": round((tot_brl_cap / total_brl) * 100.0, 2),
            }
        )
    return rows


def compute_shap_explanations(
    iso_model: IsolationForest,
    X_scaled: np.ndarray,
    df: pd.DataFrame,
    feature_cols: tuple[str, ...] = MODEL_FEATURE_COLS,
    top_n_shap: int = 500,
    n_cases_report: int = 10,
) -> dict[str, Any]:
    """Calcula importância global SHAP e reason codes individuais nas Top-N anomalias."""
    order = np.argsort(-df["score_ensemble"].to_numpy(dtype=np.float64))
    sample_idx = order[: min(top_n_shap, len(df))]
    X_top = X_scaled[sample_idx]

    explainer = shap.TreeExplainer(iso_model)
    # Em IsolationForest, decision_function menor = mais anômalo -> invertemos sinal:
    # SHAP positivo agora significa "empurra o risco de anomalia para CIMA".
    shap_vals = -np.asarray(explainer.shap_values(X_top), dtype=np.float64)

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_pos = np.mean(np.maximum(shap_vals, 0.0), axis=0)

    global_imp = sorted(
        [
            {
                "feature": col,
                "rotulo_pt": FEATURE_LABELS_PT.get(col, col),
                "mean_abs_shap": round(float(ma), 5),
                "mean_pos_shap": round(float(mp), 5),
            }
            for col, ma, mp in zip(feature_cols, mean_abs, mean_pos)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    # Casos priorizados éticos (subcota, UF, valor, data, máscara parcial e reason codes)
    cases: list[dict[str, Any]] = []
    seen_forn_sub: set[tuple[str, str]] = set()
    for pos_in_top, row_idx in enumerate(sample_idx):
        row = df.iloc[int(row_idx)]
        key_pair = (str(row["fornecedor_mask"]), str(row["subcota"]))
        # Diversifica exemplos no relatório sem repetir o mesmo fornecedor+subcota
        if key_pair in seen_forn_sub and len(cases) < n_cases_report:
            continue
        seen_forn_sub.add(key_pair)

        sv = shap_vals[pos_in_top]
        top_feat_idx = np.argsort(-sv)[:3]
        reasons = [
            {
                "feature": feature_cols[fi],
                "rotulo_pt": FEATURE_LABELS_PT.get(feature_cols[fi], feature_cols[fi]),
                "valor_feature": round(float(row[feature_cols[fi]]), 3),
                "shap_contribuicao": round(float(sv[fi]), 4),
            }
            for fi in top_feat_idx
        ]
        cases.append(
            {
                "rank_ensemble": int(pos_in_top + 1),
                "ano": int(row["ano"]),
                "data_emissao": str(row["data_emissao"]),
                "uf": str(row["uf"]),
                "subcota": str(row["subcota"]),
                "fornecedor_mask": str(row["fornecedor_mask"]),
                "tipo_doc": str(row["tipo_doc_fornecedor"]),
                "vlr_liquido_brl": round(float(row["vlr_liquido"]), 2),
                "score_ensemble": round(float(row["score_ensemble"]), 5),
                "score_if": round(float(row["score_isolation_forest"]), 5),
                "score_lof": round(float(row["score_lof_subcota"]), 5),
                "red_flags_count": int(row["red_flags_count"]),
                "reason_codes": reasons,
            }
        )
        if len(cases) >= n_cases_report:
            break

    return {
        "n_transacoes_shap": int(len(sample_idx)),
        "global_importance": global_imp,
        "top_cases_explained": cases,
    }


def run_out_of_time_validation(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...] = MODEL_FEATURE_COLS,
    train_year: int = 2024,
    test_year: int = 2025,
) -> dict[str, Any]:
    """Treina Isolation Forest apenas em 2024 e avalia generalização temporal em 2025."""
    tr_df = df[df["ano"] == train_year].reset_index(drop=True)
    te_df = df[df["ano"] == test_year].reset_index(drop=True)
    if len(tr_df) < 50 or len(te_df) < 50:
        return {"executado": False, "motivo": "Dados insuficientes para split 2024 -> 2025."}

    scaler = RobustScaler()
    X_tr = scaler.fit_transform(tr_df[list(feature_cols)].to_numpy(dtype=np.float64))
    X_te = scaler.transform(te_df[list(feature_cols)].to_numpy(dtype=np.float64))

    iso = IsolationForest(
        n_estimators=200,
        max_samples=min(2048, len(X_tr)),
        contamination=0.02,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso.fit(X_tr)

    tr_df = tr_df.copy()
    te_df = te_df.copy()
    tr_df["score_oot"] = _to_percentile_rank(-iso.decision_function(X_tr))
    te_df["score_oot"] = _to_percentile_rank(-iso.decision_function(X_te))

    lift_tr = compute_audit_lift_curve(tr_df, "score_oot", ks_pct=(1.0, 2.0, 5.0))
    lift_te = compute_audit_lift_curve(te_df, "score_oot", ks_pct=(1.0, 2.0, 5.0))

    # Persistência de fornecedores de alto risco (Top-100 fornecedores mais sinalizados em 2024 vs 2025)
    top_f_24 = set(
        tr_df[tr_df["score_oot"] >= 0.98]
        .groupby("fornecedor_id")["vlr_liquido"]
        .sum()
        .nlargest(100)
        .index
    )
    top_f_25 = set(
        te_df[te_df["score_oot"] >= 0.98]
        .groupby("fornecedor_id")["vlr_liquido"]
        .sum()
        .nlargest(100)
        .index
    )
    overlap_forn = len(top_f_24 & top_f_25)

    return {
        "executado": True,
        "train_year": train_year,
        "test_year": test_year,
        "train_n": int(len(tr_df)),
        "test_n": int(len(te_df)),
        "lift_train_2024": lift_tr,
        "lift_test_2025_oot": lift_te,
        "top100_fornecedores_persistentes_2024_2025": int(overlap_forn),
    }


def run_anomaly_detection_pipeline(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...] = MODEL_FEATURE_COLS,
    n_estimators: int = 200,
    top_n_shap: int = 500,
    run_shap: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Executa os 4 detectores, consenso, Lift@K, validação 2024->2025 e SHAP."""
    work = df.copy().reset_index(drop=True)
    X_raw = work[list(feature_cols)].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # 1. Baseline estatístico robusto
    work["score_baseline_mad"] = compute_baseline_mad_score(work)

    # 2. Isolation Forest global
    iso_model, _, pct_if = fit_score_isolation_forest(X_scaled, n_estimators=n_estimators)
    work["score_isolation_forest"] = pct_if

    # 3. LOF estratificado por subcota
    work["score_lof_subcota"] = score_lof_stratified_by_subcota(work, X_scaled)

    # 4. Ensemble de Consenso (Fusão de cauda superior — valoriza concordância no topo)
    # Transformação -log(1 - p) acentua consenso genuíno na cauda extrema (Top 1%–5%)
    def _tail_score(p: np.ndarray) -> np.ndarray:
        return -np.log(np.clip(1.0 - p, 1e-6, 1.0))

    ens_raw = (
        0.45 * _tail_score(work["score_isolation_forest"].to_numpy())
        + 0.30 * _tail_score(work["score_lof_subcota"].to_numpy())
        + 0.25 * _tail_score(work["score_baseline_mad"].to_numpy())
    )
    work["score_ensemble"] = _to_percentile_rank(ens_raw)
    work["consenso_if_lof_top5"] = (
        (work["score_isolation_forest"] >= 0.95) & (work["score_lof_subcota"] >= 0.95)
    ).astype(np.int8)

    # Curvas de eficiência de auditoria (Lift@K) para os 4 detectores
    score_cols = {
        "baseline_mad": "score_baseline_mad",
        "isolation_forest": "score_isolation_forest",
        "lof_subcota": "score_lof_subcota",
        "ensemble_consenso": "score_ensemble",
    }
    lift_curves = {name: compute_audit_lift_curve(work, col) for name, col in score_cols.items()}

    # Estabilidade e concordância entre detectores (Spearman + Jaccard@1%/2%/5%)
    spearman_if_lof = float(spearmanr(work["score_isolation_forest"], work["score_lof_subcota"]).statistic)
    spearman_if_mad = float(spearmanr(work["score_isolation_forest"], work["score_baseline_mad"]).statistic)
    spearman_ens_if = float(spearmanr(work["score_ensemble"], work["score_isolation_forest"]).statistic)
    spearman_ens_lof = float(spearmanr(work["score_ensemble"], work["score_lof_subcota"]).statistic)

    jaccard_rows: list[dict[str, Any]] = []
    for k_pct in (1.0, 2.0, 5.0):
        thr = 1.0 - (k_pct / 100.0)
        s_if = set(np.flatnonzero(work["score_isolation_forest"].to_numpy() >= thr))
        s_lof = set(np.flatnonzero(work["score_lof_subcota"].to_numpy() >= thr))
        s_mad = set(np.flatnonzero(work["score_baseline_mad"].to_numpy() >= thr))
        inter_if_lof = len(s_if & s_lof)
        union_if_lof = max(1, len(s_if | s_lof))
        # Precisão de alto risco no conjunto isolado vs interseção de consenso IF ∩ LOF
        hr_arr = work["eh_alto_risco_proxy"].to_numpy()
        prec_if = float(hr_arr[list(s_if)].mean()) if s_if else 0.0
        prec_lof = float(hr_arr[list(s_lof)].mean()) if s_lof else 0.0
        prec_cons = float(hr_arr[list(s_if & s_lof)].mean()) if inter_if_lof > 0 else 0.0
        jaccard_rows.append(
            {
                "top_k_pct": k_pct,
                "n_if": len(s_if),
                "n_lof": len(s_lof),
                "n_consenso_if_e_lof": inter_if_lof,
                "jaccard_if_lof": round(inter_if_lof / union_if_lof, 4),
                "jaccard_if_mad": round(len(s_if & s_mad) / max(1, len(s_if | s_mad)), 4),
                "taxa_alto_risco_if_pct": round(prec_if * 100.0, 2),
                "taxa_alto_risco_lof_pct": round(prec_lof * 100.0, 2),
                "taxa_alto_risco_consenso_pct": round(prec_cons * 100.0, 2),
            }
        )

    # Tipologias de anomalia por subcota (Top 2% do Ensemble)
    top2 = work[work["score_ensemble"] >= 0.98]
    sub_summary = (
        work.groupby("subcota", as_index=False)
        .agg(
            total_notas=("vlr_liquido", "count"),
            valor_total_brl=("vlr_liquido", "sum"),
        )
        .merge(
            top2.groupby("subcota", as_index=False).agg(
                notas_top2=("vlr_liquido", "count"),
                valor_top2_brl=("vlr_liquido", "sum"),
                pct_fracionamento=("rf_fracionamento_duplicata", "mean"),
                pct_valor_extremo=("rf_valor_extremo_subcota", "mean"),
                pct_forn_exclusivo=("rf_fornecedor_exclusivo_alto_valor", "mean"),
                pct_atipico_temp=("rf_atipico_temporal_doc", "mean"),
            ),
            on="subcota",
            how="left",
        )
        .fillna(0.0)
    )
    sub_summary["taxa_alerta_top2_pct"] = (sub_summary["notas_top2"] / np.maximum(sub_summary["total_notas"], 1) * 100.0).round(2)
    sub_summary["valor_top2_mi"] = (sub_summary["valor_top2_brl"] / 1e6).round(2)
    for c in ("pct_fracionamento", "pct_valor_extremo", "pct_forn_exclusivo", "pct_atipico_temp"):
        sub_summary[c] = (sub_summary[c] * 100.0).round(1)
    sub_summary = sub_summary.sort_values("valor_top2_brl", ascending=False).head(12)

    # Validação temporal out-of-time 2024 -> 2025
    oot_res = run_out_of_time_validation(work, feature_cols=feature_cols)

    # Explicabilidade SHAP
    shap_res = (
        compute_shap_explanations(iso_model, X_scaled, work, feature_cols=feature_cols, top_n_shap=top_n_shap)
        if run_shap
        else {"n_transacoes_shap": 0, "global_importance": [], "top_cases_explained": []}
    )

    metrics = {
        "n_notas_avaliadas": int(len(work)),
        "valor_total_avaliado_brl": round(float(work["vlr_liquido"].sum()), 2),
        "lift_curves": lift_curves,
        "concordancia_detectores": {
            "spearman_if_lof": round(spearman_if_lof, 4),
            "spearman_if_mad": round(spearman_if_mad, 4),
            "spearman_ensemble_if": round(spearman_ens_if, 4),
            "spearman_ensemble_lof": round(spearman_ens_lof, 4),
            "jaccard_e_filtragem_ruido": jaccard_rows,
        },
        "tipologias_por_subcota_top2": sub_summary[
            [
                "subcota",
                "total_notas",
                "notas_top2",
                "taxa_alerta_top2_pct",
                "valor_top2_mi",
                "pct_fracionamento",
                "pct_valor_extremo",
                "pct_forn_exclusivo",
                "pct_atipico_temp",
            ]
        ].to_dict(orient="records"),
        "validacao_temporal_oot": oot_res,
        "shap_explainability": shap_res,
    }
    return work, metrics


def main() -> None:
    feat_df = pd.read_parquet(CEAP_FEATURES_PARQUET)
    scored_df, metrics = run_anomaly_detection_pipeline(feat_df)

    CEAP_SCORED_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_parquet(CEAP_SCORED_PARQUET, index=False, compression="snappy")

    MODEL_METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    MODEL_METRICS_JSON.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== LIFT@2% POR DETECTOR ===")
    for name, rows in metrics["lift_curves"].items():
        r2 = [r for r in rows if r["top_k_pct"] == 2.0][0]
        print(
            f"{name:18s} | Alto Risco Recall={r2['recall_alto_risco_pct']:5.1f}% (Lift={r2['lift_alto_risco']:4.1f}x) "
            f"| Valor Risco={r2['recall_valor_risco_pct']:5.1f}% | Duplicatas={r2['recall_duplicatas_exatas_pct']:5.1f}%"
        )
    print(f"\nSalvo em: {MODEL_METRICS_JSON.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
