"""Testes automatizados do pipeline antifraude CEAP (base sintética, sem rede).

Valida:
1. Portabilidade estrita (pathlib, zero C:\\Users ou segredos hardcoded em src/);
2. Tratamento explícito de estornos (vlrLiquido <= 0), padronização e máscara ética de CNPJ/CPF;
3. Engenharia de features comportamentais (MAD Z-Score, fracionamento, HHI, fim de semana/recesso);
4. Consenso não supervisionado (MAD + Isolation Forest + LOF por subcota + Ensemble),
   SHAP TreeExplainer e curva de eficiência de auditoria (Lift@K);
5. Análise de grafos bipartidos NetworkX (single-client vendors e hubs).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MODEL_FEATURE_COLS, PROJECT_ROOT
from src.features import clean_cnpj_cpf, engineer_ceap_features, mask_identifier
from src.graph_analysis import analyze_ceap_graph
from src.models import compute_audit_lift_curve, run_anomaly_detection_pipeline


def _make_synthetic_raw_ceap(n_normal: int = 360) -> pd.DataFrame:
    """Gera base sintética no formato bruto oficial da CEAP com estornos e anomalias injetadas."""
    rng = np.random.default_rng(42)
    subcotas = [
        "DIVULGAÇÃO DA ATIVIDADE PARLAMENTAR.",
        "LOCAÇÃO OU FRETAMENTO DE VEÍCULOS AUTOMOTORES",
        "COMBUSTÍVEIS E LUBRIFICANTES.",
    ]
    ufs = ["SP", "MG", "RJ", "BA", "PR", "RS"]
    rows: list[dict] = []

    # 1. Despesas normais distribuídas por parlamentares e fornecedores compartilhados
    for i in range(n_normal):
        sub = subcotas[i % 3]
        base_v = 3500.0 if "DIVULGA" in sub else (4200.0 if "LOCA" in sub else 260.0)
        vlr = float(np.round(base_v * rng.uniform(0.75, 1.30), 2))
        parl_idx = (i % 12) + 1
        # Hub compartilhado para combustíveis / vários clientes para demais
        forn_idx = 1 if (i % 6 == 0) else ((i % 25) + 2)
        cnpj = f"{10 + forn_idx:02d}2345670001{10 + (forn_idx % 89):02d}"
        year = 2024 if i < n_normal // 2 else 2025
        month = (i % 10) + 2  # fev..nov (fora de recesso)
        day = (i % 20) + 3
        # Evita fim de semana nas normais usando terça/quarta fixa
        dt = pd.Timestamp(year=year, month=month, day=min(day, 28))
        if dt.day_of_week >= 5:
            dt = dt - pd.Timedelta(days=2)

        rows.append(
            {
                "parlamentar_nome": f"DEPUTADO_{parl_idx:02d}",
                "parlamentar_id": f"900{parl_idx:02d}",
                "uf": ufs[parl_idx % len(ufs)],
                "partido": f"PART{(parl_idx % 4) + 1}",
                "subcota_raw": sub,
                "fornecedor_nome": f"FORNECEDOR_{forn_idx:02d} LTDA",
                "cnpj_cpf_raw": cnpj,
                "data_emissao_raw": dt.strftime("%Y-%m-%d"),
                "vlr_documento_raw": f"{vlr:.2f}",
                "vlr_glosa_raw": "0.00",
                "vlr_liquido_raw": f"{vlr:.2f}",
                "ano": year,
                "mes": dt.month,
                "num_parcela": 0,
                "ide_documento": f"DOC{i:05d}",
            }
        )

    # 2. Estornos negativos (devem ser auditados e removidos da modelagem positiva)
    for e in range(10):
        rows.append(
            {
                "parlamentar_nome": "DEPUTADO_01",
                "parlamentar_id": "90001",
                "uf": "SP",
                "partido": "PART1",
                "subcota_raw": "PASSAGEM AÉREA - SIGEPA",
                "fornecedor_nome": "CIA AEREA SA",
                "cnpj_cpf_raw": "02012862000160",
                "data_emissao_raw": "2024-05-10",
                "vlr_documento_raw": "-1200.00",
                "vlr_glosa_raw": "0.00",
                "vlr_liquido_raw": "-1200.00",
                "ano": 2024,
                "mes": 5,
                "num_parcela": 0,
                "ide_documento": f"EST{e:03d}",
            }
        )

    # 3. Anomalias sintéticas multi-sinal: fornecedor exclusivo >= R$ 100k + valor extremo + fracionamento + recesso/FDS
    for a in range(8):
        year = 2024 if a < 4 else 2025
        rows.append(
            {
                "parlamentar_nome": "DEPUTADO_99",
                "parlamentar_id": "99999",
                "uf": "RR",
                "partido": "PART1",
                "subcota_raw": "DIVULGAÇÃO DA ATIVIDADE PARLAMENTAR.",
                "fornecedor_nome": "AGENCIA EXCLUSIVA EXTREMA LTDA",
                "cnpj_cpf_raw": "88999777000155",  # exclusivo de DEPUTADO_99 (HHI = 1.0, total = R$ 280k)
                "data_emissao_raw": f"{year}-01-18",  # recesso parlamentar (janeiro) + mesmo dia (fracionamento!)
                "vlr_documento_raw": "35000.00",
                "vlr_glosa_raw": "0.00",
                "vlr_liquido_raw": "35000.00",
                "ano": year,
                "mes": 1,
                "num_parcela": 0,
                "ide_documento": f"ANOM{a:03d}",
            }
        )

    return pd.DataFrame(rows)


def test_portability_no_hardcoded_local_paths() -> None:
    """Garante zero caminhos locais absolutos ou tokens hardcoded em src/."""
    src_dir = PROJECT_ROOT / "src"
    py_files = list(src_dir.glob("*.py"))
    assert len(py_files) >= 5
    forbidden = ("C:\\Users", "C:/Users", "/Users/", "ghp_", "hf_")
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Padrão proibido '{token}' encontrado em {py_file.name}"


def test_refund_filtering_cnpj_cleaning_and_masking() -> None:
    """Valida remoção explícita de estornos (<=0), padronização CNPJ/CPF e máscara ética."""
    d_cnpj, t_cnpj = clean_cnpj_cpf("12.345.678/0001-90")
    assert d_cnpj == "12345678000190" and t_cnpj == "CNPJ"
    assert mask_identifier(d_cnpj, t_cnpj) == "12.345.***/****-90"

    d_cpf, t_cpf = clean_cnpj_cpf("123.456.789-01")
    assert d_cpf == "12345678901" and t_cpf == "CPF"
    assert mask_identifier(d_cpf, t_cpf) == "123.***.***-01"

    raw_df = _make_synthetic_raw_ceap(n_normal=120)
    feat_df, summary = engineer_ceap_features(raw_df)
    assert summary["estornos_ou_nao_positivos_removidos"] == 10
    assert (feat_df["vlr_liquido"] > 0).all()
    assert len(feat_df) == 128  # 120 normais + 8 anomalias injetadas


def test_behavioral_features_and_red_flags_integrity() -> None:
    """Valida cálculo de HHI, fracionamento no mesmo dia, recesso e flags objetivos."""
    raw_df = _make_synthetic_raw_ceap(n_normal=180)
    feat_df, _ = engineer_ceap_features(raw_df)

    for col in MODEL_FEATURE_COLS:
        assert col in feat_df.columns
        assert np.isfinite(feat_df[col].to_numpy(dtype=np.float64)).all()

    anom_rows = feat_df[feat_df["parlamentar_key"] == "99999"]
    assert len(anom_rows) == 8
    assert (anom_rows["forn_concentracao_hhi"] == 1.0).all()
    assert (anom_rows["notas_mesmo_dia_forn_parl"] >= 4).all()
    assert (anom_rows["eh_recesso_parlamentar"] == 1).all()
    assert (anom_rows["valor_duplicado_exato_flag"] == 1).all()
    assert (anom_rows["eh_alto_risco_proxy"] == 1).all()


def test_unsupervised_ensemble_shap_and_audit_lift() -> None:
    """Valida consenso IF + LOF + MAD, SHAP e captura de alto risco (Lift@5% >= 8x)."""
    raw_df = _make_synthetic_raw_ceap(n_normal=360)
    feat_df, _ = engineer_ceap_features(raw_df)

    scored_df, metrics = run_anomaly_detection_pipeline(
        feat_df,
        n_estimators=80,
        top_n_shap=20,
        run_shap=True,
    )

    for col in ("score_baseline_mad", "score_isolation_forest", "score_lof_subcota", "score_ensemble"):
        assert col in scored_df.columns
        assert scored_df[col].between(0.0, 1.0).all()

    ens_lift = compute_audit_lift_curve(scored_df, "score_ensemble", ks_pct=(5.0,))[0]
    assert ens_lift["recall_alto_risco_pct"] >= 80.0
    assert ens_lift["lift_alto_risco"] >= 8.0
    assert metrics["validacao_temporal_oot"]["executado"] is True
    assert len(metrics["shap_explainability"]["global_importance"]) == len(MODEL_FEATURE_COLS)
    assert len(metrics["shap_explainability"]["top_cases_explained"]) >= 1


def test_bipartite_graph_identifies_single_client_vendor_and_hubs() -> None:
    """Valida grafo bipartido NetworkX detectando fornecedor exclusivo de alto valor e hubs."""
    raw_df = _make_synthetic_raw_ceap(n_normal=240)
    feat_df, _ = engineer_ceap_features(raw_df)

    g_metrics = analyze_ceap_graph(feat_df, min_single_client_brl=100_000.0, core_edge_min_brl=5_000.0)
    sc = g_metrics["single_client_vendors"]
    assert sc["exclusivos_alto_valor_cnpj"] >= 1
    top_sc_masks = [x["fornecedor_mask"] for x in sc["top_10_exclusivos_mascarados"]]
    assert "88.999.***/****-55" in top_sc_masks

    top_hub = g_metrics["top_10_hubs_mascarados"][0]
    assert top_hub["grau_parlamentares"] >= 6
