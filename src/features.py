"""Pipeline DuckDB + Pandas de limpeza, auditoria e engenharia de features CEAP.

Executa:
1. Leitura eficiente dos CSVs oficiais da CEAP em ``data/raw/`` via DuckDB;
2. Auditoria explícita e separação de estornos/glosas (``vlrLiquido <= 0``);
3. Padronização de CNPJ/CPF, subcotas, datas e máscara parcial ética de identificadores;
4. Engenharia de features comportamentais (z-score robusto MAD por subcota e subcota+UF,
   razões vs mediana, fracionamento no mesmo dia, concentração de receita HHI, calendário
   de fim de semana/recesso) e proxies objetivos independentes de auditoria;
5. Persistência em ``data/processed/ceap_features.parquet`` (ignorado no Git) e
   ``reports/data_quality_summary.json`` (leve e versionável).

Uso:
    python -m src.features
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.config import (
    CEAP_FEATURES_PARQUET,
    CEAP_YEARS,
    DATA_QUALITY_JSON,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SINGLE_CLIENT_MIN_HHI,
    SINGLE_CLIENT_MIN_REVENUE_BRL,
)

_DIGITS_RE = re.compile(r"\D+")

# Nomes curtos e legíveis para subcotas longas da CEAP (usados em gráficos e relatórios)
SUBCOTA_SHORT_MAP: dict[str, str] = {
    "DIVULGAÇÃO DA ATIVIDADE PARLAMENTAR.": "Divulgação Parlamentar",
    "LOCAÇÃO OU FRETAMENTO DE VEÍCULOS AUTOMOTORES": "Locação de Veículos",
    "MANUTENÇÃO DE ESCRITÓRIO DE APOIO À ATIVIDADE PARLAMENTAR": "Manutenção de Escritório",
    "CONSULTORIAS, PESQUISAS E TRABALHOS TÉCNICOS.": "Consultorias e Pesquisas",
    "PASSAGEM AÉREA - RPA": "Passagem Aérea (RPA)",
    "PASSAGEM AÉREA - SIGEPA": "Passagem Aérea (SIGEPA)",
    "PASSAGEM AÉREA - REEMBOLSO": "Passagem Aérea (Reembolso)",
    "COMBUSTÍVEIS E LUBRIFICANTES.": "Combustíveis e Lubrificantes",
    "HOSPEDAGEM ,EXCETO DO PARLAMENTAR NO DISTRITO FEDERAL.": "Hospedagem",
    "TELEFONIA": "Telefonia",
    "FORNECIMENTO DE ALIMENTAÇÃO DO PARLAMENTAR": "Alimentação",
    "SERVIÇO DE TÁXI, PEDÁGIO E ESTACIONAMENTO": "Táxi, Pedágio e Estac.",
    "SERVIÇOS POSTAIS": "Serviços Postais",
    "LOCAÇÃO OU FRETAMENTO DE AERONAVES": "Locação de Aeronaves",
    "SERVIÇO DE SEGURANÇA PRESTADO POR EMPRESA ESPECIALIZADA.": "Segurança Especializada",
    "PASSAGENS TERRESTRES, MARÍTIMAS OU FLUVIAIS": "Passagens Terrestres/Fluv.",
    "LOCAÇÃO OU FRETAMENTO DE EMBARCAÇÕES": "Locação de Embarcações",
    "PARTICIPAÇÃO EM CURSO, PALESTRA OU EVENTO SIMILAR": "Cursos e Eventos",
    "ASSINATURA DE PUBLICAÇÕES": "Assinatura de Publicações",
}


def clean_cnpj_cpf(raw_val: Any) -> tuple[str, str]:
    """Padroniza CNPJ/CPF para apenas dígitos e classifica em CNPJ, CPF ou SEM_DOC."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return "", "SEM_DOC"
    digits = _DIGITS_RE.sub("", str(raw_val).strip())
    if len(digits) == 14 and len(set(digits)) > 1:
        return digits, "CNPJ"
    if len(digits) == 11 and len(set(digits)) > 1:
        return digits, "CPF"
    if len(digits) > 0:
        return digits, "INVALIDO"
    return "", "SEM_DOC"


def mask_identifier(doc_digits: str, doc_type: str) -> str:
    """Aplica máscara parcial ética a CNPJ/CPF para exibição pública em gráficos/relatórios."""
    if doc_type == "CNPJ" and len(doc_digits) == 14:
        return f"{doc_digits[:2]}.{doc_digits[2:5]}.***/****-{doc_digits[-2:]}"
    if doc_type == "CPF" and len(doc_digits) == 11:
        return f"{doc_digits[:3]}.***.***-{doc_digits[-2:]}"
    if doc_digits:
        return f"DOC-***{doc_digits[-3:]}"
    return "SEM-CNPJ/CPF"


def shorten_subcota(name: str) -> str:
    """Retorna rótulo executivo curto para a subcota da CEAP."""
    key = str(name or "").strip().upper()
    if key in SUBCOTA_SHORT_MAP:
        return SUBCOTA_SHORT_MAP[key]
    clean = str(name or "OUTRAS").strip().rstrip(".")
    return clean.title() if len(clean) <= 34 else clean[:31].title() + "..."


def _parse_br_float(series: pd.Series) -> pd.Series:
    """Converte coluna numérica brasileira (vírgula ou ponto decimal) para float64."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0.0).astype(np.float64)
    cleaned = series.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce").fillna(0.0).astype(np.float64)


def load_raw_ceap_duckdb(csv_paths: list[Path]) -> pd.DataFrame:
    """Carrega e unifica os CSVs oficiais da CEAP usando DuckDB."""
    existing = [p for p in csv_paths if p.exists()]
    if not existing:
        raise FileNotFoundError(
            "Nenhum CSV da CEAP encontrado em data/raw/. Execute 'python -m src.download_data' primeiro."
        )

    con = duckdb.connect(":memory:")
    try:
        paths_sql = "[" + ", ".join("'" + p.as_posix().replace("'", "''") + "'" for p in existing) + "]"
        query = f"""
            SELECT
                CAST(txNomeParlamentar AS VARCHAR) AS parlamentar_nome,
                CAST(ideCadastro AS VARCHAR) AS parlamentar_id,
                CAST(sgUF AS VARCHAR) AS uf,
                CAST(sgPartido AS VARCHAR) AS partido,
                CAST(txtDescricao AS VARCHAR) AS subcota_raw,
                CAST(txtFornecedor AS VARCHAR) AS fornecedor_nome,
                CAST(txtCNPJCPF AS VARCHAR) AS cnpj_cpf_raw,
                CAST(datEmissao AS VARCHAR) AS data_emissao_raw,
                CAST(vlrDocumento AS VARCHAR) AS vlr_documento_raw,
                CAST(vlrGlosa AS VARCHAR) AS vlr_glosa_raw,
                CAST(vlrLiquido AS VARCHAR) AS vlr_liquido_raw,
                TRY_CAST(numAno AS INTEGER) AS ano,
                TRY_CAST(numMes AS INTEGER) AS mes,
                TRY_CAST(numParcela AS INTEGER) AS num_parcela,
                CAST(ideDocumento AS VARCHAR) AS ide_documento
            FROM read_csv(
                {paths_sql},
                delim=';',
                header=true,
                quote='"',
                escape='"',
                all_varchar=true,
                ignore_errors=true
            )
        """
        df = con.execute(query).df()
    finally:
        con.close()

    return df


def engineer_ceap_features(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Limpa estornos, padroniza campos e calcula features comportamentais + proxies de auditoria."""
    df = raw_df.copy()
    total_bruto = int(len(df))

    df["vlr_documento"] = _parse_br_float(df["vlr_documento_raw"])
    df["vlr_glosa"] = _parse_br_float(df["vlr_glosa_raw"]).clip(lower=0.0)
    df["vlr_liquido"] = _parse_br_float(df["vlr_liquido_raw"])

    df["ano"] = pd.to_numeric(df["ano"], errors="coerce").fillna(0).astype(int)
    df["mes"] = pd.to_numeric(df["mes"], errors="coerce").fillna(1).clip(1, 12).astype(int)
    df["num_parcela"] = pd.to_numeric(df["num_parcela"], errors="coerce").fillna(0).astype(int)

    # Auditoria explícita de estornos / valores <= 0 (não descartados silenciosamente)
    mask_estorno = df["vlr_liquido"] <= 0.0
    n_estornos = int(mask_estorno.sum())
    vlr_estornos = float(df.loc[mask_estorno, "vlr_liquido"].sum())

    # Remove linhas de lideranças/partidos sem parlamentar individual quando necessário?
    # Mantém todos os registros com vlr_liquido > 0 e parlamentar preenchido
    df = df.loc[~mask_estorno].copy().reset_index(drop=True)

    df["parlamentar_nome"] = df["parlamentar_nome"].fillna("NAO_INFORMADO").astype(str).str.strip()
    df["parlamentar_id"] = df["parlamentar_id"].fillna("").astype(str).str.strip()
    df["parlamentar_key"] = np.where(
        df["parlamentar_id"].str.len() > 0,
        df["parlamentar_id"],
        "LIDER_" + df["parlamentar_nome"].str.upper().str.slice(0, 24),
    )
    df["uf"] = df["uf"].fillna("NA").astype(str).str.strip().replace({"": "NA", "None": "NA"})
    df["partido"] = df["partido"].fillna("NA").astype(str).str.strip().replace({"": "NA", "None": "NA"})
    df["subcota_raw"] = df["subcota_raw"].fillna("OUTRAS").astype(str).str.strip()
    df["subcota"] = df["subcota_raw"].map(shorten_subcota)
    df["fornecedor_nome"] = df["fornecedor_nome"].fillna("NAO_INFORMADO").astype(str).str.strip()
    df["ide_documento"] = df["ide_documento"].fillna("").astype(str).str.strip()

    # Padronização de CNPJ/CPF + máscara ética
    parsed_docs = [clean_cnpj_cpf(v) for v in df["cnpj_cpf_raw"]]
    df["cnpj_cpf_limpo"] = [p[0] for p in parsed_docs]
    df["tipo_doc_fornecedor"] = [p[1] for p in parsed_docs]
    df["fornecedor_id"] = np.where(
        df["cnpj_cpf_limpo"].str.len() > 0,
        df["cnpj_cpf_limpo"],
        "NOME_" + df["fornecedor_nome"].str.upper().str.slice(0, 32),
    )
    df["fornecedor_mask"] = [
        mask_identifier(d, t) for d, t in zip(df["cnpj_cpf_limpo"], df["tipo_doc_fornecedor"])
    ]
    df["eh_cpf_ou_sem_cnpj"] = (df["tipo_doc_fornecedor"] != "CNPJ").astype(np.int8)

    # Datas de emissão + indicadores de calendário (fim de semana e recesso parlamentar)
    dt = pd.to_datetime(df["data_emissao_raw"].astype(str).str.slice(0, 10), errors="coerce")
    n_datas_ausentes = int(dt.isna().sum())
    # Fallback seguro para 1º dia do ano-mês contábil apenas quando data de emissão vier ausente
    fallback_dt = pd.to_datetime(
        df["ano"].astype(str) + "-" + df["mes"].astype(str).str.zfill(2) + "-15",
        errors="coerce",
    )
    dt_eff = dt.fillna(fallback_dt)
    df["data_emissao"] = dt_eff.dt.strftime("%Y-%m-%d")
    df["ano_mes"] = df["ano"].astype(str) + "-" + df["mes"].astype(str).str.zfill(2)

    # Fim de semana (somente quando data de emissão real está presente)
    df["eh_fim_de_semana"] = ((dt.notna()) & (dt.dt.day_of_week >= 5)).astype(np.int8)
    # Recesso parlamentar constitucional aproximado: janeiro inteiro, 18-31 julho, 23-31 dezembro
    is_rec = dt.notna() & (
        (dt.dt.month == 1)
        | ((dt.dt.month == 7) & (dt.dt.day >= 18))
        | ((dt.dt.month == 12) & (dt.dt.day >= 23))
    )
    df["eh_recesso_parlamentar"] = is_rec.astype(np.int8)

    # -----------------------------------------------------------------------
    # Features comportamentais e estatísticas robustas (MAD / Fracionamento / HHI)
    # -----------------------------------------------------------------------
    df["log_vlr_liquido"] = np.log1p(df["vlr_liquido"])
    df["ratio_glosa"] = (df["vlr_glosa"] / np.maximum(df["vlr_documento"], 1.0)).clip(0.0, 1.0)

    # 1. Z-Score Robusto (MAD) e Razão vs Mediana por Subcota
    sub_med = df.groupby("subcota")["vlr_liquido"].transform("median")
    sub_abs_dev = (df["vlr_liquido"] - sub_med).abs()
    sub_mad = sub_abs_dev.groupby(df["subcota"]).transform("median")
    sub_scale = np.where(sub_mad > 1e-6, 1.4826 * sub_mad, np.maximum(sub_med * 0.25, 1.0))
    df["robust_z_subcota"] = ((df["vlr_liquido"] - sub_med) / sub_scale).clip(-5.0, 25.0)
    df["ratio_vs_mediana_subcota"] = (df["vlr_liquido"] / np.maximum(sub_med, 1.0)).clip(0.0, 500.0)
    df["log_ratio_subcota"] = np.log1p(df["ratio_vs_mediana_subcota"])

    # 2. Z-Score Robusto por Subcota + UF (captura disparidades regionais de passagens/aluguéis)
    grp_su = ["subcota", "uf"]
    su_med = df.groupby(grp_su)["vlr_liquido"].transform("median")
    su_mad = (df["vlr_liquido"] - su_med).abs().groupby([df["subcota"], df["uf"]]).transform("median")
    su_scale = np.where(su_mad > 1e-6, 1.4826 * su_mad, sub_scale)
    df["robust_z_subcota_uf"] = ((df["vlr_liquido"] - su_med) / su_scale).clip(-5.0, 25.0)

    # 3. Razão vs Mediana do Próprio Fornecedor
    forn_med = df.groupby("fornecedor_id")["vlr_liquido"].transform("median")
    df["ratio_vs_mediana_fornecedor"] = (df["vlr_liquido"] / np.maximum(forn_med, 1.0)).clip(0.0, 500.0)
    df["log_ratio_fornecedor"] = np.log1p(df["ratio_vs_mediana_fornecedor"])

    # 4. Fracionamento no mesmo dia (mesmo parlamentar + fornecedor + data de emissão)
    day_grp = ["parlamentar_key", "fornecedor_id", "data_emissao"]
    df["notas_mesmo_dia_forn_parl"] = df.groupby(day_grp)["vlr_liquido"].transform("count").astype(np.int32)
    df["soma_dia_forn_parl"] = df.groupby(day_grp)["vlr_liquido"].transform("sum")
    df["log_notas_mesmo_dia"] = np.log1p(df["notas_mesmo_dia_forn_parl"])
    df["log_soma_dia"] = np.log1p(df["soma_dia_forn_parl"])

    # Flag de duplicata exata (NÃO entra nas features de modelo — usado apenas na avaliação!)
    dup_grp = ["parlamentar_key", "fornecedor_id", "data_emissao", "vlr_liquido"]
    df["qtd_duplicata_exata"] = df.groupby(dup_grp)["vlr_liquido"].transform("count").astype(np.int32)
    df["valor_duplicado_exato_flag"] = (
        (df["qtd_duplicata_exata"] >= 2) & (df["vlr_liquido"] >= 200.0)
    ).astype(np.int8)

    # 5. Concentração de Receita do Fornecedor (HHI e Single-Client Vendors)
    pf_agg = (
        df.groupby(["fornecedor_id", "parlamentar_key"], as_index=False)["vlr_liquido"]
        .sum()
        .rename(columns={"vlr_liquido": "vlr_parl_forn"})
    )
    forn_tot = pf_agg.groupby("fornecedor_id")["vlr_parl_forn"].transform("sum")
    pf_agg["share"] = pf_agg["vlr_parl_forn"] / np.maximum(forn_tot, 1e-6)
    pf_agg["share_sq"] = pf_agg["share"] ** 2

    forn_stats = (
        pf_agg.groupby("fornecedor_id", as_index=False)
        .agg(
            forn_total_recebido=("vlr_parl_forn", "sum"),
            forn_n_parlamentares=("parlamentar_key", "nunique"),
            forn_concentracao_hhi=("share_sq", "sum"),
        )
    )
    df = df.merge(forn_stats, on="fornecedor_id", how="left")
    df = df.merge(
        pf_agg[["fornecedor_id", "parlamentar_key", "share"]].rename(columns={"share": "forn_share_top_parl"}),
        on=["fornecedor_id", "parlamentar_key"],
        how="left",
    )
    df["log_forn_total"] = np.log1p(df["forn_total_recebido"])

    # 6. Participação da nota no gasto mensal do parlamentar
    parl_mes_tot = df.groupby(["parlamentar_key", "ano_mes"])["vlr_liquido"].transform("sum")
    df["parl_share_no_mes"] = (df["vlr_liquido"] / np.maximum(parl_mes_tot, 1.0)).clip(0.0, 1.0)

    # -----------------------------------------------------------------------
    # Proxies Objetivos de Risco de Auditoria (EXCLUSIVOS para avaliação Lift@K)
    # -----------------------------------------------------------------------
    df["rf_fracionamento_duplicata"] = (
        (df["valor_duplicado_exato_flag"] == 1)
        | ((df["notas_mesmo_dia_forn_parl"] >= 3) & (df["soma_dia_forn_parl"] >= 2_000.0))
    ).astype(np.int8)
    df["rf_valor_extremo_subcota"] = (
        (df["robust_z_subcota"] >= 4.0) & (df["vlr_liquido"] >= 3_000.0)
    ).astype(np.int8)
    df["rf_fornecedor_exclusivo_alto_valor"] = (
        (df["forn_concentracao_hhi"] >= SINGLE_CLIENT_MIN_HHI)
        & (df["forn_total_recebido"] >= SINGLE_CLIENT_MIN_REVENUE_BRL)
        & (df["tipo_doc_fornecedor"] == "CNPJ")
    ).astype(np.int8)
    df["rf_atipico_temporal_doc"] = (
        (((df["eh_fim_de_semana"] == 1) | (df["eh_recesso_parlamentar"] == 1)) & (df["vlr_liquido"] >= 10_000.0))
        | ((df["eh_cpf_ou_sem_cnpj"] == 1) & (df["vlr_liquido"] >= 5_000.0))
    ).astype(np.int8)

    df["red_flags_count"] = (
        df["rf_fracionamento_duplicata"]
        + df["rf_valor_extremo_subcota"]
        + df["rf_fornecedor_exclusivo_alto_valor"]
        + df["rf_atipico_temporal_doc"]
    ).astype(np.int8)
    df["eh_risco_proxy"] = (df["red_flags_count"] >= 1).astype(np.int8)
    df["eh_alto_risco_proxy"] = (df["red_flags_count"] >= 2).astype(np.int8)

    keep_cols = [
        "ide_documento",
        "ano",
        "mes",
        "ano_mes",
        "data_emissao",
        "parlamentar_key",
        "parlamentar_nome",
        "uf",
        "partido",
        "subcota",
        "fornecedor_id",
        "fornecedor_mask",
        "fornecedor_nome",
        "tipo_doc_fornecedor",
        "vlr_documento",
        "vlr_glosa",
        "vlr_liquido",
        "log_vlr_liquido",
        "robust_z_subcota",
        "robust_z_subcota_uf",
        "ratio_vs_mediana_subcota",
        "log_ratio_subcota",
        "ratio_vs_mediana_fornecedor",
        "log_ratio_fornecedor",
        "notas_mesmo_dia_forn_parl",
        "log_notas_mesmo_dia",
        "soma_dia_forn_parl",
        "log_soma_dia",
        "forn_n_parlamentares",
        "forn_total_recebido",
        "log_forn_total",
        "forn_concentracao_hhi",
        "forn_share_top_parl",
        "parl_share_no_mes",
        "eh_fim_de_semana",
        "eh_recesso_parlamentar",
        "eh_cpf_ou_sem_cnpj",
        "ratio_glosa",
        "valor_duplicado_exato_flag",
        "rf_fracionamento_duplicata",
        "rf_valor_extremo_subcota",
        "rf_fornecedor_exclusivo_alto_valor",
        "rf_atipico_temporal_doc",
        "red_flags_count",
        "eh_risco_proxy",
        "eh_alto_risco_proxy",
    ]
    out_df = df[keep_cols].copy()

    summary: dict[str, Any] = {
        "gerado_em_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "registros_brutos": total_bruto,
        "estornos_ou_nao_positivos_removidos": n_estornos,
        "pct_estornos": round(n_estornos / max(1, total_bruto) * 100.0, 2),
        "valor_estornos_brl": round(vlr_estornos, 2),
        "registros_positivos_modelagem": int(len(out_df)),
        "valor_total_liquido_brl": round(float(out_df["vlr_liquido"].sum()), 2),
        "datas_emissao_ausentes_imputadas": n_datas_ausentes,
        "parlamentares_unicos": int(out_df["parlamentar_key"].nunique()),
        "fornecedores_unicos": int(out_df["fornecedor_id"].nunique()),
        "subcotas_unicas": int(out_df["subcota"].nunique()),
        "distribuicao_ano": {
            str(k): {
                "notas": int(v["notas"]),
                "valor_total_brl": round(float(v["valor_total_brl"]), 2),
            }
            for k, v in out_df.groupby("ano")
            .agg(notas=("vlr_liquido", "count"), valor_total_brl=("vlr_liquido", "sum"))
            .iterrows()
        },
        "prevalencia_red_flags": {
            "duplicata_exata": int(out_df["valor_duplicado_exato_flag"].sum()),
            "rf_fracionamento_duplicata": int(out_df["rf_fracionamento_duplicata"].sum()),
            "rf_valor_extremo_subcota": int(out_df["rf_valor_extremo_subcota"].sum()),
            "rf_fornecedor_exclusivo_alto_valor": int(out_df["rf_fornecedor_exclusivo_alto_valor"].sum()),
            "rf_atipico_temporal_doc": int(out_df["rf_atipico_temporal_doc"].sum()),
            "pelo_menos_1_red_flag": int(out_df["eh_risco_proxy"].sum()),
            "multi_sinal_2_ou_mais_red_flags": int(out_df["eh_alto_risco_proxy"].sum()),
            "pct_multi_sinal": round(float(out_df["eh_alto_risco_proxy"].mean()) * 100.0, 3),
        },
    }
    return out_df, summary


def build_ceap_feature_store(
    raw_dir: Path = RAW_DATA_DIR,
    years: tuple[int, ...] = CEAP_YEARS,
    out_parquet: Path = CEAP_FEATURES_PARQUET,
    quality_json: Path = DATA_QUALITY_JSON,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Executa ETL completo da CEAP (CSV bruto -> Parquet de features + resumo de qualidade)."""
    csv_paths = [raw_dir / f"Ano-{y}.csv" for y in years]
    raw_df = load_raw_ceap_duckdb(csv_paths)
    feat_df, summary = engineer_ceap_features(raw_df)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(out_parquet, index=False, compression="snappy")

    quality_json.parent.mkdir(parents=True, exist_ok=True)
    quality_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return feat_df, summary


if __name__ == "__main__":
    feat_df, summary = build_ceap_feature_store()
    print(
        f"ETL CEAP concluído: {summary['registros_brutos']:,} brutos -> "
        f"{summary['registros_positivos_modelagem']:,} positivos "
        f"(estornos removidos: {summary['estornos_ou_nao_positivos_removidos']:,} | {summary['pct_estornos']}%) | "
        f"Total líquido: R$ {summary['valor_total_liquido_brl']/1e6:,.2f} mi"
    )
    print(f"Parquet salvo em: {CEAP_FEATURES_PARQUET.relative_to(PROJECT_ROOT).as_posix()}")
