"""Configurações centrais e caminhos 100% portáteis via pathlib."""

from __future__ import annotations

from pathlib import Path

# Raiz do repositório resolvida dinamicamente (zero caminhos absolutos locais)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Artefatos processados (Parquet ignorado no Git) e relatórios leves (versionáveis)
CEAP_FEATURES_PARQUET = PROCESSED_DATA_DIR / "ceap_features.parquet"
CEAP_SCORED_PARQUET = PROCESSED_DATA_DIR / "ceap_scored.parquet"

DOWNLOAD_METADATA_JSON = RAW_DATA_DIR / "download_metadata.json"
DATA_QUALITY_JSON = REPORTS_DIR / "data_quality_summary.json"
MODEL_METRICS_JSON = REPORTS_DIR / "anomaly_metrics.json"
GRAPH_METRICS_JSON = REPORTS_DIR / "graph_metrics.json"

# Fonte Oficial — Câmara dos Deputados (Cota Parlamentar — CEAP)
CEAP_YEARS: tuple[int, ...] = (2024, 2025)
CEAP_ZIP_URL_TEMPLATE = "https://www.camara.leg.br/cotas/Ano-{year}.csv.zip"

# Features numéricas contínuas alimentadas aos detectores (sem flags binários de avaliação)
MODEL_FEATURE_COLS: tuple[str, ...] = (
    "log_vlr_liquido",
    "robust_z_subcota",
    "robust_z_subcota_uf",
    "log_ratio_subcota",
    "log_ratio_fornecedor",
    "log_notas_mesmo_dia",
    "log_soma_dia",
    "forn_concentracao_hhi",
    "forn_share_top_parl",
    "log_forn_total",
    "parl_share_no_mes",
    "eh_fim_de_semana",
    "eh_recesso_parlamentar",
    "eh_cpf_ou_sem_cnpj",
    "ratio_glosa",
)

# Limiares objetivos de auditoria (usados em proxies de risco e grafos)
SINGLE_CLIENT_MIN_REVENUE_BRL = 100_000.0
SINGLE_CLIENT_MIN_HHI = 0.90
RANDOM_STATE = 42
