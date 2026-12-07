"""Coleta portátil dos arquivos oficiais anuais da CEAP (Câmara dos Deputados).

Baixa os arquivos compactados oficiais ``Ano-2024.csv.zip`` e ``Ano-2025.csv.zip``,
extrai os CSVs em ``data/raw/`` e registra metadados da coleta em JSON.

Uso:
    python -m src.download_data
    python -m src.download_data --force
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import zipfile

import requests
from requests.adapters import HTTPAdapter
import truststore
from urllib3.util.retry import Retry

from src.config import (
    CEAP_YEARS,
    CEAP_ZIP_URL_TEMPLATE,
    DOWNLOAD_METADATA_JSON,
    PROJECT_ROOT,
    RAW_DATA_DIR,
)

truststore.inject_into_ssl()


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "detector-anomalias-ceap/1.0 (open-data-portfolio)"})
    return session


def download_ceap_years(
    years: tuple[int, ...] = CEAP_YEARS,
    raw_dir: Path = RAW_DATA_DIR,
    metadata_path: Path = DOWNLOAD_METADATA_JSON,
    force: bool = False,
) -> list[Path]:
    """Baixa e extrai os CSVs anuais oficiais da CEAP de forma idempotente."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = _build_session()
    extracted_csvs: list[Path] = []
    files_meta: list[dict] = []
    t0 = time.perf_counter()

    for year in years:
        url = CEAP_ZIP_URL_TEMPLATE.format(year=year)
        zip_path = raw_dir / f"Ano-{year}.csv.zip"
        csv_path = raw_dir / f"Ano-{year}.csv"

        if not csv_path.exists() or force:
            resp = session.get(url, timeout=90, stream=True)
            resp.raise_for_status()
            with zip_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)

            with zipfile.ZipFile(zip_path, "r") as zf:
                csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
                if not csv_members:
                    raise RuntimeError(f"Nenhum CSV encontrado dentro de {zip_path.name}")
                with zf.open(csv_members[0]) as src_f, csv_path.open("wb") as dst_f:
                    dst_f.write(src_f.read())

        extracted_csvs.append(csv_path)
        files_meta.append(
            {
                "ano": year,
                "url_oficial": url,
                "arquivo_csv": csv_path.name,
                "tamanho_zip_mb": round(zip_path.stat().st_size / (1024 * 1024), 2) if zip_path.exists() else None,
                "tamanho_csv_mb": round(csv_path.stat().st_size / (1024 * 1024), 2),
            }
        )

    meta = {
        "fonte": "Câmara dos Deputados — Dados Abertos (CEAP)",
        "coletado_em_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duracao_segundos": round(time.perf_counter() - t0, 2),
        "anos": list(years),
        "arquivos": files_meta,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return extracted_csvs


def main() -> None:
    parser = argparse.ArgumentParser(description="Baixa os dados oficiais anuais da CEAP (2024–2025).")
    parser.add_argument("--force", action="store_true", help="Força novo download sobrescrevendo arquivos existentes.")
    args = parser.parse_args()

    csvs = download_ceap_years(force=args.force)
    for p in csvs:
        print(f"OK: {p.relative_to(PROJECT_ROOT).as_posix()} ({p.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
