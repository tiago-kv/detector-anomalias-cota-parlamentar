"""Análise de Grafos Bipartidos (NetworkX): Parlamentar <-> Fornecedor (CNPJ/CPF).

Identifica estruturas de risco invisíveis à análise tabular isolada:
- Fornecedores exclusivos de alto valor (single-client vendors: grau=1 e receita >= R$ 100 mil);
- Hubs nacionais (fornecedores centrais por grau e PageRank ponderado);
- Comunidades modulares no núcleo financeiro da rede (concentração regional/temática);
- Exportação leve de métricas em ``reports/graph_metrics.json`` (sem nomes acusatórios).

Uso:
    python -m src.graph_analysis
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src.config import (
    CEAP_FEATURES_PARQUET,
    GRAPH_METRICS_JSON,
    PROJECT_ROOT,
    SINGLE_CLIENT_MIN_REVENUE_BRL,
)


def build_bipartite_ceap_graph(df: pd.DataFrame) -> tuple[nx.Graph, pd.DataFrame]:
    """Constrói grafo bipartido ponderado Parlamentar <-> Fornecedor (CNPJ/CPF válidos)."""
    # Agrega arestas (Parlamentar, Fornecedor) pelo valor total liquidado
    edges_df = (
        df.groupby(
            ["parlamentar_key", "uf", "partido", "fornecedor_id", "fornecedor_mask", "tipo_doc_fornecedor"],
            as_index=False,
        )
        .agg(
            vlr_total=("vlr_liquido", "sum"),
            n_notas=("vlr_liquido", "count"),
            subcota_principal=("subcota", lambda s: s.mode().iloc[0] if len(s) else "Outras"),
        )
    )

    G = nx.Graph()
    for row in edges_df.itertuples(index=False):
        p_node = f"P:{row.parlamentar_key}"
        f_node = f"F:{row.fornecedor_id}"
        if not G.has_node(p_node):
            G.add_node(p_node, bipartite=0, kind="parlamentar", uf=row.uf, partido=row.partido)
        if not G.has_node(f_node):
            G.add_node(
                f_node,
                bipartite=1,
                kind="fornecedor",
                fornecedor_mask=row.fornecedor_mask,
                tipo_doc=row.tipo_doc_fornecedor,
                subcota_principal=row.subcota_principal,
            )
        G.add_edge(
            p_node,
            f_node,
            weight=float(row.vlr_total),
            n_notas=int(row.n_notas),
            subcota=row.subcota_principal,
        )

    return G, edges_df


def analyze_ceap_graph(
    df: pd.DataFrame,
    min_single_client_brl: float = SINGLE_CLIENT_MIN_REVENUE_BRL,
    core_edge_min_brl: float = 20_000.0,
) -> dict[str, Any]:
    """Calcula métricas estruturais, single-client vendors, hubs e comunidades NetworkX."""
    G, edges_df = build_bipartite_ceap_graph(df)

    p_nodes = [n for n, d in G.nodes(data=True) if d.get("kind") == "parlamentar"]
    f_nodes = [n for n, d in G.nodes(data=True) if d.get("kind") == "fornecedor"]
    total_spend = float(edges_df["vlr_total"].sum())

    # Estatísticas por fornecedor na rede
    vendor_rows: list[dict[str, Any]] = []
    for f_node in f_nodes:
        deg = int(G.degree(f_node))
        weights = [float(G[f_node][nbr]["weight"]) for nbr in G.neighbors(f_node)]
        tot_v = float(sum(weights))
        shares = [w / max(tot_v, 1e-9) for w in weights]
        hhi = float(sum(s * s for s in shares))
        ndata = G.nodes[f_node]
        ufs = sorted({str(G.nodes[nbr].get("uf", "NA")) for nbr in G.neighbors(f_node)})
        vendor_rows.append(
            {
                "fornecedor_node": f_node,
                "fornecedor_mask": ndata.get("fornecedor_mask", ""),
                "tipo_doc": ndata.get("tipo_doc", ""),
                "subcota_principal": ndata.get("subcota_principal", ""),
                "grau_parlamentares": deg,
                "vlr_total_brl": round(tot_v, 2),
                "hhi": round(hhi, 4),
                "ufs_atendidas": ",".join(ufs[:4]),
                "n_ufs": len(ufs),
            }
        )
    vdf = pd.DataFrame(vendor_rows)

    # 1. Fornecedores exclusivos de alto valor (Single-Client Vendors: grau=1, CNPJ, >= R$ 100k)
    sc_all = vdf[vdf["grau_parlamentares"] == 1]
    sc_high = vdf[
        (vdf["grau_parlamentares"] == 1)
        & (vdf["tipo_doc"] == "CNPJ")
        & (vdf["vlr_total_brl"] >= min_single_client_brl)
    ].sort_values("vlr_total_brl", ascending=False)

    sc_by_subcota = (
        sc_high.groupby("subcota_principal", as_index=False)
        .agg(
            n_fornecedores=("fornecedor_node", "count"),
            valor_total_brl=("vlr_total_brl", "sum"),
        )
        .sort_values("valor_total_brl", ascending=False)
        .head(10)
    )
    sc_by_subcota["valor_mi"] = (sc_by_subcota["valor_total_brl"] / 1e6).round(2)

    # 2. Núcleo financeiro da rede (arestas >= core_edge_min_brl) para PageRank e Comunidades
    core_edges = [(u, v, d) for u, v, d in G.edges(data=True) if d["weight"] >= core_edge_min_brl]
    G_core = nx.Graph()
    for u, v, d in core_edges:
        G_core.add_node(u, **G.nodes[u])
        G_core.add_node(v, **G.nodes[v])
        G_core.add_edge(u, v, **d)

    communities_info: list[dict[str, Any]] = []
    modularity_val = 0.0
    if G_core.number_of_edges() >= 10:
        comms = list(nx.algorithms.community.greedy_modularity_communities(G_core, weight="weight"))
        modularity_val = float(nx.algorithms.community.modularity(G_core, comms, weight="weight"))
        for cid, cset in enumerate(comms[:8], start=1):
            sub_g = G_core.subgraph(cset)
            p_in = [n for n in cset if G_core.nodes[n].get("kind") == "parlamentar"]
            f_in = [n for n in cset if G_core.nodes[n].get("kind") == "fornecedor"]
            uf_counts = pd.Series([G_core.nodes[n].get("uf", "NA") for n in p_in]).value_counts()
            top_uf = str(uf_counts.index[0]) if len(uf_counts) else "NA"
            top_uf_share = float(uf_counts.iloc[0] / max(1, len(p_in)) * 100.0) if len(uf_counts) else 0.0
            vol_comm = float(sum(d["weight"] for _, _, d in sub_g.edges(data=True)))
            communities_info.append(
                {
                    "comunidade_id": cid,
                    "n_parlamentares": len(p_in),
                    "n_fornecedores": len(f_in),
                    "uf_predominante": top_uf,
                    "share_uf_predominante_pct": round(top_uf_share, 1),
                    "volume_mi_brl": round(vol_comm / 1e6, 2),
                }
            )

    # 3. Top Hubs (fornecedores que atendem mais parlamentares + PageRank ponderado no núcleo)
    pr = nx.pagerank(G_core, weight="weight") if G_core.number_of_nodes() >= 5 else {}
    vdf["pagerank_core"] = vdf["fornecedor_node"].map(lambda n: round(float(pr.get(n, 0.0)), 6))
    top_hubs = vdf.sort_values(["grau_parlamentares", "vlr_total_brl"], ascending=False).head(10)

    # Faixas de concentração de fornecedores por grau (1, 2-5, 6-20, 21+)
    deg_bins = [
        ("Exclusivo (1 parl.)", vdf[vdf["grau_parlamentares"] == 1]),
        ("Restrito (2–5 parl.)", vdf[vdf["grau_parlamentares"].between(2, 5)]),
        ("Intermediário (6–20)", vdf[vdf["grau_parlamentares"].between(6, 20)]),
        ("Hub Nacional (21+)", vdf[vdf["grau_parlamentares"] >= 21]),
    ]
    concentration_tiers = [
        {
            "faixa_grau": label,
            "n_fornecedores": int(len(sub)),
            "pct_fornecedores": round(len(sub) / max(1, len(vdf)) * 100.0, 2),
            "valor_mi_brl": round(float(sub["vlr_total_brl"].sum()) / 1e6, 2),
            "pct_gasto_total": round(float(sub["vlr_total_brl"].sum()) / max(1.0, total_spend) * 100.0, 2),
        }
        for label, sub in deg_bins
    ]

    return {
        "rede_completa": {
            "n_parlamentares": len(p_nodes),
            "n_fornecedores": len(f_nodes),
            "n_arestas": int(G.number_of_edges()),
            "componentes_conexos": int(nx.number_connected_components(G)),
            "grau_medio_parlamentar": round(float(np.mean([G.degree(n) for n in p_nodes])), 2) if p_nodes else 0.0,
            "grau_medio_fornecedor": round(float(np.mean([G.degree(n) for n in f_nodes])), 2) if f_nodes else 0.0,
            "gasto_total_mi_brl": round(total_spend / 1e6, 2),
        },
        "single_client_vendors": {
            "limiar_brl": min_single_client_brl,
            "total_exclusivos_todos": int(len(sc_all)),
            "pct_fornecedores_exclusivos": round(len(sc_all) / max(1, len(vdf)) * 100.0, 2),
            "exclusivos_alto_valor_cnpj": int(len(sc_high)),
            "valor_exclusivos_alto_valor_mi_brl": round(float(sc_high["vlr_total_brl"].sum()) / 1e6, 2),
            "pct_gasto_exclusivos_alto_valor": round(
                float(sc_high["vlr_total_brl"].sum()) / max(1.0, total_spend) * 100.0, 2
            ),
            "por_subcota": sc_by_subcota[["subcota_principal", "n_fornecedores", "valor_mi"]].to_dict(orient="records"),
            "top_10_exclusivos_mascarados": sc_high[
                ["fornecedor_mask", "subcota_principal", "ufs_atendidas", "vlr_total_brl"]
            ]
            .head(10)
            .to_dict(orient="records"),
        },
        "faixas_concentracao_grau": concentration_tiers,
        "nucleo_comunidades": {
            "limiar_aresta_brl": core_edge_min_brl,
            "nos_nucleo": int(G_core.number_of_nodes()),
            "arestas_nucleo": int(G_core.number_of_edges()),
            "modularidade_louvain_greedy": round(modularity_val, 4),
            "top_comunidades": communities_info,
        },
        "top_10_hubs_mascarados": top_hubs[
            ["fornecedor_mask", "subcota_principal", "grau_parlamentares", "n_ufs", "vlr_total_brl", "pagerank_core"]
        ].to_dict(orient="records"),
    }


def main() -> None:
    df = pd.read_parquet(CEAP_FEATURES_PARQUET)
    metrics = analyze_ceap_graph(df)
    GRAPH_METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    GRAPH_METRICS_JSON.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sc = metrics["single_client_vendors"]
    rc = metrics["rede_completa"]
    print(
        f"Grafo CEAP: {rc['n_parlamentares']} parlamentares <-> {rc['n_fornecedores']:,} fornecedores "
        f"({rc['n_arestas']:,} arestas) | Exclusivos >= R$ 100k: {sc['exclusivos_alto_valor_cnpj']} CNPJs "
        f"(R$ {sc['valor_exclusivos_alto_valor_mi_brl']:.2f} mi = {sc['pct_gasto_exclusivos_alto_valor']}% do gasto)"
    )
    print(f"Salvo em: {GRAPH_METRICS_JSON.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
