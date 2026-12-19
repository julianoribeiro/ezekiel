"""Vazão máxima da rede de estágios (banca de qualificação, 13/12/2026:
"vazão → algoritmos de fluxo máximo").

A rede calibrada (estágios, capacidades, roteamento) é vista de duas formas:

  1. FLUXO MÁXIMO / CORTE MÍNIMO (Ford–Fulkerson; Edmonds–Karp no
     networkx): cada estágio é desdobrado em entrada→saída com capacidade
     μ_s (itens/dia que os servidores do estágio conseguem concluir); as
     arestas entre estágios (roteamento observado > 0), da fonte para os
     estágios de entrada e dos estágios para a conclusão têm capacidade
     ilimitada. O fluxo máximo é um limite SUPERIOR da vazão com roteamento
     livre; o corte mínimo aponta o(s) estágio(s) que o limitam — a
     restrição no sentido da Teoria das Restrições.
  2. EQUAÇÕES DE TRÁFEGO (análise operacional; redes de Jackson): com o
     roteamento observado, cada item que entra visita o estágio s em média
     v_s vezes (v = e + Pᵀv). A vazão máxima sustentável é
     TH* = min_s μ_s / v_s e o gargalo é o argmin. Mais apertado que (1)
     porque respeita as proporções de roteamento (inclusive retrabalho).

Capacidade de um estágio: μ_s = c_s / h_s, com c_s servidores e h_s o tempo
médio que uma visita ocupa um servidor, como no simulador:
    h_s = E[min(D·escala, corte)] = ∫₀^corte S(t/escala) dt,
S = curva de Kaplan–Meier da permanência (inclui a massa que estaciona),
corte = idade a partir da qual a visita deixa de ocupar servidor
(release_aged). Estágios sem capacidade finita (Backlog) têm μ = ∞.
`stage_capacity` (só com o diagnóstico salvo) usa a aproximação
h ≈ (1 − p)·min(E[D | sai]·escala, corte) + p·corte, que superestima h quando
a cauda é longa; prefira `capacity_from_model`.

Rede de trabalho para o fluxo máximo: estágios ilimitados (Backlog) são
tratados como parte da fonte — um item que sai do Backlog direto para a
conclusão não usa capacidade e tornaria o fluxo máximo infinito. Saídas de
um estágio finito para um ilimitado contam como saída da rede.

Carga do gargalo: ρ = λ · v_s / μ_s (λ = chegadas/dia na calibração). Com
ρ < 1 não há fila por capacidade no gargalo: as decisões de WIP e prioridade
quase não mudam o fluxo — diagnóstico a priori do alcance do DCOP.
"""

from __future__ import annotations

import math

import networkx as nx
import numpy as np

DONE = "DONE"


def stage_capacity(diag: dict) -> dict[str, float]:
    """μ_s (itens/dia) a partir do diagnóstico de calibração."""
    mu = {}
    for s in diag["stages"]:
        c = diag["servers"].get(s)
        if not c:
            mu[s] = math.inf
            continue
        sp = diag["stage_params"][s]
        scale = diag.get("service_scale", {}).get(s, 1.0)
        mean = sp.get("km_mean_if_leaves")
        cap = sp.get("active_age_cap_days")
        cap = math.inf if cap is None else float(cap)
        p = float(sp.get("km_p_parked") or 0.0)
        if mean is None or not np.isfinite(mean):
            mu[s] = math.inf
            continue
        h = (1 - p) * min(mean * scale, cap) + (p * cap if np.isfinite(cap) else 0.0)
        mu[s] = c / h if h > 0 else math.inf
    return mu


def capacity_from_model(model) -> dict[str, float]:
    """μ_s exato do modelo calibrado (SimModel): c / ∫₀^corte S(t/escala) dt."""
    mu = {}
    for st in model.stages:
        if not st.servers:
            mu[st.name] = math.inf
            continue
        cap = st.server_age_cap
        t = np.asarray(st.km_times, float) * st.service_scale
        S = np.asarray(st.km_surv, float)
        if not len(t):
            mu[st.name] = math.inf
            continue
        # S é degrau: 1 em [0, t0), S[i] em [t_i, t_{i+1}); após o último, S[-1]
        edges = np.r_[0.0, t]
        vals = np.r_[1.0, S]
        hi = np.r_[t, math.inf]
        if np.isfinite(cap):
            seg = np.clip(np.minimum(hi, cap) - edges, 0.0, None)
        else:
            if vals[-1] > 0:
                mu[st.name] = 0.0
                continue
            seg = np.where(np.isfinite(hi), hi - edges, 0.0)
        h = float((vals * seg).sum())
        mu[st.name] = st.servers / h if h > 0 else math.inf
    return mu


def visit_ratios(diag: dict) -> dict[str, float]:
    st = list(diag["stages"])
    idx = {s: i for i, s in enumerate(st)}
    n = len(st)
    P = np.zeros((n, n))
    for s, row in diag["routing"].items():
        for t, p in row.items():
            if s in idx and t in idx:
                P[idx[s], idx[t]] = p
    e = np.array([diag["entry_probs"].get(s, 0.0) for s in st])
    v = np.linalg.solve(np.eye(n) - P.T, e)
    return {s: float(v[idx[s]]) for s in st}


def max_flow(diag: dict, mu: dict[str, float]) -> dict:
    G = nx.DiGraph()
    BIG = 1e12
    unb = {s for s in diag["stages"] if not np.isfinite(mu[s])}
    for s in diag["stages"]:
        if s in unb:
            continue
        G.add_edge(("in", s), ("out", s), capacity=mu[s])
        if diag["entry_probs"].get(s, 0) > 0 or any(
                diag["routing"].get(u, {}).get(s, 0) > 0 for u in unb):
            G.add_edge("SRC", ("in", s), capacity=BIG)
        for t, p in diag["routing"].get(s, {}).items():
            if p <= 0:
                continue
            if t == DONE or t in unb:
                G.add_edge(("out", s), "SNK", capacity=BIG)
            elif t in mu:
                G.add_edge(("out", s), ("in", t), capacity=BIG)
    if "SRC" not in G or "SNK" not in G:
        return {"value_per_day": math.inf, "min_cut_stages": [], "check_equal_maxflow": True}
    value, (reach, _) = nx.minimum_cut(G, "SRC", "SNK")
    value_ff, _ = nx.maximum_flow(G, "SRC", "SNK")
    cut = sorted(s for s in diag["stages"] if ("in", s) in reach and ("out", s) not in reach)
    return {"value_per_day": float(value) if value < BIG else math.inf, "min_cut_stages": cut,
            "check_equal_maxflow": bool(abs(value - value_ff) < 1e-6 * max(1.0, value))}


def throughput_bounds(diag: dict, days_per_week: float = 7.0, mu: dict[str, float] | None = None) -> dict:
    """`diag`: stages, routing, entry_probs, arrival_rate_per_day (e servers,
    stage_params, service_scale quando `mu` não é dado)."""
    mu = mu if mu is not None else stage_capacity(diag)
    v = visit_ratios(diag)
    ratio = {s: (mu[s] / v[s] if v[s] > 1e-12 else math.inf) for s in diag["stages"]}
    finite = {s: r for s, r in ratio.items() if np.isfinite(r)}
    bott = min(finite, key=finite.get) if finite else None
    lam = float(diag["arrival_rate_per_day"])
    mf = max_flow(diag, mu)
    wk = days_per_week
    return {
        "capacity_per_day": mu,
        "visit_ratios": v,
        "traffic_bound_per_week": finite[bott] * wk if bott else math.inf,
        "traffic_bottleneck": bott,
        "maxflow_per_week": mf["value_per_day"] * wk,
        "min_cut_stages": mf["min_cut_stages"],
        "maxflow_check": mf["check_equal_maxflow"],
        "arrivals_per_week": lam * wk,
        "load_by_stage": {s: (lam * v[s] / mu[s] if np.isfinite(mu[s]) and mu[s] > 0 else 0.0)
                          for s in diag["stages"]},
        "bottleneck_load": (lam * v[bott] / mu[bott]) if bott else 0.0,
    }
