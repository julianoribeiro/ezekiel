"""Validação do log simulado contra o original (heurística de Ferronato / Sim2Log).

Compara, no nível de etapas do quadro:
  1. volume e chegadas (intervalo médio, distribuição por dia da semana);
  2. lead time (criação -> Deploy): mediana, P80, teste KS, fração concluída;
  3. permanência média e mediana por etapa;
  4. DFG (similaridade de cosseno das frequências relativas de arestas) e variantes;
  5. fitness e precisão (token replay, pm4py) do log simulado no modelo descoberto
     do original (Inductive Miner), como no PM4SOS (aceite: fitness >= limiar do usuário);
  6. WIP médio por etapa (fila), como na comparação de logs do Sim2Log;
  7. nota de qualidade 0-10 em 4 dimensões (Verhulst, 2016): acurácia, completude,
     consistência, unicidade.

Uso: python validar.py DIR_SIMULADO [--limiar 0.75]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gerar_simulado import OCEL_PADRAO, PERFIL_PADRAO, TERMINAL, _horas, ler_base  # noqa: E402

warnings.filterwarnings("ignore")


def resumo_log(casos, t_exp):
    criados = sorted(c["criado"] for c in casos)
    inter = np.diff([t.timestamp() / 3600 for t in criados])
    dia = np.bincount([t.weekday() for t in criados], minlength=7) / len(criados)
    lead, concl = [], 0
    km_t, km_d = [], []
    perm = collections.defaultdict(list)
    dfg = collections.Counter()
    variantes = collections.Counter()
    wip_h = collections.Counter()
    for c in casos:
        p = c["passos"]
        variantes[tuple(e for e, _ in p)] += 1
        for (e1, t1), (e2, t2) in zip(p, p[1:]):
            perm[e1].append(_horas(t1, t2))
            dfg[(e1, e2)] += 1
            wip_h[e1] += _horas(t1, t2)
        if p[-1][0] == TERMINAL:
            concl += 1
            lead.append(_horas(c["criado"], p[-1][1]) / 24)
            km_t.append(lead[-1]); km_d.append(1)
        else:
            km_t.append(_horas(c["criado"], t_exp) / 24); km_d.append(0)
            wip_h[p[-1][0]] += _horas(p[-1][1], t_exp)
    span = _horas(criados[0], t_exp)
    return dict(n=len(casos), eventos=sum(len(c["passos"]) for c in casos),
                inter_h=float(inter.mean()), dia=dia, lead=np.array(lead),
                frac_concl=concl / len(casos), km=km_quantis(km_t, km_d),
                passos_por_caso=float(np.mean([len(c["passos"]) for c in casos])), perm=perm, dfg=dfg, variantes=variantes,
                wip={e: h / span for e, h in wip_h.items()})


def km_quantis(t, d, qs=(50, 80)):
    """Lead time por Kaplan-Meier (itens abertos censurados), como o P80 da tese."""
    t, d = np.asarray(t, float), np.asarray(d, int)
    o = np.lexsort((-d, t))
    t, d = t[o], d[o]
    s = np.cumprod(1.0 - d / (len(t) - np.arange(len(t))))
    out = {}
    for q in qs:
        i = np.searchsorted(-s, -(1 - q / 100), side="left")
        out[f"p{q}"] = round(float(t[i]), 1) if i < len(t) else None
    return out


def cosseno(a, b):
    ks = set(a) | set(b)
    va = np.array([a.get(k, 0) for k in ks], float)
    vb = np.array([b.get(k, 0) for k in ks], float)
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))


def para_df(casos):
    import pandas as pd
    linhas = []
    for c in casos:
        for e, t in c["passos"]:
            linhas.append((c["id"], e, t))
    df = pd.DataFrame(linhas, columns=["case:concept:name", "concept:name", "time:timestamp"])
    df["time:timestamp"] = pd.to_datetime(df["time:timestamp"])
    return df


def conformidade(orig, sim):
    import pm4py
    df_o, df_s = para_df(orig), para_df(sim)
    net, im, fm = pm4py.discover_petri_net_inductive(df_o, noise_threshold=0.2)
    r = {}
    for nome, df in (("original", df_o), ("simulado", df_s)):
        f = pm4py.fitness_token_based_replay(df, net, im, fm)
        p = pm4py.precision_token_based_replay(df, net, im, fm)
        r[nome] = dict(fitness=round(f["log_fitness"], 4),
                       casos_aderentes=round(f["percentage_of_fitting_traces"] / 100, 4),
                       precisao=round(p, 4))
    return r


def nota_qualidade(sim, fitness):
    """Verhulst (2016), como usado por Ferronato: 4 dimensões, cada uma 0-10."""
    ev = [(c["id"], e, t) for c in sim for e, t in c["passos"]]
    completos = sum(1 for cid, e, t in ev if cid and e and t is not None) / len(ev)
    consist = sum(1 for c in sim if all(t1 <= t2 for (_, t1), (_, t2) in zip(c["passos"], c["passos"][1:]))) / len(sim)
    unic = len(set(ev)) / len(ev)
    d = dict(acuracia=10 * fitness, completude=10 * completos, consistencia=10 * consist, unicidade=10 * unic)
    d = {k: round(v, 2) for k, v in d.items()}
    d["nota"] = round(float(np.mean(list(d.values()))), 2)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--limiar", type=float, default=0.75)
    a = ap.parse_args()
    from scipy.stats import ks_2samp

    orig, t_o, _, _ = ler_base(OCEL_PADRAO, PERFIL_PADRAO)
    sim, t_s, _, _ = ler_base(os.path.join(a.dir, "ocel-simulado.json"), PERFIL_PADRAO)
    R_o, R_s = resumo_log(orig, t_o), resumo_log(sim, t_s)
    q = lambda x, p: round(float(np.percentile(x, p)), 1) if len(x) else None  # noqa: E731
    ks = ks_2samp(R_o["lead"], R_s["lead"])
    etapas = sorted(set(R_o["perm"]) | set(R_s["perm"]))
    conf = conformidade(orig, sim)
    var_o = set(R_o["variantes"])
    out = dict(
        volume=dict(casos=[R_o["n"], R_s["n"]], eventos_por_etapa=[R_o["eventos"], R_s["eventos"]],
                    intervalo_chegada_h=[round(R_o["inter_h"], 2), round(R_s["inter_h"], 2)],
                    dist_dia_semana_TVD=round(0.5 * float(np.abs(R_o["dia"] - R_s["dia"]).sum()), 3)),
        lead_time_dias=dict(mediana=[q(R_o["lead"], 50), q(R_s["lead"], 50)],
                            p80=[q(R_o["lead"], 80), q(R_s["lead"], 80)],
                            km_p50=[R_o["km"]["p50"], R_s["km"]["p50"]],
                            km_p80=[R_o["km"]["p80"], R_s["km"]["p80"]],
                            passos_por_caso=[round(R_o["passos_por_caso"], 2), round(R_s["passos_por_caso"], 2)],
                            frac_concluida=[round(R_o["frac_concl"], 3), round(R_s["frac_concl"], 3)],
                            ks_estatistica=round(float(ks.statistic), 3), ks_p=float(ks.pvalue)),
        permanencia_h={e: dict(media=[round(float(np.mean(R_o["perm"].get(e) or [np.nan])), 1),
                                      round(float(np.mean(R_s["perm"].get(e) or [np.nan])), 1)],
                               mediana=[q(R_o["perm"].get(e, []), 50), q(R_s["perm"].get(e, []), 50)])
                       for e in etapas},
        wip_medio={e: [round(R_o["wip"].get(e, 0), 1), round(R_s["wip"].get(e, 0), 1)] for e in etapas},
        dfg_cosseno=round(cosseno(R_o["dfg"], R_s["dfg"]), 4),
        variantes=dict(n=[len(R_o["variantes"]), len(R_s["variantes"])],
                       frac_casos_sim_com_variante_real=round(
                           sum(n for v, n in R_s["variantes"].items() if v in var_o) / R_s["n"], 3)),
        conformidade=conf,
    )
    out["qualidade_verhulst"] = nota_qualidade(sim, conf["simulado"]["fitness"])
    out["aceite"] = dict(limiar_fitness=a.limiar, aceito=conf["simulado"]["fitness"] >= a.limiar)
    json.dump(out, open(os.path.join(a.dir, "validacao.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
