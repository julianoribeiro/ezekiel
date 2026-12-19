"""Linha de base de filas (banca de qualificação, 13/12/2026): controle
clássico de liberação de trabalho, sem agentes nem coordenação, como
controle de C2 em H2.

Duas famílias de manufatura enxuta / teoria de filas, ambas com uma só
regra para o sistema inteiro:

  CONWIP (Spearman, Woodruff & Hopp, 1990; Hopp & Spearman, Factory
      Physics): o trabalho só entra nos estágios de capacidade finita
      quando há ficha livre; o total em andamento fica constante. Em bases
      multiequipe, um laço CONWIP por equipe.
  DBR, tambor-pulmão-corda (Goldratt; Schragenheim & Ronen, 1990): a
      liberação é amarrada à restrição a*: a corda limita o trabalho entre
      a entrada e a saída dos estágios de a* (o pulmão).

O nível de fichas é fator × capacidade do grupo (soma dos servidores dos
estágios, isto é, a simultaneidade ativa P90 estimada na calibração). Com um
item por servidor, a capacidade aproxima o WIP crítico W0 = r_b·T0 de Hopp &
Spearman; os fatores varrem níveis abaixo e acima dele. A ordem de
liberação é FIFO ou custo de atraso (maior primeiro: WSJF com tamanhos
iguais).

Escolha justa: a variante adotada é a de menor custo f (mesma função, pesos
e linha de base C0 do DCOP), estimada nas sementes de ESTIMAÇÃO, nunca nas de
avaliação, com o mesmo estado inicial. Ou seja: a baseline usa a mesma
informação global que o DCOP, só que com uma regra clássica em vez de
decisões por agente.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from ezekiel.data.eventlog import team_of
from ezekiel.dcop.costs import CostSettings, cost_value
from ezekiel.dcop.organization import BoundOrganization
from ezekiel.simulation.engine import SimModel, Simulator


@dataclass
class QueueBaselineSettings:
    enabled: bool = False
    kinds: tuple[str, ...] = ("CONWIP", "DBR")
    level_factors: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0)
    policies: tuple[str, ...] = ("FIFO", "cost-of-delay")


def variants(org: BoundOrganization, constraint: str, s: QueueBaselineSettings) -> list[dict]:
    model = org.model
    finite = [st.name for st in model.stages if st.servers]   # em ordem de fluxo
    cap = {st.name: st.servers for st in model.stages if st.servers}
    out = []
    for kind in s.kinds:
        if kind == "CONWIP":
            teams = {team_of(x) for x in finite}
            if teams != {None}:
                groups = {x: f"CONWIP {team_of(x)}" for x in finite}
            else:
                groups = {x: "CONWIP" for x in finite}
        elif kind == "DBR":
            last = max(finite.index(x) for x in org.controlled[constraint])
            rope = finite[: last + 1]
            t = team_of(org.controlled[constraint][0])
            if t is not None:                 # multiequipe: corda dentro da equipe da restrição
                rope = [x for x in rope if team_of(x) == t]
            groups = {x: "DBR" for x in rope}
        else:
            raise ValueError(kind)
        base = {}
        for x, g in groups.items():
            base[g] = base.get(g, 0) + cap[x]
        for f in s.level_factors:
            limits = {g: max(1, int(round(f * c))) for g, c in base.items()}
            for pol in s.policies:
                out.append({"kind": kind, "level_factor": f, "policy": pol,
                            "groups": groups, "limits": limits, "capacity_base": base})
    return out


def apply(model: SimModel, v: dict) -> SimModel:
    m = copy.copy(model)
    m.release_groups, m.release_limits, m.release_policy = dict(v["groups"]), dict(v["limits"]), v["policy"]
    return m


def choose(org: BoundOrganization, constraint: str, sim: Simulator, costs: CostSettings,
           baseline: dict, gamma: tuple, s: QueueBaselineSettings) -> dict:
    """Variante de menor custo f nas sementes de estimação."""
    vs = variants(org, constraint, s)
    seeds = [costs.seed_base + r for r in range(costs.reps)]
    res = sim.run_many([apply(org.model, v) for v in vs], seeds)
    table = []
    for v, rr in zip(vs, res):
        ms = [r.metrics() for r in rr]
        m = {k: float(np.nanmean([x[k] for x in ms])) for k in ("wt_mean", "lt_p80", "th_week", "lt_p80_km")}
        jv = [x["joint_p80"] for x in ms if np.isfinite(x.get("joint_p80", np.nan))]
        m["joint_p80"] = float(np.mean(jv)) if jv else float("nan")
        cv = [x["cod_rate"] for x in ms if np.isfinite(x.get("cod_rate", np.nan))]
        m["cod_rate"] = float(np.mean(cv)) if cv else float("nan")
        table.append({**{k: v[k] for k in ("kind", "level_factor", "policy", "limits")}, **m,
                      "cost": cost_value(m, baseline, gamma, costs.joint_weight, costs.cod_weight, costs.p80_key, costs.joint_metric)})
    best = min(range(len(vs)), key=lambda i: table[i]["cost"])
    return {"chosen": vs[best], "chosen_row": table[best], "grid": table,
            "rule": "argmin do custo f (mesmos γ e linha de base C0 do DCOP) nas sementes de estimação"}
