"""P80 ingênuo × P80 com censura por política de puxada uniforme (drivers do MongoDB).

Uso: python scripts/politicas_uniformes.py [processos]. Saída em
output/desfecho_km/politicas_uniformes/resultado.json.

Refaz, com saída salva e réplicas pela regra do estudo-piloto, o teste rápido de
13/12/2026 (6 réplicas, sem arquivo) usado na Tabela tab:res_censura da tese.
Não altera o código oficial: só usa as funções do pipeline.

Montagem igual à das rodadas de estresse (cenarios_orientador): perfil
jira_equipes, janelas padrão (365 + 180 dias), custo de atraso (base 2),
entregas conjuntas, organização por_equipe_puxada, demanda 1,0×.
Cada configuração põe TODAS as equipes na mesma política, sem limite de WIP.

Réplicas: piloto de 10 (sementes 10000…), R = menor número com meia largura do
IC 95% da diferença pareada do P80 com censura (política − FIFO) ≤ 2,5% do P80
com censura médio de FIFO, teto 100 (mesma regra de hypotheses.py).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "scripts")]

POLITICAS = ["FIFO", "cost-of-delay", "urgency", "delivery"]
METRICAS = ["lt_p80", "lt_p80_km", "lt_p50", "lt_p50_km", "joint_completions",
            "joint_p80", "completions", "th_week", "cod_rate"]


def principal():
    from run_hypotheses import ocel_path_for
    from ezekiel.pipeline import load_eventlog
    from ezekiel.experiments.hypotheses import ExperimentSettings, _end_time
    from ezekiel.evaluation import stats as st
    from ezekiel.simulation.calibration import build_model, at_state
    from ezekiel.simulation.engine import Simulator
    from ezekiel.dcop.organization import Organization

    saida = RAIZ / "output" / "desfecho_km" / "politicas_uniformes"
    saida.mkdir(parents=True, exist_ok=True)
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    t0 = time.time()
    log, _ = load_eventlog(ocel_path=ocel_path_for("mongodb-drivers"), profile="jira_equipes")
    s = ExperimentSettings()
    s.calibration.joint_deliveries = True
    s.calibration.cost_of_delay = True
    s.calibration.cod_base = 2.0
    t_end = _end_time(log, s)
    split = t_end - s.val_days
    with Simulator(jobs) as sim:
        model, _diag = build_model(log, split - s.cal_days, split, s.calibration, sim)
        vm = at_state(model, log, split, s.val_days)
        org = Organization.load("por_equipe_puxada").bind(vm)

        def valor(a, p):
            return (None, p) if len(org.baseline_value(a)) == 2 else (None, p, 1.0)

        modelos = [vm.with_assignment(org.expand({a: valor(a, p) for a in org.agents}))
                   for p in POLITICAS]
        print(f"modelo pronto em {time.time() - t0:.0f} s; piloto", flush=True)
        seeds = [s.eval_seed_base + r for r in range(s.pilot_reps)]
        res = sim.run_many(modelos, seeds)
        km = {p: np.array([r.metrics()["lt_p80_km"] for r in rr], float) for p, rr in zip(POLITICAS, res)}
        h_t = s.precision_rel * abs(float(np.nanmean(km["FIFO"])))
        plano = {}
        for p in POLITICAS[1:]:
            d = km[p] - km["FIFO"]
            plano[p] = {"sd_diff": float(np.nanstd(d, ddof=1)), "h_target": h_t,
                        "required": st.required_replications(d, h_t, s.alpha, s.reps_max)}
        R = min(max([s.pilot_reps] + [v["required"] for v in plano.values()]), s.reps_max)
        print(f"plano {json.dumps(plano)} → R = {R}", flush=True)
        if R > s.pilot_reps:
            extra = sim.run_many(modelos, [s.eval_seed_base + r for r in range(s.pilot_reps, R)])
            res = [a + b for a, b in zip(res, extra)]

    por_rep = {p: {m: [float(r.metrics().get(m, np.nan)) for r in rr] for m in METRICAS}
               for p, rr in zip(POLITICAS, res)}
    resumo = {p: {m: float(np.nanmean(v)) for m, v in mm.items()} for p, mm in por_rep.items()}
    comparacoes = {}
    for p in POLITICAS[1:]:
        comparacoes[p] = {}
        for m in ("lt_p80", "lt_p80_km", "joint_completions"):
            a = np.array(por_rep["FIFO"][m]); b = np.array(por_rep[p][m]); ok = ~(np.isnan(a) | np.isnan(b))
            t = stats.ttest_rel(b[ok], a[ok])
            comparacoes[p][m] = {"n": int(ok.sum()), "delta_pct_vs_FIFO": float((b[ok] - a[ok]).mean() / a[ok].mean() * 100),
                                 "p_value_t_pareado": float(t.pvalue)}
    ordem = {m: sorted(POLITICAS, key=lambda p: resumo[p][m]) for m in ("lt_p80", "lt_p80_km")}
    out = {"descricao": __doc__, "data": time.strftime("%Y-%m-%d %H:%M"), "base": "mongodb-drivers",
           "organizacao": "por_equipe_puxada", "demanda": 1.0,
           "janelas": {"cal_days": s.cal_days, "val_days": s.val_days, "split": split, "t_end": t_end},
           "replicacao": {"pilot_reps": s.pilot_reps, "precision_rel": s.precision_rel, "reps_max": s.reps_max,
                          "plano": plano, "reps": R, "capped": R == s.reps_max, "seed_base": s.eval_seed_base},
           "resumo": resumo, "comparacoes_vs_FIFO": comparacoes, "ordem_crescente": ordem,
           "por_replica": por_rep, "tempo_s": time.time() - t0}
    (saida / "resultado.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"reps": R, "resumo": {p: {k: round(v[k], 1) for k in ("lt_p80", "lt_p80_km", "lt_p50_km", "joint_completions", "cod_rate")} for p, v in resumo.items()},
                      "ordem": ordem}, ensure_ascii=False, indent=1), flush=True)
    print(f"[OK] {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    principal()
