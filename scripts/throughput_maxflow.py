"""Vazão máxima por fluxo máximo / corte mínimo e por equações de tráfego
(ezekiel/mining/maxflow.py) para as rodadas já executadas: usa o
diagnóstico de calibração salvo (1ª dobra de H1) — não re-simula.

Compara, por base:
  * limites de vazão (fluxo máximo, equações de tráfego) × vazão observada
    e simulada na validação;
  * estágio-gargalo (corte mínimo, equações de tráfego) e o agente que o
    controla × restrição ativa a* identificada pelos indicadores (ToC);
  * carga do gargalo ρ = λ·v/μ (ρ < 1: sem fila por capacidade).

Uso: python scripts/throughput_maxflow.py [diretórios de resultados ...]
Saída: output/vazao_fluxo_maximo/resultados.csv e .json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ezekiel.data import eventlog  # noqa: E402
from ezekiel.data.eventlog import JIRA_PROFILE, LogProfile  # noqa: E402
from ezekiel.mining.maxflow import capacity_from_model, throughput_bounds  # noqa: E402
from ezekiel.pipeline import load_eventlog  # noqa: E402
from ezekiel.simulation.calibration import CalibrationSettings, build_model  # noqa: E402


def source_of(label: str):
    """(OCEL, perfil) da rodada; None = sem fonte reconstruível (usa a aproximação)."""
    kind, name = label.split("/")[0], label.split("/")[-1]
    if kind == "publicjira":
        return ROOT / "ocels" / "ocel2" / f"{name}.json", "jira"
    if kind in ("apache", "zk_cruzado"):
        return ROOT / "ocels" / "ocel2_apache" / f"{name}.json", "jira"
    if kind == "tawos":
        st = json.loads((ROOT / "config" / "perfil_tawos.json").read_text(encoding="utf-8"))["statuses"]
        eventlog.WAITING_COLUMNS = eventlog.WAITING_COLUMNS | {k for k, v in st.items() if v[1]}
        prof = LogProfile("jira+perfil_tawos", completion_statuses=JIRA_PROFILE.completion_statuses,
                          column_overrides={k: v[0] for k, v in st.items()})
        return ROOT / "ocels" / "ocel2_tawos" / f"{name}.json", prof
    return None


def exact_capacity(label: str, diag: dict):
    """Reconstrói o modelo da janela de calibração (sem re-simular) com os
    servidores e escalas finais salvos e integra a curva KM até o corte."""
    src = source_of(label)
    if src is None or not src[0].exists():
        return None
    log, _ = load_eventlog(ocel_path=src[0], profile=src[1])
    a, b = diag["window"]
    model, _ = build_model(log, a, b, CalibrationSettings(scale_iterations=0), None)
    for st in model.stages:
        if st.name in diag["servers"]:
            st.servers = diag["servers"][st.name]
        st.service_scale = diag.get("service_scale", {}).get(st.name, 1.0)
    return capacity_from_model(model)

DEFAULT = ["output/rodadas_capacidade/publicjira/por_papel", "output/rodadas_capacidade/apache",
           "output/rodadas_capacidade/apache_pr/pr", "output/rodadas_capacidade/tawos",
           "output/rodadas_capacidade/bpi2014", "output/rodadas_capacidade/helpdesk"]
OUT = ROOT / "output" / "vazao_fluxo_maximo"


def owner(e: dict, stage: str | None) -> str | None:
    for a in e.get("agent_documentation", []):
        if stage in a.get("stages", []):
            return a["agent"]
    return None


def main() -> None:
    dirs = sys.argv[1:] or DEFAULT
    rows, full = [], {}
    for d in dirs:
        for f in sorted((ROOT / d).rglob("*.json")):
            if f.name.startswith(("summary", "manifest", "granularidades", "h4_")):
                continue
            r = json.loads(f.read_text())
            folds = r.get("H1", {}).get("folds") or []
            if not folds or "calibration_diagnostics" not in folds[0]:
                continue
            fo = folds[0]
            diag = fo["calibration_diagnostics"]
            label = f"{f.parent.relative_to(ROOT / 'output' / 'rodadas_capacidade')}/{f.stem}"
            try:
                mu = exact_capacity(label, diag)
                b = throughput_bounds(diag, mu=mu)
            except Exception as exc:  # noqa: BLE001
                print(f"[ERRO] {f}: {exc!r}")
                continue
            e = r.get("experiments", {})
            a_star = (e.get("constraint") or {}).get("active_constraint")
            tb = b["traffic_bottleneck"]
            cut = b["min_cut_stages"]
            th_obs = (fo.get("observed") or {}).get("throughput_week")
            th_sim = (fo.get("simulated") or {}).get("throughput_week")
            rows.append({
                "base": label,
                "agentes": len(e.get("agents", []) or []),
                "capacidade": "KM exata" if mu is not None else "aprox. (média)",
                "a*": a_star,
                "gargalo_trafego": tb,
                "agente_gargalo": owner(e, tb),
                "concorda_a*": (owner(e, tb) == a_star) if a_star and tb else None,
                "corte_minimo": "+".join(cut),
                "TH_obs_sem": th_obs,
                "TH_sim_sem": th_sim,
                "chegadas_sem": b["arrivals_per_week"],
                "limite_trafego_sem": b["traffic_bound_per_week"],
                "limite_fluxo_max_sem": b["maxflow_per_week"],
                "TH_obs/limite": (th_obs / b["traffic_bound_per_week"]
                                  if th_obs and math.isfinite(b["traffic_bound_per_week"]) else None),
                "carga_gargalo": b["bottleneck_load"],
            })
            full[label] = {**b, "a_star": a_star, "agents": e.get("agents")}
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "resultados.csv", index=False)
    (OUT / "resultados.json").write_text(json.dumps(full, ensure_ascii=False, indent=1, default=str),
                                         encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
