"""Roda H1–H4 (configurações padrão) em logs que não são a base 1.

  python scripts/run_external_logs.py ocel PASTA --out SAIDA [--end-date D] [--only nome ...]
  python scripts/run_external_logs.py helpdesk --out SAIDA
  python scripts/run_external_logs.py bpi2014 --end-date 2014-03-01 --cal-days 90 --val-days 60 --out SAIDA

`ocel`: cada OCEL 2.0 da pasta (perfil jira). Os demais leem o arquivo da 4TU
e mapeiam as atividades para os estágios do protótipo; o recurso (pessoa) não é lido.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ezekiel import manifest  # noqa: E402
from ezekiel.data import eventlog
from ezekiel.data.eventlog import JIRA_PROFILE, EventLog, LogProfile, to_days  # noqa: E402
from ezekiel.experiments.hypotheses import ExperimentSettings, run_dataset, to_jsonable  # noqa: E402
from ezekiel.pipeline import load_eventlog  # noqa: E402
from ezekiel.simulation.engine import Simulator  # noqa: E402

BASES = ROOT / "ocels" / "bases_novas"

# atividade → (estágio, status equivalente; "Open" e "Blocked" são fila)
HELPDESK = {
    "Insert ticket": ("Backlog", "Open"), "Assign seriousness": ("Backlog", "Open"),
    "Take in charge ticket": ("Development", "In Progress"), "Schedule intervention": ("Development", "In Progress"),
    "Wait": ("Development", "Blocked"),
    "Require upgrade": ("Code Review", "In Review"), "Create SW anomaly": ("Code Review", "In Review"),
    "Resolve SW anomaly": ("Development", "In Progress"),
    # "Closed" vem 30 dias depois de "Resolve ticket" (automático): a conclusão é a resolução
    "Resolve ticket": ("Deploy", "Resolved"), "Closed": ("Deploy", "Closed"), "RESOLVED": ("Deploy", "Resolved"),
    "VERIFIED": ("Deploy", "Closed"), "INVALID": ("Deploy", "Closed"), "DUPLICATE": ("Deploy", "Closed"),
}


def helpdesk() -> tuple[EventLog, Path]:
    p = BASES / "4tu" / "helpdesk" / "finale.csv"
    d = pd.read_csv(p, usecols=["Case ID", "Activity", "Complete Timestamp"])
    m = d["Activity"].map(HELPDESK)
    df = pd.DataFrame({"item": d["Case ID"], "stage": m.str[0], "column": m.str[1],
                       "t": to_days(pd.to_datetime(d["Complete Timestamp"], utc=True))})
    log = EventLog.from_transitions(df)
    log.profile = LogProfile("helpdesk")
    return log, p


def bpi2014() -> tuple[EventLog, Path]:
    """Incidentes do Rabobank. Estágio: antes da primeira designação, primeira
    equipe, ou equipe seguinte (depois que Assignment Group muda). Espera por
    fornecedor conta como fila."""
    p = BASES / "4tu" / "bpi2014" / "Detail_Incident_Activity.csv"
    d = pd.read_csv(p, sep=";", usecols=["Incident ID", "DateStamp", "IncidentActivity_Number", "IncidentActivity_Type", "Assignment Group"])
    d.columns = ["item", "ts", "num", "act", "team"]
    d["t"] = to_days(pd.to_datetime(d["ts"], format="%d-%m-%Y %H:%M:%S", utc=True))
    d = d.sort_values(["item", "t", "num"], kind="stable")
    rows = []
    for item, g in d.groupby("item", sort=False):
        first, stage, done = None, None, False
        for t, act, team in zip(g["t"], g["act"], g["team"]):
            if act in ("Closed", "Resolved"):
                if not done and stage:
                    rows.append((item, "Deploy", "Resolved", t))
                done = True
                continue
            if done and act != "Reopen":      # registros administrativos depois do fechamento
                continue
            if act == "Reopen":
                done, first, stage = False, None, None
            if stage is None:
                stage = "Backlog"
                rows.append((item, stage, "Open", t))
            if act in ("Assignment", "Reassignment"):
                first = first or team
                stage = "Development" if stage in ("Backlog", "Development") and team == first else "Code Review"
                rows.append((item, stage, "In Progress", t))
            elif act in ("Pending vendor", "External Vendor Assignment") and stage != "Backlog":
                rows.append((item, stage, "Blocked", t))
            elif act in ("Operator Update", "Status Change", "External update", "Communication with vendor") and stage != "Backlog":
                rows.append((item, stage, "In Progress", t))
    log = EventLog.from_transitions(pd.DataFrame(rows, columns=["item", "stage", "column", "t"]))
    log.profile = LogProfile("bpi2014")
    return log, p


PR_REPOS = {"apache-hbase": ["hbase"], "apache-ignite": ["ignite", "ignite-3"], "apache-kafka": ["kafka"]}


def with_prs(log: EventLog, name: str, hold: bool = False) -> tuple[EventLog, dict]:
    """Sobrepõe o ciclo dos PRs do GitHub ao log do Jira.

    Code Review passa a ser a união do que o Jira registra com os intervalos
    [abertura, merge ou fechamento] dos PRs que citam o item no título. Só vale
    enquanto o item está aberto no Jira: a conclusão continua sendo a do Jira, e
    PR aberto depois da conclusão (backport) não reabre o item. Encerrado o PR,
    o item volta ao estágio que o Jira registra naquele instante.

    `hold`: se, depois do fim do PR, o próximo registro do Jira é a conclusão, o
    item fica em Code Review até lá (integração) em vez de voltar ao estágio
    anterior por minutos. Variante definida DEPOIS de ver os resultados da primeira.
    """
    d = BASES / "github_prs"
    prs: dict[str, list] = {}
    for r in PR_REPOS[name]:
        for p in json.loads((d / f"{r}_prs_hist.json").read_text())["prs"] + json.loads((d / f"{r}_prs.json").read_text())["prs"]:
            for k in p["keys"]:
                prs.setdefault(k, []).append((p["created"], p["merged"] or p["closed"]))
    iv = pd.DataFrame([(k, a, b) for k, v in prs.items() for a, b in v], columns=["key", "a", "b"])
    for c in "ab":
        iv[c] = to_days(pd.to_datetime(iv[c], utc=True))
    iv["b"] = iv["b"].fillna(float("inf"))
    by_key = {k: list(zip(g["a"], g["b"])) for k, g in iv.groupby("key")}

    tr = log.ocel.workitem_transitions()
    col = tr["column"].fillna("").astype(str)
    stage = col.map(eventlog.COLUMN_TO_STAGE).where(~col.isin(log.profile.completion_statuses), "Deploy")
    df = pd.DataFrame({"item": tr["item"], "stage": stage, "column": col, "t": to_days(pd.to_datetime(tr["time"], utc=True))})
    df = df[df["stage"].isin(eventlog.ALL_STAGES)].dropna(subset=["t"]).sort_values(["item", "t"], kind="mergesort")
    keys = log.ocel.item_attribute("key")
    t_end, rows, touched = log.t_max, [], 0
    for item, g in df.groupby("item", sort=False):
        base = list(zip(g["t"], g["stage"], g["column"]))
        ivs = by_key.get(keys.get(item), [])
        if not ivs:
            rows += [(item, *x) for x in base]
            continue
        cuts = sorted({t for t, _, _ in base} | {x for i in ivs for x in i if base[0][0] < x <= t_end})
        i, used = -1, False
        for t in cuts:
            while i + 1 < len(base) and base[i + 1][0] <= t:
                i += 1
                if base[i][1] == "Deploy":      # não perder uma conclusão seguida de reabertura no mesmo instante
                    rows.append((item, *base[i]))
            _, st, c = base[i]
            closing = (hold and i + 1 < len(base) and base[i + 1][1] == "Deploy"
                       and any(base[i][0] <= b <= t for _, b in ivs))
            if st != "Deploy" and (closing or any(a <= t < b for a, b in ivs)):
                used = used or st != "Code Review"
                st, c = "Code Review", "Patch Available"
            rows.append((item, t, st, c))
        touched += used
    new = EventLog.from_transitions(pd.DataFrame(rows, columns=["item", "t", "stage", "column"]))
    new.profile, new.ocel = log.profile, log.ocel
    new.cases["item_type"] = new.cases["item"].map(log.ocel.item_attribute("workItemType"))
    a, b = log.cases.dropna(subset=["end"]), new.cases.dropna(subset=["end"])
    info = {"itens": int(df["item"].nunique()), "itens_com_revisao_acrescentada": touched,
            "conclusoes_jira": len(a), "conclusoes_com_pr": len(b),
            "mesmas_conclusoes": sorted(zip(a["item"], a["end"])) == sorted(zip(b["item"], b["end"]))}
    return new, info


LOADERS = {"helpdesk": helpdesk, "bpi2014": bpi2014}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["ocel", *LOADERS])
    ap.add_argument("src", nargs="?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--end-date")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--org")
    ap.add_argument("--prs", action="store_true", help="Code Review a partir dos PRs do GitHub (base 6)")
    ap.add_argument("--hold", action="store_true", help="com --prs: ver with_prs(hold=True)")
    ap.add_argument("--profile", help="JSON com status extras da fonte (config/perfil_*.json)")
    ap.add_argument("--cal-days", type=float, default=365.0)
    ap.add_argument("--val-days", type=float, default=180.0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    spec = importlib.util.spec_from_file_location("rh", ROOT / "scripts" / "run_hypotheses.py")
    rh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rh)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    org = a.org or ("por_papel" if a.kind == "ocel" else a.kind)
    s = ExperimentSettings(end_date=a.end_date, organization=org, cal_days=a.cal_days, val_days=a.val_days)
    profile: LogProfile | str = "jira"
    if a.profile:
        st = json.loads(Path(a.profile).read_text(encoding="utf-8"))["statuses"]
        profile = LogProfile("jira+" + Path(a.profile).stem, completion_statuses=JIRA_PROFILE.completion_statuses,
                             column_overrides={k: v[0] for k, v in st.items()})
        # as filas extras valem só neste processo (from_transitions lê o nome do módulo)
        eventlog.WAITING_COLUMNS = eventlog.WAITING_COLUMNS | {k for k, v in st.items() if v[1]}
    if a.kind == "ocel":
        paths = [p for p in sorted(Path(a.src).glob("*.json"))
                 if not p.name.endswith(".meta.json") and (not a.only or p.stem in a.only)]
        jobs = [(p.stem, lambda p=p: (load_eventlog(ocel_path=p, profile=profile)[0], p)) for p in paths]
    else:
        jobs = [(a.kind, LOADERS[a.kind])]
    used, results = [], []
    with Simulator() as sim:
        for name, load in jobs:
            t0 = time.time()
            try:
                log, p = load()
                if a.prs:
                    log, info = with_prs(log, name, a.hold)
                    print(name, json.dumps(info, ensure_ascii=False), flush=True)
                res = to_jsonable(run_dataset(log, name, s, sim))
            except Exception as exc:  # noqa: BLE001
                logging.exception(name)
                print(f"[ERRO] {name}: {exc!r}", flush=True)
                continue
            used.append(p)
            results.append(res)
            (out / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            e = res.get("experiments", {})
            print(f"[OK] {name} ({time.time() - t0:.0f}s) H1={res['H1']['status']} experimentos={e.get('status')}", flush=True)
    if results:
        manifest.write(out / f"manifest_{time.strftime('%Y%m%dT%H%M%S')}.json", s, used, {"datasets": [r["label"] for r in results]})
        sm = to_jsonable(rh.aggregate(results))
        (out / "summary.json").write_text(json.dumps(sm, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in results:
        f = (r["H1"].get("folds") or [{}])[0]
        m, o, b = f.get("metrics", {}), f.get("observed", {}), f.get("simulated", {})
        print("==", r["label"], f.get("validation"), r["H1"]["status"], "falhas:", [k for k, v in f.get("checks", {}).items() if not v],
              "| estendidas:", [k for k, v in f.get("checks_extended", {}).items() if not v])
        if m:
            print("   erros", {k: round(v, 3) for k, v in m.items() if isinstance(v, float)})
            print("   obs", {k: round(float(v), 2) for k, v in o.items()}, "\n   sim", {k: round(float(v), 2) for k, v in b.items()})
        d = sm["by_dataset"].get(r["label"])
        if d:
            print("   a*", d["active_constraint"], d["constraint_stability"], "H2", d["H2"], "H3", d["H3"], "gap", d["H4_empirical"]["gap"])


if __name__ == "__main__":
    main()
