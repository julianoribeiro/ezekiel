"""Liga os itens do Jira (base 2) aos PRs do GitHub pela chave no título e
compara o tempo do PR com a permanência em Code Review no log do Jira.

Uso: python scripts/analyze_github_prs.py --out output/bases_novas/github_prs/analise.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ezekiel.data.eventlog import to_days  # noqa: E402
from ezekiel.pipeline import load_eventlog  # noqa: E402

PRS = ROOT / "ocels" / "bases_novas" / "github_prs"
PROJ = {"hbase": ["hbase"], "ignite": ["ignite", "ignite-3"], "kafka": ["kafka"], "cassandra": ["cassandra"]}


def days(v):
    return to_days(pd.to_datetime(pd.Series(v, dtype=object), utc=True))


def q(x, ps=(.5, .8, .9)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), **{f"p{int(p * 100)}": float(np.quantile(x, p)) for p in ps}} if len(x) else {"n": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for proj, repos in PROJ.items():
        rows, com = [], []
        for r in repos:
            d = json.loads((PRS / f"{r}_prs.json").read_text())
            rows += [{"repo": r, "pr": p["number"], "key": k, "n_keys": len(p["keys"]), "created": p["created"],
                      "closed": p["closed"], "merged": p["merged"], "author": p["author"]["p"]}
                     for p in d["prs"] for k in p["keys"]]
            f = PRS / f"{r}_review_comments.json"
            if f.exists():
                com += [{"repo": r, "pr": c["pr"], "t": c["created"], "by": c["by"]["p"], "bot": c["by"]["bot"]}
                        for c in json.loads(f.read_text())]
        v0, v1 = (float(x) for x in days(d["window"]))
        since = float(days([d["since"]])[0])
        pr = pd.DataFrame(rows)
        for c in ("created", "closed", "merged"):
            pr[c] = days(pr[c].tolist())
        log, _ = load_eventlog(ocel_path=ROOT / "ocels" / "ocel2_apache" / f"apache-{proj}.json", profile="jira")
        keys = log.ocel.item_attribute("key")
        cs = log.completed_in(v0, v1).copy()
        cs["key"] = cs["item"].map(keys)
        # último episódio por item; PRs cujo ciclo toca o episódio
        cs = cs.sort_values("end").drop_duplicates("key", keep="last")
        linked = cs[cs["key"].isin(set(pr["key"]))]
        m = pr.merge(cs[["key", "case", "start", "end"]], on="key")
        done = m[m["merged"].notna()] if m["merged"].notna().mean() > .2 else m[m["closed"].notna()]
        done = done.assign(fim=done["merged"].fillna(done["closed"]))
        g = done.groupby("case").agg(pr_open=("created", "min"), pr_end=("fim", "max"), start=("start", "first"),
                                     end=("end", "first"), n=("pr", "nunique"))
        lead = g["end"] - g["start"]
        pr_time = g["pr_end"] - g["pr_open"]
        before = (g["pr_open"] - g["start"]).clip(lower=0)
        cr = log.visits[log.visits["stage"] == "Code Review"]
        crv = cr.groupby("case").agg(cr_in=("enter", "min"), cr_time=("exit", lambda s: np.nan))
        crv["cr_time"] = (cr["exit"] - cr["enter"]).groupby(cr["case"]).sum(min_count=1)
        j = g.join(crv, how="left")
        ok = j["cr_in"].notna()
        res = {
            "window": d["window"], "concluidos_no_jira": int(len(cs)), "com_pr_no_titulo": int(len(linked)),
            "taxa_ligacao": float(len(linked) / len(cs)),
            "concluidos_com_episodio_iniciado_apos_coleta": float((linked["start"] >= since).mean()),
            "itens_com_pr_encerrado": int(len(g)), "itens_com_mais_de_um_pr": float((g["n"] > 1).mean()),
            "lead_time_jira_d": q(lead), "tempo_de_pr_d": q(pr_time), "antes_do_pr_d": q(before),
            "fracao_do_lead_time_antes_do_pr_mediana": float((before / lead.clip(lower=1e-6)).clip(0, 1).median()),
            "jira_resolvido_menos_fim_do_pr_d": q(g["end"] - g["pr_end"], (.1, .5, .9)),
            "passaram_por_code_review_no_jira": float(ok.mean()),
            "permanencia_code_review_jira_d": q(j.loc[ok, "cr_time"]),
            "tempo_de_pr_dos_que_passaram_por_cr_d": q((j["pr_end"] - j["pr_open"])[ok]),
            "entrada_cr_menos_abertura_pr_d": q((j["cr_in"] - j["pr_open"])[ok], (.1, .5, .9)),
            "spearman_cr_x_pr": float(j.loc[ok, "cr_time"].corr((j["pr_end"] - j["pr_open"])[ok], method="spearman")) if ok.sum() > 10 else None,
        }
        # Vazão diária de merges e PRs abertos ao mesmo tempo (carga de revisão)
        grid = np.arange(v0, v1, 1.0)
        e = pr.drop_duplicates(["repo", "pr"])
        enc = e["closed"].fillna(np.inf).to_numpy()
        res["prs_abertos_simultaneos_media"] = float(np.mean([((e["created"].to_numpy() <= t) & (enc > t)).sum() for t in grid]))
        if com:
            c = pd.DataFrame(com)
            c["t"] = days(c["t"].tolist())
            c = c[~c["bot"]].merge(done[["repo", "pr", "case", "created", "fim", "author"]].drop_duplicates(["repo", "pr"]), on=["repo", "pr"])
            c = c[(c["t"] >= c["created"]) & (c["t"] <= c["fim"])]
            # o pseudônimo é o mesmo nos dois arquivos só se coletados na mesma execução
            rev = c[c["by"] != c["author"]]
            first = rev.groupby(["repo", "pr"])["t"].min()
            base = done.drop_duplicates(["repo", "pr"]).set_index(["repo", "pr"])
            b = base.loc[first.index]
            actd = rev.assign(dia=np.floor(rev["t"])).groupby(["repo", "pr"])["dia"].nunique()
            dur = (b["fim"] - b["created"])
            res["revisao"] = {
                "prs_ligados": int(len(base)), "com_comentario_de_revisor": float(len(first) / len(base)),
                "revisores_distintos": int(rev["by"].nunique()),
                "espera_pela_primeira_revisao_d": q(first - b["created"]),
                "duracao_do_pr_d": q(dur),
                "dias_com_atividade_de_revisor": q(actd),
                "dias_ativos_sobre_duracao_mediana": float((actd / dur.clip(lower=1)).clip(upper=1).median()),
            }
        out[proj] = res
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
