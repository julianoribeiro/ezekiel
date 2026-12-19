"""Robustez de H1 à posição da janela e à semente, com e sem os PRs do GitHub.

Desenho fixado antes dos resultados: fim da janela original recuado de 0 a 14
dias (15 janelas) e, na janela original, 15 sementes de avaliação.

Uso: python scripts/window_robustness.py --only apache-hbase apache-ignite --out output/bases_novas/robustez
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from ezekiel.experiments.hypotheses import ExperimentSettings, run_h1, to_jsonable  # noqa: E402
from ezekiel.pipeline import load_eventlog  # noqa: E402
from ezekiel.simulation.engine import Simulator  # noqa: E402
from run_external_logs import with_prs  # noqa: E402

KEYS = ("rel_err_p50", "rel_err_p80", "rel_err_p90", "rel_err_throughput", "rel_err_wip", "wasserstein_norm", "quantile_coverage")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=["jira", "pr"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = ExperimentSettings()
    with Simulator() as sim:
        for name in a.only:
            jira, _ = load_eventlog(ocel_path=ROOT / "ocels" / "ocel2_apache" / f"{name}.json", profile="jira")
            t_end = jira.active_end(base.active_end_quantile)
            for v in a.variants:
                log, info = (jira, {}) if v == "jira" else with_prs(jira, name, hold=v == "pr_hold")
                rows = []
                plan = [("janela", k, replace(base, end_date=jira.date(t_end - k).tz_localize(None).isoformat())) for k in range(15)]
                plan += [("semente", k, replace(base, end_date=plan[0][2].end_date, eval_seed_base=10_000 + 1000 * k)) for k in range(1, 15)]
                for kind, k, s in plan:
                    f = to_jsonable(run_h1(log, s, sim)[0][0])
                    rows.append({"tipo": kind, "k": k, "status": f["status"], "falhas": [c for c, ok in f.get("checks", {}).items() if not ok],
                                 "observed": f.get("observed"), "simulated": f.get("simulated"), **{m: f["metrics"][m] for m in KEYS}})
                (out / f"{name}_{v}.json").write_text(json.dumps({"log": info, "rodadas": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
                if info:
                    print(name, info, flush=True)
                for kind in ("janela", "semente"):
                    r = [x for x in rows if x["tipo"] == kind or x["k"] == 0]
                    falhas = {c: sum(c in x["falhas"] for x in r) for c in sorted({c for x in r for c in x["falhas"]})}
                    print(f"{name} [{v}] {kind}: aprovada {sum(x['status'] == 'aprovada' for x in r)}/{len(r)} falhas {falhas} "
                          + " ".join(f"{m[8:] if m.startswith('rel') else m}={np.median([x[m] for x in r]):.2f}[{min(x[m] for x in r):.2f}-{max(x[m] for x in r):.2f}]" for m in KEYS), flush=True)


if __name__ == "__main__":
    main()
