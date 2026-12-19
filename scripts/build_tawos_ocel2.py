"""Converte projetos do TAWOS (Tawosi et al., MSR 2022; DOI 10.5522/04/21308124)
para OCEL 2.0, com a mesma função `build()` das bases 1 e 2.

Lê o dump SQL direto do ZIP, em fluxo, sem MySQL. Pessoas: o dataset só traz
identificadores numéricos; o autor da mudança vira "p-<id>" e nada mais é lido.

Uso:
  python scripts/build_tawos_ocel2.py --zip TAWOS.sql.zip --survey output/bases_novas/tawos_survey.json
  python scripts/build_tawos_ocel2.py --zip TAWOS.sql.zip --projects MDL TIMOB --out-dir ocels/ocel2_tawos
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_jira_ocel2 import _field_ids, build  # noqa: E402
from ezekiel.ocel.loader import COLUMN_TO_STAGE  # noqa: E402

DATASET = "TAWOS v1.1 (Tawosi, Al-Subaihin, Moussa e Sarro, 2022)"
_V = r"(NULL|-?[0-9][0-9.eE+-]*|'(?:[^'\\]++|\\.|'')*+')"
_COLS = {"Change_Log": 10, "Issue": 30, "Project": 9, "Repository": 4, "Sprint": 9}
_ROW = {t: re.compile(r"[ ,]*\(" + ",".join([_V] * n) + r"\)", re.S) for t, n in _COLS.items()}
_UNESC = re.compile(r"\\(.)", re.S)
KEEP = {"status", "Sprint"}


def val(x: str):
    if x == "NULL":
        return None
    return _UNESC.sub(r"\1", x[1:-1]).replace("''", "'") if x[0] == "'" else x


def rows(path: Path):
    """(tabela, valores crus) de cada linha inserida nas tabelas de interesse."""
    z = zipfile.ZipFile(path)
    with io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf-8", errors="replace", newline="\n") as f:
        for line in f:
            if not line.startswith("INSERT INTO `"):
                continue
            t = line[13:line.index("`", 13)]
            if t not in _ROW:
                continue
            pos, rx = line.index("VALUES") + 6, _ROW[t]
            while m := rx.match(line, pos):
                yield t, m.groups()
                pos = m.end()
            if line[pos:].strip() != ";":
                raise ValueError(f"linha de {t} não lida por inteiro (posição {pos}): {line[pos:pos + 120]!r}")


def load(path: Path):
    proj, repo, sprint, issues, log = {}, {}, {}, {}, defaultdict(list)
    for t, r in rows(path):
        if t == "Change_Log":
            fld = val(r[1])
            fld = "status" if fld and fld.lower() == "status" else fld
            if fld in KEEP:
                log[r[9]].append((val(r[7]), fld, val(r[2]), val(r[3]), val(r[4]), val(r[5]), r[8]))
        elif t == "Issue":
            issues[r[0]] = {"key": val(r[2]), "type": val(r[8]), "priority": val(r[9]), "status": val(r[10]),
                            "created": val(r[12]), "resolved": val(r[14]), "sp": val(r[16]), "project": r[28], "sprint": r[29]}
        elif t == "Project":
            proj[r[0]] = {"key": val(r[1]), "name": val(r[2]), "repo": r[8]}
        elif t == "Repository":
            repo[r[0]] = val(r[1])
        else:
            sprint[r[0]] = {"id": r[0], "name": val(r[2]), "state": val(r[3]), "startDate": iso(val(r[4])),
                            "endDate": iso(val(r[5])), "completeDate": iso(val(r[7]))}
    for p in proj.values():
        p["repo"] = repo.get(p["repo"])
    return proj, sprint, issues, log


def iso(ts):
    return ts.replace(" ", "T") + "Z" if ts else None


def survey(proj, issues, log) -> dict:
    out = {}
    by = defaultdict(list)
    for i, d in issues.items():
        by[d["project"]].append(i)
    for pid, p in proj.items():
        to, unm, done, last = Counter(), Counter(), Counter(), ""
        for i in by[pid]:
            for ts, fld, _, _, a, b, _ in log.get(i, []):
                if fld != "status":
                    continue
                to[b] += 1
                last = max(last, ts or "")
                for s in {a, b}:
                    if s and s not in COLUMN_TO_STAGE:
                        unm[s] += 1
                if b in ("Resolved", "Closed", "Done"):
                    done[(b, ts[:4])] += 1
        st = Counter()
        for s, c in to.items():
            st[COLUMN_TO_STAGE.get(s, "SEM MAPA")] += c
        out[p["key"]] = {"repo": p["repo"], "issues": len(by[pid]), "com_story_points": sum(issues[i]["sp"] is not None for i in by[pid]),
                         "status_changes": sum(to.values()), "last": last, "stages": dict(st), "unmapped": dict(unm.most_common()),
                         "resolvidos_desde_2019": max((sum(c for (s, y), c in done.items() if s == k and y >= "2019") for k in ("Resolved", "Closed", "Done")))}
    return out


def convert(proj, sprint, issues, log, keys, out_dir: Path) -> None:
    sf = _field_ids("Apache")[0][0]      # campo em que build() espera os sprints
    out_dir.mkdir(parents=True, exist_ok=True)
    for pid, p in proj.items():
        if p["key"] not in keys:
            continue
        docs = []
        for i, d in issues.items():
            if d["project"] != pid:
                continue
            hs = [{"created": iso(ts), "author": {"name": None if a == "NULL" else f"p-{a}"},
                   "items": [{"field": fld, "from": fv, "to": tv, "fromString": fs, "toString": ts_}]}
                  for ts, fld, fv, tv, fs, ts_, a in sorted(log.get(i, []), key=lambda x: x[0] or "") if ts]
            f = {"issuetype": {"name": d["type"]}, "priority": {"name": d["priority"]}, "status": {"name": d["status"]},
                 "created": iso(d["created"]), "project": {"key": p["key"]}}
            if d["sprint"] in sprint:
                f[sf] = [sprint[d["sprint"]]]
            docs.append({"id": i, "key": d["key"], "fields": f, "changelog": {"histories": hs}})
        ocel, meta = build(docs, "Apache")
        meta["source"] = {"dataset": DATASET, "doi": "10.5522/04/21308124", "repository": p["repo"], "project": p["key"]}
        n = out_dir / f"tawos-{p['key'].lower()}.json"
        n.write_text(json.dumps(ocel, ensure_ascii=False), encoding="utf-8")
        n.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{p['key']}: {len(docs)} itens, {len(ocel['events'])} eventos", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--survey")
    ap.add_argument("--projects", nargs="*")
    ap.add_argument("--out-dir", default=str(ROOT / "ocels" / "ocel2_tawos"))
    a = ap.parse_args()
    proj, sprint, issues, log = load(Path(a.zip))
    print(f"{len(proj)} projetos, {len(issues)} itens", flush=True)
    if a.survey:
        Path(a.survey).write_text(json.dumps(survey(proj, issues, log), ensure_ascii=False, indent=1), encoding="utf-8")
    if a.projects:
        convert(proj, sprint, issues, log, set(a.projects), Path(a.out_dir))


if __name__ == "__main__":
    main()
