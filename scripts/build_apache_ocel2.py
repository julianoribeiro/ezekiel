"""Converte projetos do *Apache Jira Issue Tracking Dataset*
(Diamantopoulos, Nastos e Symeonidis, Zenodo 10.5281/zenodo.14253918,
CC BY 4.0) para OCEL 2.0 multiobjeto, no mesmo formato de
scripts/build_jira_ocel2.py.

O dataset vem como BSON comprimido para o MongoDB (`issues`, `events` etc.).
Este script lê os arquivos `.bson.gz` em fluxo, sem precisar de MongoDB.
Cada documento é adaptado para a estrutura do *The Public Jira Dataset*
(issue com `fields` e `changelog.histories`) e passa pela mesma função
`build()`. Assim as regras de conversão são idênticas.

Pseudonimização: este dataset traz os logins reais (campo `author` dos
eventos). O login é trocado por HMAC-SHA256 com uma chave aleatória gerada
a cada execução e nunca gravada. O pseudônimo é estável dentro da
conversão, o que basta para medir pessoas compartilhadas entre estágios.
Nenhum login, nome ou e-mail é gravado no OCEL. Responsável, criador e
relator das issues não são lidos.

Uso:
  python scripts/build_apache_ocel2.py --src ocels/bases_novas/apache --survey output/bases_novas/apache_survey.json
  python scripts/build_apache_ocel2.py --src ocels/bases_novas/apache --projects ZOOKEEPER HIVE --out-dir ocels/ocel2_apache
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import hmac
import json
import secrets
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import bson

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_jira_ocel2 import build  # noqa: E402
from ezekiel.ocel.loader import COLUMN_TO_STAGE  # noqa: E402

DATASET = "Apache Jira Issue Tracking Dataset (Diamantopoulos, Nastos e Symeonidis, 2024)"
_KEY = secrets.token_bytes(32)


def pseudo(name: str | None) -> str | None:
    if not name:
        return None
    return "p-" + hmac.new(_KEY, name.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def iter_bson(path: Path):
    with gzip.open(path, "rb") as f:
        while True:
            h = f.read(4)
            if len(h) < 4:
                return
            n = struct.unpack("<i", h)[0]
            yield bson.decode(h + f.read(n - 4))


def iso(ts: str | None) -> str:
    """'2003-02-27 13:31:02' → '2003-02-27T13:31:02Z' (UTC, como no dataset)."""
    if not ts:
        return ""
    ts = str(ts).strip().replace(" ", "T")
    return ts if ts.endswith("Z") or "+" in ts[10:] else ts + "Z"


def survey(src: Path) -> dict:
    """Primeira passada: por projeto, issues, mudanças de status, status
    distintos, estágios alcançados e período."""
    per = defaultdict(lambda: {"status_changes": 0, "issues": set(), "statuses": Counter(),
                               "first": "9999", "last": "0000", "last_resolved": Counter()})
    for e in iter_bson(src / "events.bson.gz"):
        items = [it for it in e.get("items") or [] if (it.get("field") or "").lower() == "status"]
        if not items:
            continue
        p = per[e.get("projectname")]
        p["issues"].add(e.get("issue"))
        t = str(e.get("created", ""))
        p["first"], p["last"] = min(p["first"], t), max(p["last"], t)
        for it in items:
            p["status_changes"] += 1
            p["statuses"][it.get("toString") or ""] += 1
            if (it.get("toString") or "") == "Resolved":
                p["last_resolved"][t[:4]] += 1
    out = {}
    for name, p in per.items():
        stages = Counter()
        unmapped = Counter()
        for s, c in p["statuses"].items():
            st = COLUMN_TO_STAGE.get(s)
            if st:
                stages[st] += c
            else:
                unmapped[s] += c
        out[name] = {"issues_with_status_changes": len(p["issues"]), "status_changes": p["status_changes"],
                     "first": p["first"], "last": p["last"], "stages": dict(stages),
                     "unmapped_statuses": dict(unmapped.most_common(10)),
                     "resolved_by_year": dict(sorted(p["last_resolved"].items()))}
    return out


def adapt(issue: dict, histories: list[dict]) -> dict:
    """Documento do Apache → estrutura do The Public Jira Dataset."""
    f = {k: issue.get(k) for k in ("issuetype", "priority", "fixVersions", "versions", "components",
                                   "issuelinks", "subtasks", "parent", "status", "resolution")}
    f["created"] = iso(issue.get("created"))
    f["resolutiondate"] = iso(issue.get("resolutiondate"))
    f["project"] = {"key": issue.get("projectname")}
    hs = []
    for h in sorted(histories, key=lambda x: str(x.get("created", ""))):
        items = []
        for it in h.get("items") or []:
            it = dict(it)
            if (it.get("field") or "").lower() == "status":
                it["field"] = "status"
            items.append(it)
        hs.append({"created": iso(h.get("created")), "author": {"name": pseudo(h.get("author"))}, "items": items})
    return {"id": str(issue.get("id")), "key": issue.get("key"), "fields": f, "changelog": {"histories": hs}}


def convert(src: Path, projects: list[str], out_dir: Path) -> None:
    want = set(projects)
    hist: dict[str, list[dict]] = defaultdict(list)
    for e in iter_bson(src / "events.bson.gz"):
        if e.get("projectname") in want:
            hist[str(e.get("issue"))].append({"created": e.get("created"), "author": e.get("author"),
                                              "items": e.get("items")})
    issues: dict[str, list[dict]] = defaultdict(list)
    for i in iter_bson(src / "issues.bson.gz"):
        p = i.get("projectname")
        if p in want:
            issues[p].append(adapt(i, hist.get(str(i.get("id")), [])))
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in projects:
        docs = issues.get(p, [])
        if not docs:
            print(f"[SKIP] {p}: sem issues", flush=True)
            continue
        ocel, meta = build(docs, "Apache")
        meta["source"] = {"dataset": DATASET, "doi": "10.5281/zenodo.14253918", "project": p,
                          "pseudonymization": "HMAC-SHA256 com chave aleatória não gravada; logins descartados"}
        name = f"apache-{p.lower()}"
        (out_dir / f"{name}.json").write_text(json.dumps(ocel, ensure_ascii=False), encoding="utf-8")
        (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{p}: {len(docs)} issues, {len(ocel['objects'])} objetos, {len(ocel['events'])} eventos", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--survey")
    ap.add_argument("--projects", nargs="*")
    ap.add_argument("--out-dir", default=str(ROOT / "ocels" / "ocel2_apache"))
    a = ap.parse_args()
    src = Path(a.src)
    if a.survey:
        s = survey(src)
        Path(a.survey).parent.mkdir(parents=True, exist_ok=True)
        Path(a.survey).write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(s)} projetos → {a.survey}")
    if a.projects:
        convert(src, a.projects, Path(a.out_dir))


if __name__ == "__main__":
    main()
