"""Converte os 16 projetos do The Public Jira Dataset para OCEL 2.0 multiobjeto.

Para cada repositório: restaura só a sua coleção do dump (mongorestore
--nsInclude), converte o projeto selecionado (build_jira_ocel2.py) e apaga a
coleção antes da próxima — nunca mais de um repositório em disco.

Bases MULTIPROJETO (MULTI): vários projetos do mesmo repositório, cada
projeto = uma equipe (atributo `project` do WorkItem). Os vínculos entre
projetos ficam como O2O explícitos e o conversor acrescenta objetos
`JointDelivery` (entrega conjunta, relação DERIVADA, ver
add_joint_deliveries): um item-âncora e os itens de OUTRAS equipes de que
ele depende ou em que foi desdobrado — a entrega só termina quando todas as
partes terminam.

Pré-requisito: mongod em 127.0.0.1:27018.
Uso: python scripts/convert_jira_ocel2_all.py [--only apache-zookeeper ...]
     python scripts/convert_jira_ocel2_all.py --only mongodb-drivers --port 27019 --keep
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pymongo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build_jira_ocel2 import build  # noqa: E402

ARCHIVE = ROOT / "ocels" / "ThePublicJiraDataset" / "3. DataDump" / "mongodump-JiraReposAnon.archive"
OUT = ROOT / "ocels" / "ocel2"
PROJECTS = {
    "apache-zookeeper": ("Apache", "ZOOKEEPER"), "mindville-ics": ("Mindville", "ICS"),
    "secondlife-storm": ("SecondLife", "STORM"), "jiraecosystem-amkt": ("JiraEcosystem", "AMKT"),
    "sonatype-nexus": ("Sonatype", "NEXUS"), "inteldaos-daos": ("IntelDAOS", "DAOS"),
    "jfrog-rtfact": ("JFrog", "RTFACT"), "hyperledger-fab": ("Hyperledger", "FAB"),
    "spring-spr": ("Spring", "SPR"), "mariadb-mdev": ("MariaDB", "MDEV"),
    "redhat-jbide": ("RedHat", "JBIDE"), "sakai-sak": ("Sakai", "SAK"),
    "jira-jraserver": ("Jira", "JRASERVER"), "mongodb-server": ("MongoDB", "SERVER"),
    "qt-qtbug": ("Qt", "QTBUG"), "mojang-mc": ("Mojang", "MC"),
}
# Multiprojeto: especificações entre drivers do MongoDB (DRIVERS) e as sete
# maiores equipes de driver — uma especificação é implementada por várias
# equipes de linguagem (docs/bases_publicas.md, base 14).
MULTI = {
    "mongodb-drivers": ("MongoDB", ["DRIVERS", "JAVA", "CSHARP", "NODE", "CDRIVER", "PYTHON", "RUBY", "GODRIVER"]),
    # Apache Hadoop: quatro projetos-equipe que entram na mesma versão (docs/bases_publicas.md, base 18)
    "apache-hadoop": ("Apache", ["HADOOP", "HDFS", "YARN", "MAPREDUCE"]),
    # Varredura de acoplamento de 16/12/2026 (docs/bases_publicas.md): especificação → 13 drivers
    "mongodb-drivers14": ("MongoDB", ["DRIVERS", "JAVA", "CSHARP", "NODE", "CDRIVER", "PYTHON", "RUBY", "GODRIVER",
                                      "CXX", "MOTOR", "SWIFT", "RUST", "PHPC", "PHPLIB"]),
    # Red Hat WildFly: componentes → servidor → produto JBoss EAP (base 19)
    "redhat-wildfly": ("RedHat", ["WFLY", "WFCORE", "HAL", "UNDERTOW", "RESTEASY", "WFWIP", "JBEAP", "ELY"]),
}
# Vínculos (lado do item-âncora) que formam entrega conjunta: a âncora
# depende das outras partes ou foi desdobrada nelas. "Related", "Duplicate"
# e "Clone" não implicam entrega conjunta.
JOINT_QUALIFIERS = ("depends on", "parent of", "related: Split")
# Equivalentes por repositório (mesma semântica com outro nome de vínculo).
# Red Hat: "Blocks" (a âncora "is blocked by" as partes) equivale a "depends on";
# "Superset"/"Incorporate" (a âncora incorpora a mudança do componente) equivale
# a desdobramento. Só para as bases listadas, para não mudar as já convertidas.
JOINT_QUALIFIERS_EXTRA = {"redhat-wildfly": ("is blocked by", "related: Incorporate")}


def add_joint_deliveries(ocel: dict, meta: dict, qualifiers: tuple = JOINT_QUALIFIERS) -> dict:
    """Entregas conjuntas entre equipes (relação DERIVADA dos vínculos
    explícitos). Regra: para cada item, suas partes são os itens de OUTROS
    projetos ligados por JOINT_QUALIFIERS; âncoras são processadas em ordem
    decrescente do nº de projetos distintos (empate: chave); cada item entra
    em no máximo uma entrega; a entrega precisa abranger >= 2 projetos."""
    wi = {o["id"]: o for o in ocel["objects"] if o["type"] == "WorkItem"}
    proj = {k: next((a["value"] for a in o["attributes"] if a["name"] == "project"), None) for k, o in wi.items()}
    key = {k: next((a["value"] for a in o["attributes"] if a["name"] == "key"), k) for k, o in wi.items()}
    parts = {}
    for k, o in wi.items():
        nb = {r["objectId"] for r in o.get("relationships", [])
              if r["qualifier"] in qualifiers and r["objectId"] in wi and proj[r["objectId"]] != proj[k]}
        if nb:
            parts[k] = nb
    order = sorted(parts, key=lambda k: (-len({proj[x] for x in parts[k]}), key[k]))
    used, n, sizes = set(), 0, []
    for k in order:
        if k in used:
            continue
        members = [k] + sorted(x for x in parts[k] if x not in used)
        if len({proj[x] for x in members}) < 2:
            continue
        n += 1
        did = f"jira-delivery-{n}"
        ocel["objects"].append({"id": did, "type": "JointDelivery",
                                "attributes": [{"name": "anchor", "time": "1970-01-01T00:00:00Z", "value": key[k]}],
                                "relationships": []})
        for x in members:
            wi[x].setdefault("relationships", []).append({"objectId": did, "qualifier": "part of delivery"})
            used.add(x)
        sizes.append(len({proj[x] for x in members}))
    ocel["objectTypes"].append({"name": "JointDelivery", "attributes": [{"name": "anchor", "type": "string"}]})
    meta["relation_evidence"]["part of delivery"] = "derivada"
    meta["joint_deliveries"] = {
        "rule": ("âncora + itens de OUTROS projetos ligados a ela por " + ", ".join(qualifiers)
                 + "; âncoras em ordem decrescente de nº de projetos; cada item em no máximo uma entrega; "
                 ">= 2 projetos por entrega"),
        "deliveries": n, "items": len(used),
        "teams_per_delivery": {str(v): sizes.count(v) for v in sorted(set(sizes))},
    }
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--port", type=int, default=27018)
    ap.add_argument("--keep", action="store_true", help="não apaga a coleção restaurada")
    args = ap.parse_args()
    db = pymongo.MongoClient("127.0.0.1", args.port)["JiraReposAnon"]
    OUT.mkdir(parents=True, exist_ok=True)
    for label in args.only or PROJECTS:
        repo, project = {**PROJECTS, **MULTI}[label]
        out = OUT / f"{label}.json"
        if out.exists():
            print(f"[SKIP] {label}: já convertido", flush=True)
            continue
        t0 = time.time()
        if repo not in db.list_collection_names():
            subprocess.run(["mongorestore", "--port", str(args.port), "--gzip", f"--archive={ARCHIVE}",
                            f"--nsInclude=JiraReposAnon.{repo}", "--quiet"], check=True)
        query = {"fields.project.key": {"$in": project} if isinstance(project, list) else project}
        issues = list(db[repo].find(query, {"_id": 0}))
        ocel, meta = build(issues, repo)
        if isinstance(project, list):
            meta["source"]["projects"] = project
            add_joint_deliveries(ocel, meta, JOINT_QUALIFIERS + JOINT_QUALIFIERS_EXTRA.get(label, ()))
        out.write_text(json.dumps(ocel, ensure_ascii=False), encoding="utf-8")
        out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        if not args.keep:
            db[repo].drop()
        types = {}
        for o in ocel["objects"]:
            types[o["type"]] = types.get(o["type"], 0) + 1
        print(f"[OK] {label} ({time.time() - t0:.0f}s): {len(issues)} issues, objetos {types}, "
              f"{len(ocel['events'])} eventos", flush=True)
        del issues, ocel


if __name__ == "__main__":
    main()
