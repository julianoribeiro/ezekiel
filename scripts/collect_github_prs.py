"""Coleta PRs (e comentários de revisão) de repositórios Apache pela API pública
do GitHub, para ligar aos itens do Jira da base 2 pela chave no título.

Sem token, o limite é de 60 requisições por hora: o script usa só listagens
(100 registros por requisição) e espera a renovação da cota. Se GITHUB_TOKEN
estiver definido, usa o token.

Pessoas: nenhum login é gravado. O login vira HMAC-SHA256 com chave aleatória
gerada a cada execução e nunca gravada; só se guarda o pseudônimo e se é robô.
O texto dos comentários não é gravado.

Uso: python scripts/collect_github_prs.py --out ocels/bases_novas/github_prs
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

_KEY = secrets.token_bytes(32)
# repositório: (chave do Jira, janela de validação de H1, coletar comentários)
REPOS = {
    "hbase": ("HBASE", "2023-11-23", "2024-05-21", True),
    "ignite": ("IGNITE", "2024-04-07", "2024-10-04", False),
    "ignite-3": ("IGNITE", "2024-04-07", "2024-10-04", True),
    "kafka": ("KAFKA", "2024-04-14", "2024-10-11", False),
    "cassandra": ("CASSANDRA", "2024-02-09", "2024-08-07", False),
}


def pseudo(user: dict | None) -> dict:
    if not user or not user.get("login"):
        return {"p": None, "bot": False}
    login = user["login"]
    return {"p": "p-" + hmac.new(_KEY, login.encode(), hashlib.sha256).hexdigest()[:16],
            "bot": user.get("type") == "Bot" or login.endswith("[bot]") or login.lower().endswith(("-bot", "asf-ci"))}


def get(path: str):
    h = {"Accept": "application/vnd.github+json", "User-Agent": "research-script"}
    if os.environ.get("GITHUB_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    fails = 0
    while True:
        try:
            with urllib.request.urlopen(urllib.request.Request("https://api.github.com/" + path, headers=h), timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (403, 429) and e.headers.get("X-RateLimit-Remaining") == "0":
                w = max(5, int(e.headers["X-RateLimit-Reset"]) - time.time() + 5)
                print(f"  cota esgotada; aguardando {w / 60:.0f} min", flush=True)
                time.sleep(w)
                continue
            fails += 1
            if fails > 4 or e.code in (401, 404, 422):
                raise
        except (urllib.error.URLError, TimeoutError):
            fails += 1
            if fails > 4:
                raise
        time.sleep(20 * fails)


def pulls(repo: str, page: int) -> list[dict]:
    return get(f"repos/apache/{repo}/pulls?state=all&sort=created&direction=asc&per_page=100&page={page}")


def collect(repo: str, out: Path) -> None:
    key, v0, v1, _ = REPOS[repo]
    f = out / f"{repo}_prs.json"
    if f.exists():
        return
    start = (date.fromisoformat(v0) - timedelta(days=180)).isoformat()
    lo, hi = 1, get(f"repos/apache/{repo}/pulls?state=all&per_page=1")[0]["number"] // 100 + 1
    while lo < hi:  # última página que começa antes de `start`
        mid = (lo + hi + 1) // 2
        pg = pulls(repo, mid)
        if pg and pg[0]["created_at"] < start:
            lo = mid
        else:
            hi = mid - 1
    rows, page = [], lo
    while True:
        pg = pulls(repo, page)
        for p in pg:
            rows.append({"number": p["number"], "keys": sorted(set(re.findall(rf"\b{key}-\d+\b", p["title"].upper()))),
                         "created": p["created_at"], "closed": p["closed_at"], "merged": p["merged_at"],
                         "draft": p.get("draft"), "author": pseudo(p.get("user"))})
        if len(pg) < 100 or pg[-1]["created_at"][:10] >= v1:
            break
        page += 1
    f.write_text(json.dumps({"window": [v0, v1], "since": start, "prs": rows}))
    print(f"[OK] {repo}: {len(rows)} PRs", flush=True)


def history(repo: str, out: Path, days: int) -> None:
    """PRs anteriores aos de `collect`, até `days` dias antes da validação (a
    calibração de H1 usa 365 d). Sem autor: a chave do HMAC é de outra execução."""
    key, v0, _, _ = REPOS[repo]
    f = out / f"{repo}_prs_hist.json"
    if f.exists():
        return
    first = min(p["number"] for p in json.loads((out / f"{repo}_prs.json").read_text())["prs"])
    start = (date.fromisoformat(v0) - timedelta(days=days)).isoformat()
    lo, hi = 1, first // 100 + 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        pg = pulls(repo, mid)
        lo, hi = (mid, hi) if pg and pg[0]["created_at"] < start else (lo, mid - 1)
    rows, page = [], lo
    while True:
        pg = pulls(repo, page)
        rows += [{"number": p["number"], "keys": sorted(set(re.findall(rf"\b{key}-\d+\b", p["title"].upper()))),
                  "created": p["created_at"], "closed": p["closed_at"], "merged": p["merged_at"]} for p in pg if p["number"] < first]
        if len(pg) < 100 or pg[-1]["number"] >= first - 1:
            break
        page += 1
    f.write_text(json.dumps({"since": start, "prs": rows}))
    print(f"[OK] {repo}: {len(rows)} PRs anteriores, desde {rows[0]['created'][:10] if rows else '-'}", flush=True)


def comments(repo: str, out: Path) -> None:
    _, v0, v1, _ = REPOS[repo]
    f = out / f"{repo}_review_comments.json"
    if f.exists():
        return
    rows, since, seen = [], (date.fromisoformat(v0) - timedelta(days=30)).isoformat() + "T00:00:00Z", set()
    while since[:10] < v1:
        pg = get(f"repos/apache/{repo}/pulls/comments?sort=updated&direction=asc&per_page=100&since={since}")
        new = [c for c in pg if c["id"] not in seen]
        for c in new:
            seen.add(c["id"])
            rows.append({"pr": int(c["pull_request_url"].rsplit("/", 1)[1]), "created": c["created_at"], "by": pseudo(c.get("user"))})
        if len(pg) < 100 or not new:
            break
        since = pg[-1]["updated_at"]
    f.write_text(json.dumps(rows))
    print(f"[OK] {repo}: {len(rows)} comentários de revisão", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--history", type=int, help="só estende os PRs até N dias antes da validação")
    ap.add_argument("--repos", nargs="*", default=list(REPOS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.history:
        for r in a.repos:
            history(r, out, a.history)
        print("[FIM]", flush=True)
        return
    for r in a.repos:
        collect(r, out)
    for r in a.repos:
        if REPOS[r][3]:
            comments(r, out)
    print("[FIM]", flush=True)


if __name__ == "__main__":
    main()
