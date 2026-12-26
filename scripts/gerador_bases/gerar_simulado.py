"""Gerador de bases simuladas a partir de um log OCEL 2.0 anonimizado de um quadro de trabalho.

A base de calibração não é pública; os caminhos padrão podem ser trocados pelas
variáveis de ambiente EZEKIEL_GERADOR_OCEL e EZEKIEL_GERADOR_PERFIL ou por --ocel/--perfil.

Heurísticas usadas (das teses enviadas):

* Ferronato (PM4SOS / Sim2Log): extrair automaticamente do log real
  - taxa de chegada (processo de Poisson, intervalos exponenciais de média 1/lambda),
    modulada pela distribuição de dia da semana x hora observada nas criações;
  - tempo de cada atividade (aqui: permanência em cada etapa do quadro), exponencial
    por padrão, como na tese; opções "empirica" e "lognormal" para comparar;
  - probabilidades de ramificação a partir das frequências do DFG (aqui por tipo de item,
    com recuo para o DFG global quando há poucos casos);
  - modelo organizacional etapa/time -> responsáveis (pseudônimos);
  - estado atual (itens abertos na exportação) como estado inicial, opcional;
  - validação do log simulado contra o original (fitness por alinhamento/replay,
    comparação de tempos e filas, nota de qualidade em 4 dimensões, Verhulst 2016).
* Sheila de Freitas / Maaradji et al. (2015): deriva de fluxo de controle injetada
  alternando modelo base M1 e modelo alterado M2, com mudanças espaçadas a cada 10% do log
  (9 pontos de mudança), padrões simples re, sw, cb, lp, fr (Weber et al., 2008).
* Denise Sato (tese, seç. 6.3.3, base DR_MS_ST): deriva no tempo de permanência de uma
  atividade, com períodos estacionários aleatórios, aumento de +1% por caso após um
  disparo aleatório e retorno aleatório ao valor original ("parada de manutenção").

Uso:
  python gerar_simulado.py --saida DIR [--dist exp|empirica|lognormal] [--semente 1]
         [--n-casos N] [--escala-demanda 1.0] [--estado-atual]
         [--drift-fluxo re:"Code Review"] [--drift-tempo Development]
         [--capacidade]

Saídas em DIR: ocel-simulado.json (mesmo esquema da base original, lê com o mesmo perfil), log_simulado.csv (formato tipo XES), modelo_extraido.json,
gabarito_derivas.json e meta.json.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import csv
import datetime as dt
import json
import os
import random

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", ".."))
OCEL_PADRAO = os.environ.get("EZEKIEL_GERADOR_OCEL", os.path.join(RAIZ, "ocels", "ocel2", "base-original.json"))
PERFIL_PADRAO = os.environ.get("EZEKIEL_GERADOR_PERFIL", os.path.join(RAIZ, "ocels", "ocel2", "perfil-base-original.json"))

FIM = "__FIM__"          # absorvente: item encerrado sem Deploy (abandonado/removido)
TERMINAL = "Deploy"
MIN_AMOSTRA = 30          # abaixo disso, recua para o nível global
DIAS_ABANDONO = 180       # item parado há mais que isso na exportação conta como encerrado
MAX_PASSOS = 80


# ----------------------------------------------------------------------------- leitura
def _ts(s: str) -> dt.datetime:
    s = s.rstrip("Z")
    if "." in s:
        a, b = s.split(".")
        s = a + "." + b[:6]
    return dt.datetime.fromisoformat(s)


def _attr(o, nome):
    for a in o.get("attributes", []):
        if a["name"] == nome:
            return a["value"]
    return None


def ler_base(caminho_ocel, caminho_perfil):
    """Devolve lista de casos {id, tipo, time, projeto, resp, criado, passos[(etapa, t)]}."""
    d = json.load(open(caminho_ocel))
    perfil = json.load(open(caminho_perfil))
    ov = perfil["column_overrides"]
    itens = {}
    for o in d["objects"]:
        if o["type"] != "WorkItem":
            continue
        itens[o["id"]] = dict(id=o["id"], tipo=_attr(o, "workItemType"), time=_attr(o, "team"),
                              projeto=_attr(o, "project"), resp=_attr(o, "assignedTo") or "",
                              eventos=[])
    colunas_por_etapa = collections.defaultdict(collections.Counter)
    for e in d["events"]:
        col = _attr(e, "toColumn")
        estado = _attr(e, "toState")
        alvo = next((r["objectId"] for r in e["relationships"] if r["objectId"] in itens), None)
        if alvo is None:
            continue
        etapa = ov.get(col, col)
        if estado == "Done":
            etapa = TERMINAL
        colunas_por_etapa[etapa][col] += 1
        itens[alvo]["eventos"].append((_ts(e["time"]), etapa))
    t_exp = max(t for it in itens.values() for t, _ in it["eventos"])
    casos = []
    for it in itens.values():
        ev = sorted(it.pop("eventos"))
        if not ev:
            continue
        passos = []
        for t, etapa in ev:
            if passos and passos[-1][0] == etapa:
                continue
            passos.append((etapa, t))
            if etapa == TERMINAL:
                break
        it["criado"] = ev[0][0]
        it["passos"] = passos
        casos.append(it)
    casos.sort(key=lambda c: c["criado"])
    rep = {et: c.most_common(1)[0][0] for et, c in colunas_por_etapa.items()}
    rep[TERMINAL] = "Done"
    return casos, t_exp, perfil, rep


# ------------------------------------------------------------------------- extração
def _horas(a, b):
    return (b - a).total_seconds() / 3600.0


def extrair_modelo(casos, t_exp):
    """Sim2Log: chegadas, calendário, DFG por tipo, permanências, modelo organizacional."""
    criados = [c["criado"] for c in casos]
    inter = [_horas(a, b) for a, b in zip(criados, criados[1:])]
    cal = np.zeros(168)
    for t in criados:
        cal[t.weekday() * 24 + t.hour] += 1
    cal = (cal + 0.01) / (cal + 0.01).sum()

    trans = collections.defaultdict(collections.Counter)          # (tipo, etapa) -> destino
    trans_g = collections.defaultdict(collections.Counter)        # etapa -> destino
    inicio = collections.defaultdict(collections.Counter)
    inicio_g = collections.Counter()
    perm = collections.defaultdict(list)                          # (tipo, etapa) -> horas
    perm_g = collections.defaultdict(list)
    cens = collections.defaultdict(list)                          # permanências censuradas (abertos)
    cens_g = collections.defaultdict(list)
    trans2 = collections.defaultdict(collections.Counter)         # (anterior, etapa) -> destino
    abertos = []
    for c in casos:
        p = c["passos"]
        tipo = c["tipo"]
        inicio[tipo][p[0][0]] += 1
        inicio_g[p[0][0]] += 1
        for (e1, t1), (e2, t2) in zip(p, p[1:]):
            trans[(tipo, e1)][e2] += 1
            trans_g[e1][e2] += 1
            h = max(_horas(t1, t2), 0.0)
            perm[(tipo, e1)].append(h)
            perm_g[e1].append(h)
        for (e0, _), (e1, _), (e2, _) in zip(p, p[1:], p[2:]):
            trans2[f"{e0}>{e1}"][e2] += 1
        if len(p) > 1:
            trans2[f"^>{p[0][0]}"][p[1][0]] += 1
        ult, tu = p[-1]
        if ult == TERMINAL:
            continue
        if _horas(tu, t_exp) > 24 * DIAS_ABANDONO:
            trans[(tipo, ult)][FIM] += 1
            trans_g[ult][FIM] += 1
            ant = p[-2][0] if len(p) > 1 else "^"
            trans2[f"{ant}>{ult}"][FIM] += 1
        else:
            cens[(tipo, ult)].append(_horas(tu, t_exp))
            cens_g[ult].append(_horas(tu, t_exp))
            abertos.append(dict(id=c["id"], tipo=tipo, time=c["time"], projeto=c["projeto"],
                                resp=c["resp"], etapa=ult,
                                horas_na_etapa=_horas(tu, t_exp)))
    # taxa de chegada por mês (itens/hora), sobre as horas do mês cobertas pela base
    por_mes = collections.Counter(t.strftime("%Y-%m") for t in criados)
    taxa_mes = {}
    m = dt.datetime(criados[0].year, criados[0].month, 1)
    while m <= t_exp:
        prox = dt.datetime(m.year + (m.month == 12), m.month % 12 + 1, 1)
        h = _horas(max(m, criados[0]), min(prox, t_exp))
        if h > 0:
            taxa_mes[m.strftime("%Y-%m")] = por_mes.get(m.strftime("%Y-%m"), 0) / h
        m = prox
    mix = collections.Counter((c["tipo"], c["time"], c["projeto"]) for c in casos)
    resp = collections.defaultdict(collections.Counter)
    for c in casos:
        resp[(c["time"], c["tipo"])][c["resp"]] += 1
    return dict(
        t0=criados[0].isoformat(), t_exp=t_exp.isoformat(), n_casos=len(casos),
        media_intervalo_h=float(np.mean(inter)), calendario=cal.tolist(), taxa_mes=taxa_mes,
        mix=[[list(k), v] for k, v in mix.items()],
        inicio={k: dict(v) for k, v in inicio.items()}, inicio_g=dict(inicio_g),
        trans={f"{k[0]}|{k[1]}": dict(v) for k, v in trans.items()},
        trans_g={k: dict(v) for k, v in trans_g.items()},
        perm={f"{k[0]}|{k[1]}": v for k, v in perm.items()},
        perm_g={k: v for k, v in perm_g.items()},
        cens={f"{k[0]}|{k[1]}": v for k, v in cens.items()},
        cens_g={k: v for k, v in cens_g.items()},
        trans2={k: dict(v) for k, v in trans2.items()},
        resp={f"{k[0]}|{k[1]}": dict(v) for k, v in resp.items()},
        abertos=abertos,
    )


def wip_p95(casos, etapas, t_exp):
    """Capacidade opcional por (time, etapa): P95 do WIP simultâneo observado (mín. 1)."""
    marcas = collections.defaultdict(list)
    for c in casos:
        p = c["passos"]
        for i, (e, t) in enumerate(p):
            if e not in etapas:
                continue
            fim = p[i + 1][1] if i + 1 < len(p) else t_exp
            marcas[(c["time"], e)] += [(t, 1), (fim, -1)]
    cap = {}
    for k, m in marcas.items():
        m.sort()
        w, serie = 0, []
        for _, d in m:
            w += d
            serie.append(w)
        cap[f"{k[0]}|{k[1]}"] = max(1, int(np.percentile(serie, 95)))
    return cap


# -------------------------------------------------------------------- amostradores
class Amostrador:
    def __init__(self, modelo, dist, rng):
        self.m, self.dist, self.rng = modelo, dist, rng
        self._ln = {}
        self._cache_km = {}

    def _amostra(self, chave):
        a = self.m["perm"].get(chave)
        if a is None or len(a) < MIN_AMOSTRA:
            a = self.m["perm_g"].get(chave.split("|", 1)[1], [24.0])
        return a

    def _curva_km(self, chave):
        """Kaplan-Meier da permanência com os itens ainda abertos como censurados."""
        if chave in self._cache_km:
            return self._cache_km[chave]
        a = self.m["perm"].get(chave)
        c = self.m["cens"].get(chave, [])
        if a is None or len(a) < MIN_AMOSTRA:
            e = chave.split("|", 1)[1]
            a, c = self.m["perm_g"].get(e, [24.0]), self.m["cens_g"].get(e, [])
        t = np.array(list(a) + list(c), float)
        d = np.array([1] * len(a) + [0] * len(c))
        o = np.lexsort((-d, t))                    # eventos antes de censuras no empate
        t, d = t[o], d[o]
        em_risco = len(t) - np.arange(len(t))
        s = np.cumprod(1.0 - d / em_risco)
        self._cache_km[chave] = (t, s)
        return t, s

    def _km(self, tipo, etapa):
        t, s = self._curva_km(f"{tipo}|{etapa}")
        u = self.rng.random()
        i = int(np.searchsorted(-s, -u, side="left"))   # 1º índice com S(t) <= u
        if i >= len(t):
            return 1e9                              # cauda censurada: fica na etapa até o fim
        lo = t[i - 1] if i > 0 else 0.0
        return self.rng.uniform(lo, t[i])

    def permanencia(self, tipo, etapa, fator=1.0):
        a = self._amostra(f"{tipo}|{etapa}")
        if self.dist == "exp":
            h = self.rng.expovariate(1.0 / max(np.mean(a), 1e-6))
        elif self.dist == "km":
            h = self._km(tipo, etapa)
        elif self.dist == "empirica":
            h = self.rng.choice(a) * self.rng.uniform(0.9, 1.1)
        else:
            k = (tipo, etapa)
            if k not in self._ln:
                pos = np.log(np.maximum(a, 1 / 60))
                self._ln[k] = (float(pos.mean()), float(pos.std() or 0.5))
            mu, sd = self._ln[k]
            h = self.rng.lognormvariate(mu, sd)
        return h * fator

    def destino(self, tipo, etapa, rota, anterior=None):
        if anterior is not None:
            c2 = rota.get("__2__", {}).get(f"{anterior}>{etapa}")
            if c2 and sum(c2.values()) >= MIN_AMOSTRA:
                alvos, pesos = zip(*c2.items())
                return self.rng.choices(alvos, weights=pesos)[0]
        c = rota.get(f"{tipo}|{etapa}")
        if c is None or sum(c.values()) < MIN_AMOSTRA:
            c = rota["__g__"].get(etapa)
        if not c:
            return FIM
        alvos, pesos = zip(*c.items())
        return self.rng.choices(alvos, weights=pesos)[0]

    def inicio(self, tipo):
        c = self.m["inicio"].get(tipo)
        if c is None or sum(c.values()) < MIN_AMOSTRA:
            c = self.m["inicio_g"]
        alvos, pesos = zip(*c.items())
        return self.rng.choices(alvos, weights=pesos)[0]

    def responsavel(self, time, tipo):
        c = self.m["resp"].get(f"{time}|{tipo}") or {"": 1}
        alvos, pesos = zip(*c.items())
        return self.rng.choices(alvos, weights=pesos)[0]


# ------------------------------------------------------------------ derivas de fluxo
def rotas_base(modelo):
    r = {k: dict(v) for k, v in modelo["trans"].items()}
    r["__g__"] = {k: dict(v) for k, v in modelo["trans_g"].items()}
    r["__2__"] = {k: dict(v) for k, v in modelo["trans2"].items()}
    return r


def _cada_tabela(rota):
    for k, v in rota.items():
        if k == "__g__":
            for e, c in v.items():
                yield e, c
        elif k == "__2__":
            for e, c in v.items():
                yield e.split(">", 1)[1], c
        else:
            yield k.split("|", 1)[1], v


def aplicar_padrao(rota, padrao, args):
    """Devolve M2 = M1 alterado por um padrão de mudança (Weber et al.; Maaradji et al.)."""
    r = json.loads(json.dumps(rota))
    if padrao == "re":                 # remover fragmento: quem ia para X segue para os sucessores de X
        x = args[0]
        suc = collections.Counter(r["__g__"].get(x, {}))
        suc.pop(x, None)
        tot = sum(suc.values()) or 1
        for _, c in _cada_tabela(r):
            n = c.pop(x, 0)
            for d, w in suc.items():
                c[d] = c.get(d, 0) + n * w / tot
    elif padrao == "sw":               # trocar dois fragmentos de lugar
        x, y = args
        troca = {x: y, y: x}
        novo = {}
        for k, v in r.items():
            if k == "__g__":
                novo[k] = {troca.get(e, e): {troca.get(d, d): w for d, w in c.items()}
                           for e, c in v.items()}
            elif k == "__2__":
                novo[k] = {">".join(troca.get(x, x) for x in e.split(">")):
                           {troca.get(d, d): w for d, w in c.items()} for e, c in v.items()}
            else:
                t, e = k.split("|", 1)
                novo[f"{t}|{troca.get(e, e)}"] = {troca.get(d, d): w for d, w in v.items()}
        r = novo
    elif padrao == "cb":               # tornar X pulável (metade dos que entrariam pulam)
        x = args[0]
        suc = collections.Counter(r["__g__"].get(x, {}))
        suc.pop(x, None)
        tot = sum(suc.values()) or 1
        for _, c in _cada_tabela(r):
            n = c.get(x, 0) * 0.5
            if n:
                c[x] -= n
                for d, w in suc.items():
                    c[d] = c.get(d, 0) + n * w / tot
    elif padrao == "lp":               # tornar laço: de Y volta para X com prob. 0,3
        x, y = args
        for e, c in _cada_tabela(r):
            if e == y:
                tot = sum(c.values())
                c[x] = c.get(x, 0) + 0.3 / 0.7 * tot
    elif padrao == "fr":               # mudar frequência de ramificação: inverte pesos saindo de X
        x = args[0]
        for e, c in _cada_tabela(r):
            if e == x and len(c) > 1:
                ks = sorted(c, key=c.get)
                vs = [c[k] for k in ks]
                for k, v in zip(ks, reversed(vs)):
                    c[k] = v
    else:
        raise SystemExit(f"padrão desconhecido: {padrao}")
    return r


def plano_alternado(n, n_mudancas):
    """Maaradji: M1 e M2 alternados, pontos de mudança igualmente espaçados (10% p/ 9)."""
    passo = n / (n_mudancas + 1)
    return [int(round(passo * (i + 1))) for i in range(n_mudancas)]


def plano_tempo_denise(n, rng):
    """Denise Sato (DR_MS_ST): fator multiplicativo por caso na permanência da etapa.

    Períodos estacionários de tamanho aleatório; depois de um disparo aleatório o tempo
    cresce +1% por caso; volta aleatoriamente ao valor original (parada de manutenção).
    """
    fatores, mudancas, retornos, i = [], [], [], 0
    while i < n:
        est = rng.randint(max(20, n // 20), max(40, n // 6))
        fatores += [1.0] * min(est, n - i)
        i += est
        if i >= n:
            break
        mudancas.append(i)
        sub = rng.randint(max(15, n // 40), max(30, n // 10))
        for j in range(min(sub, n - i)):
            fatores.append(1.01 ** (j + 1))
        i += sub
        if i < n:
            retornos.append(i)
    return fatores[:n], mudancas, retornos


# ------------------------------------------------------------------------ simulação
def simular(modelo, rep, a):
    import simpy

    rng = random.Random(a.semente)
    smp = Amostrador(modelo, a.dist, rng)
    t0 = _ts(modelo["t0"])
    t_exp = _ts(modelo["t_exp"])
    # dependências entre times: fração F dos itens em pares; q = prob. de um item puxar parceiro.
    # As chegadas "primárias" são reduzidas por 1/(1+q) para manter a demanda total.
    q = a.dependencias / (2 - a.dependencias) if a.dependencias else 0.0
    esc = a.escala_demanda / (1 + q)
    n = a.n_casos or int(round(modelo["n_casos"] * esc))
    media = modelo["media_intervalo_h"] / esc
    cal = np.array(modelo["calendario"]) * 168.0
    lam_max = cal.max() / media
    mensal = a.chegadas == "mensal"
    if mensal:
        tx = modelo["taxa_mes"]
        ult3 = float(np.mean(list(tx.values())[-3:]))     # depois da exportação: média dos 3 últimos meses
        taxa = lambda inst: tx.get(inst.strftime("%Y-%m"), ult3) * esc  # noqa: E731
        lam_max = max(max(tx.values()), ult3) * esc * cal.max()

    # derivas
    rota1 = rotas_base(modelo)
    rota2, pontos_fluxo, gabarito = None, [], {}
    if a.drift_fluxo:
        pad, _, resto = a.drift_fluxo.partition(":")
        argsp = [s.strip() for s in resto.split(",") if s.strip()]
        rota2 = aplicar_padrao(rota1, pad, argsp)
        pontos_fluxo = plano_alternado(n, a.n_mudancas)
        gabarito["fluxo"] = dict(padrao=pad, args=argsp, pontos_de_mudanca_caso=pontos_fluxo,
                                 regra="M1 até o 1º ponto, depois alterna M2/M1 (Maaradji et al., 2015)")
    fat_tempo, etapa_tempo = None, None
    if a.drift_tempo:
        etapa_tempo = a.drift_tempo
        fat_tempo, mud, ret = plano_tempo_denise(n, rng)
        gabarito["tempo"] = dict(etapa=etapa_tempo, pontos_de_mudanca_caso=mud, retornos_caso=ret,
                                 regra="+1% por caso após disparo; retorno aleatório (Sato, seç. 6.3.3)")

    def rota_do_caso(i):
        if rota2 is None:
            return rota1
        k = bisect.bisect_right(pontos_fluxo, i)
        return rota2 if k % 2 == 1 else rota1

    env = simpy.Environment()
    recursos = {}
    if a.capacidade:
        for k, cap in modelo.get("capacidade", {}).items():
            recursos[k] = simpy.Resource(env, capacity=cap)

    mix_k = [tuple(k) for k, _ in modelo["mix"]]
    mix_w = [w for _, w in modelo["mix"]]
    casos_out = []
    agentes = set(modelo.get("agentes", []))
    pares = {}                     # entrega conjunta -> {id do item: evento "pronto para Deploy"}
    espera_max = a.dep_espera_max_dias * 24.0

    def sincroniza(reg):
        """Entrega conjunta: quem fica pronto primeiro espera o parceiro (até espera_max)."""
        pid = reg.get("entrega")
        if not pid:
            return
        evs = pares[pid]
        if not evs[reg["id"]].triggered:
            evs[reg["id"]].succeed()
        outros = [e for k, e in evs.items() if k != reg["id"]]
        pend = [e for e in outros if not e.triggered]
        if pend:
            t_ini = env.now
            yield env.all_of(pend) | env.timeout(espera_max)
            reg["espera_parceiro_h"] = env.now - t_ini

    def caso(reg, i, etapa, restante=False):
        """i = índice do caso novo (para as derivas); None para casos abertos na origem."""
        tipo, time = reg["tipo"], reg["time"]
        rota = rota_do_caso(i) if i is not None else rota1
        passos = [(etapa, env.now)]
        reg["passos"] = passos
        anterior = "^" if i is not None else None
        for _ in range(MAX_PASSOS):
            if etapa in (TERMINAL, FIM):
                break
            fator = fat_tempo[i] if (fat_tempo and i is not None and etapa == etapa_tempo) else 1.0
            h = smp.permanencia(tipo, etapa, fator)
            if restante:                  # caso aberto: só o restante da etapa atual
                h, restante = h * rng.random(), False
            chave = f"{time}|{etapa}"
            if chave in recursos and etapa in agentes:
                with recursos[chave].request() as req:
                    yield req
                    yield env.timeout(h)
            else:
                yield env.timeout(h)
            prox = smp.destino(tipo, etapa, rota, anterior if a.ordem == 2 else None)
            if prox == TERMINAL and reg.get("entrega"):
                yield from sincroniza(reg)
            anterior, etapa = etapa, prox
            if etapa == FIM:
                break
            passos.append((etapa, env.now))

    def chegadas():
        for i in range(n):
            # Poisson não homogêneo por afinamento (calendário dia x hora observado)
            t = env.now
            while True:
                t += rng.expovariate(lam_max)
                inst = t0 + dt.timedelta(hours=t)
                if mensal:   # Poisson por partes: taxa do mês x calendário dia x hora
                    lam = cal[inst.weekday() * 24 + inst.hour] * taxa(inst)
                else:
                    lam = cal[inst.weekday() * 24 + inst.hour] / media
                if rng.random() <= lam / lam_max:
                    break
            yield env.timeout(t - env.now)
            tipo, time, proj = rng.choices(mix_k, weights=mix_w)[0]
            reg = dict(id=f"sim-{i + 1:05d}", tipo=tipo, time=time, projeto=proj,
                       resp=smp.responsavel(time, tipo))
            casos_out.append(reg)
            if q and rng.random() < q:
                pid = f"dep-{len(pares) + 1:05d}"
                reg["entrega"] = pid
                pares[pid] = {reg["id"]: env.event()}
                env.process(parceiro(reg, pid))
            env.process(caso(reg, i, smp.inicio(tipo)))

    def parceiro(reg, pid):
        """Item de OUTRO time, de preferência do mesmo projeto, criado até 7 dias depois."""
        mesmo = [(k, w) for k, w in zip(mix_k, mix_w) if k[1] != reg["time"] and k[2] == reg["projeto"] and k[2]]
        outro = mesmo or [(k, w) for k, w in zip(mix_k, mix_w) if k[1] != reg["time"]]
        ks, ws = zip(*outro)
        tipo, time, proj = rng.choices(ks, weights=ws)[0]
        pid_reg = dict(id=f"{reg['id']}-p", tipo=tipo, time=time, projeto=proj,
                       resp=smp.responsavel(time, tipo), entrega=pid)
        pares[pid][pid_reg["id"]] = env.event()
        yield env.timeout(rng.uniform(0, 7 * 24))
        casos_out.append(pid_reg)
        env.process(caso(pid_reg, None, smp.inicio(tipo)))

    if a.estado_atual:
        # Sim2Log: itens em andamento na exportação viram o estado inicial; t0 = exportação
        t0 = t_exp
        for j, ab in enumerate(modelo["abertos"]):
            reg = dict(id=f"ab-{j + 1:05d}", tipo=ab["tipo"], time=ab["time"],
                       projeto=ab["projeto"], resp=ab["resp"], aberto_na_origem=True)
            casos_out.append(reg)
            env.process(caso(reg, None, ab["etapa"], restante=True))
    env.process(chegadas())
    if mensal and not a.estado_atual:
        horizonte = _horas(t0, t_exp)          # mesmo período da base original
    elif mensal:
        horizonte = n / (ult3 * esc)
    else:
        horizonte = _horizonte(modelo, n, media)
    env.run(until=horizonte)
    return casos_out, t0, horizonte, gabarito


def _horizonte(modelo, n, media):
    """Última chegada esperada + a defasagem original entre a última criação e a exportação."""
    dur = n * media
    defas = _horas(_ts(modelo["t0"]), _ts(modelo["t_exp"])) - modelo["n_casos"] * modelo["media_intervalo_h"]
    return dur + max(defas, 0.0)


# ------------------------------------------------------------------------- escrita
def escrever(casos, t0, horizonte, rep, modelo, gabarito, a):
    os.makedirs(a.saida, exist_ok=True)
    objetos, eventos, linhas = [], [], []
    times, projs = set(), set()
    entregas = {}
    k = 0
    for c in casos:
        passos = [(e, h) for e, h in c.get("passos", []) if h <= horizonte]
        if not passos:
            continue
        criado = (t0 + dt.timedelta(hours=passos[0][1])).isoformat() + "Z"
        tl = (c["time"] or "sem").split()[-1]
        pl = (c["projeto"] or "sem").split()[-1]
        times.add((c["time"], tl))
        projs.add((c["projeto"], pl))
        objetos.append(dict(id=c["id"], type="WorkItem", attributes=[
            dict(name="workItemType", time=criado, value=c["tipo"]),
            dict(name="project", time=criado, value=c["projeto"]),
            dict(name="assignedTo", time=criado, value=c["resp"]),
            dict(name="team", time=criado, value=c["time"])],
            relationships=[dict(objectId=f"projeto-{pl}", qualifier="pertence_ao_projeto"),
                           dict(objectId=f"time-{tl}", qualifier="no_quadro_do_time")]))
        if c.get("entrega"):
            objetos[-1]["relationships"].append(dict(objectId=c["entrega"], qualifier="part of delivery"))
            entregas.setdefault(c["entrega"], []).append(c["id"])
        ant_col, ant_est = "", ""
        for e, h in passos:
            col = rep.get(e, e)
            est = "Done" if e == TERMINAL else col
            ts = (t0 + dt.timedelta(hours=h)).isoformat() + "Z"
            k += 1
            eventos.append(dict(
                id=f"ev-{k:06d}", type="item-created" if not ant_col else "item-status-changed",
                time=ts, attributes=[dict(name="fromColumn", value=ant_col),
                                     dict(name="toColumn", value=col),
                                     dict(name="fromState", value=ant_est),
                                     dict(name="toState", value=est)],
                relationships=[dict(objectId=c["id"], qualifier="transitioned")]))
            linhas.append([c["id"], e, ts, c["resp"], c["time"], c["tipo"], c["projeto"]])
            ant_col, ant_est = col, est
    for nome, l in sorted(projs):
        objetos.append(dict(id=f"projeto-{l}", type="Projeto", attributes=[dict(name="name", time=None, value=nome)], relationships=[]))
    for nome, l in sorted(times):
        objetos.append(dict(id=f"time-{l}", type="Time", attributes=[dict(name="name", time=None, value=nome)], relationships=[]))
    tipos_obj = list(json.load(open(a.ocel))["objectTypes"])
    if entregas:
        tipos_obj.append({"name": "JointDelivery", "attributes": [{"name": "anchor", "type": "string"}]})
        for pid, membros in sorted(entregas.items()):
            objetos.append(dict(id=pid, type="JointDelivery", relationships=[], attributes=[
                dict(name="anchor", time="1970-01-01T00:00:00Z", value=membros[0])]))
        # entrega com um só membro visível (parceiro criado depois do horizonte): solta o vínculo
        soltos = {pid for pid, m in entregas.items() if len(m) < 2}
        for o in objetos:
            o["relationships"] = [r for r in o["relationships"] if r["objectId"] not in soltos]
        objetos = [o for o in objetos if o["id"] not in soltos]
    base = json.load(open(a.ocel))
    ocel = dict(objectTypes=tipos_obj, eventTypes=base["eventTypes"],
                objects=objetos, events=sorted(eventos, key=lambda e: e["time"]))
    json.dump(ocel, open(os.path.join(a.saida, "ocel-simulado.json"), "w"), ensure_ascii=False)
    with open(os.path.join(a.saida, "log_simulado.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case:concept:name", "concept:name", "time:timestamp", "org:resource",
                    "team", "workItemType", "project"])
        w.writerows(linhas)
    json.dump(gabarito, open(os.path.join(a.saida, "gabarito_derivas.json"), "w"), ensure_ascii=False, indent=1)
    meta = dict(fonte="SIMULADA a partir da base ADO anonimizada (não é dado real)",
                gerador="gerar_simulado.py (Sim2Log/Ferronato; derivas Maaradji/Freitas e Sato)",
                parametros=vars(a), n_casos=sum(o["type"] == "WorkItem" for o in objetos),
                entregas_conjuntas=sum(o["type"] == "JointDelivery" for o in objetos),
                n_eventos=len(eventos), t0=t0.isoformat(), horizonte_h=horizonte)
    json.dump(meta, open(os.path.join(a.saida, "meta.json"), "w"), ensure_ascii=False, indent=1, default=str)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ocel", default=OCEL_PADRAO)
    ap.add_argument("--perfil", default=PERFIL_PADRAO)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--dist", choices=["exp", "empirica", "lognormal", "km"], default="exp")
    ap.add_argument("--semente", type=int, default=1)
    ap.add_argument("--n-casos", type=int, default=0)
    ap.add_argument("--escala-demanda", type=float, default=1.0)
    ap.add_argument("--estado-atual", action="store_true")
    ap.add_argument("--drift-fluxo", default="")
    ap.add_argument("--n-mudancas", type=int, default=9)
    ap.add_argument("--drift-tempo", default="")
    ap.add_argument("--capacidade", action="store_true")
    ap.add_argument("--dependencias", type=float, default=0.0,
                    help="fração dos itens em entregas conjuntas entre times (ex.: 0.2)")
    ap.add_argument("--dep-espera-max-dias", type=float, default=60.0)
    ap.add_argument("--chegadas", choices=["constante", "mensal"], default="mensal",
                    help="constante = taxa única (Sim2Log literal); mensal = Poisson por partes, taxa de cada mês")
    ap.add_argument("--ordem", type=int, choices=[1, 2], default=1,
                    help="memória das rotas: 1 = DFG (Sim2Log); 2 = depende também da etapa anterior")
    a = ap.parse_args()

    casos, t_exp, perfil, rep = ler_base(a.ocel, a.perfil)
    modelo = extrair_modelo(casos, t_exp)
    modelo["agentes"] = perfil.get("candidate_agents_por_estagio", [])
    if a.capacidade:
        modelo["capacidade"] = wip_p95(casos, set(modelo["agentes"]), t_exp)
    os.makedirs(a.saida, exist_ok=True)
    resumo = {k: v for k, v in modelo.items() if k not in ("perm", "perm_g", "cens", "cens_g", "abertos")}
    resumo["permanencia_media_h"] = {k: [len(v), float(np.mean(v))] for k, v in modelo["perm_g"].items()}
    resumo["n_abertos"] = len(modelo["abertos"])
    json.dump(resumo, open(os.path.join(a.saida, "modelo_extraido.json"), "w"), ensure_ascii=False, indent=1)
    sim, t0, hor, gab = simular(modelo, rep, a)
    meta = escrever(sim, t0, hor, rep, modelo, gab, a)
    print(json.dumps({k: meta[k] for k in ("n_casos", "n_eventos", "t0", "horizonte_h")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
