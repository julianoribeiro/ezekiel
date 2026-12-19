"""Simulação de eventos discretos do fluxo de trabalho (SimPy).

Modelo (metodologia, Seções "Construção e validação do modelo de simulação"
e "Condições iniciais e período de aquecimento"):

  * Simulação TERMINANTE de uma janela histórica, inicializada com o estado
    reconstruído do log no instante inicial (casos em andamento, com sua
    idade no sistema e no estágio corrente). Nenhum período é descartado.
  * Chegadas Poisson com a taxa da janela de calibração; estágio de entrada
    sorteado da distribuição empírica.
  * Roteamento por cadeia de Markov estimada do log (inclui saltos de
    estágio, retrabalho e conclusão direta), em vez de impor a todo caso a
    passagem pelos sete estágios.
  * Tempos por estágio amostrados da curva de SOBREVIVÊNCIA empírica de
    permanência (Kaplan-Meier com truncamento à esquerda e censura à
    direita — ver calibration.py), com fator de escala calibrado. Para
    casos iniciais, o residual é amostrado condicionalmente à idade já
    decorrida no estágio. A massa de probabilidade que a curva não esgota
    (itens que nunca saíram do estágio no período observado) gera casos
    ESTACIONADOS: permanecem no estágio — contam no WIP observado, como no
    log — mas não ocupam servidor nem vaga de WIP. Sem isso, itens com
    anos de idade eram "concluídos" pela simulação e inflavam vazão e
    lead time.
  * Casos ENVELHECIDOS: passada a idade `server_age_cap` no estágio, o caso
    devolve servidor e vaga e segue até a saída sorteada. É o mesmo corte
    usado para estimar a capacidade; sem ele, a cauda longa ocupava
    servidores que a capacidade não contava e criava fila artificial.
    Casos estacionados também ocupam servidor até o corte, pois contam na
    simultaneidade observada enquanto são novos.
  * Estágios com capacidade finita (`servers`) e estágios de atraso puro
    (`servers=None`, ex.: Backlog — a espera por triagem não é limitada por
    um recurso identificável no log).
  * Limite de WIP com bloqueio Kanban real: ao avançar, o caso só libera a
    vaga do estágio atual depois de obter vaga no próximo. Movimentos para
    trás (retrabalho) liberam a vaga antes de pedir a nova — o que impede
    impasse circular.
  * Disciplinas de fila: FIFO (ordem de chegada ao estágio), urgency (caso
    mais antigo no sistema primeiro) e cost-of-delay (valor exógeno
    Exp(1) por caso — proxy, pois o log não registra valor de negócio).
  * Números aleatórios comuns: cada caso tem seu próprio gerador, semeado
    pelo par (réplica, índice do caso); chegadas usam um gerador separado.
    Assim a réplica r de qualquer política recebe exatamente as mesmas
    chegadas, rotas e tempos de serviço — requisito do desenho pareado.

Classes de serviço (fundamentação, "Agregação e interpretação sistêmica":
a média pode ocultar diferenças entre classes de serviço): cada caso tem
uma classe (tipo de item). Casos iniciais trazem a classe real; chegadas
sorteiam a classe da proporção da janela de calibração com um gerador
próprio do caso, que não altera os demais sorteios (números aleatórios
comuns preservados). Estágios podem ter curvas de permanência por classe
(`StageModel.class_km`); sem elas, a curva é comum a todas as classes.
O roteamento também pode ser por classe (`SimModel.class_routing`); onde a
classe não tem rota própria num estágio, vale a comum (`routing`).

Acoplamentos entre unidades (metodologia, "dependências de sincronização
entre objetos" no modelo conceitual), opcionais e estimados na calibração:

  * sincronização: ao iniciar uma visita a um estágio S, o caso fica
    bloqueado com probabilidade p(S, S') e espera a SAÍDA de um caso real
    (sorteado entre os ativos, não estacionados) do estágio S' — o
    bloqueador. O tempo de liberação depende do que acontece em S' (WIP,
    política, capacidade), o que acopla as decisões dos agentes;
  * pessoas compartilhadas: estágios com as mesmas pessoas cedem uma
    fração `pool_share` de seus servidores a um pool comum (`pool`). O caso
    usa o primeiro servidor livre, dedicado ou do pool; a carga de um
    estágio passa a disputar a capacidade do outro.

Os sorteios desses mecanismos usam geradores próprios do caso — números
aleatórios comuns preservados entre configurações.

Métricas por réplica (unidade estatística da análise — metodologia,
"Unidade estatística e independência das observações"): distribuição de
lead time dos casos concluídos no horizonte, espera, vazão, WIP médio no
tempo por estágio, ociosidade dos estágios finitos e casos em aberto ao fim.
"""

from __future__ import annotations

import bisect
import heapq
import copy
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import simpy

from ezekiel.data.eventlog import DONE

POLICIES = ("FIFO", "urgency", "cost-of-delay")
# Em estágios sem capacidade (Backlog), estas políticas ativam a puxada
# priorizada; FIFO mantém o atraso exógeno de cada item.
PULL_POLICIES = ("urgency", "cost-of-delay", "delivery")


def km_quantile(obs, event, entry, q: float) -> float:
    """Quantil q do lead time pelo estimador de Kaplan–Meier com censura à
    direita (casos em aberto no fim do horizonte: idade no fim) e truncamento
    à esquerda (casos já em curso no início: entram em risco na idade que
    tinham em t = 0). NaN se a sobrevivência estimada não cai até 1 − q."""
    obs = np.asarray(obs, float)
    event = np.asarray(event, bool)
    entry = np.asarray(entry, float)
    if not event.any():
        return float("nan")
    t_ev = np.unique(obs[event])
    e_sorted, o_sorted = np.sort(entry), np.sort(obs)
    at_risk = np.searchsorted(e_sorted, t_ev, side="left") - np.searchsorted(o_sorted, t_ev, side="left")
    d = np.searchsorted(np.sort(obs[event]), t_ev, side="right") - np.searchsorted(np.sort(obs[event]), t_ev, side="left")
    with np.errstate(divide="ignore", invalid="ignore"):
        surv = np.cumprod(1.0 - np.where(at_risk > 0, d / at_risk, 0.0))
    hit = np.nonzero(surv <= 1.0 - q + 1e-12)[0]
    return float(t_ev[hit[0]]) if len(hit) else float("nan")


@dataclass
class StageModel:
    name: str
    servers: int | None              # None = atraso puro (sem recurso limitante)
    km_times: list[float]            # instantes de saída (dias), crescentes
    km_surv: list[float]             # S(t) logo após cada instante (não crescente)
    service_scale: float = 1.0
    wip_limit: int | None = None     # None = sem limite (política histórica)
    policy: str = "FIFO"
    counts_as_wait: bool = False     # tempo no estágio é espera (fila de entrada)
    # Estágio com fila e serviço separados (status "Ready to X" distintos):
    # a curva KM principal é só do tempo em colunas de TRABALHO. A espera no
    # estágio tem duas componentes: EXÓGENA — atraso amostrado da curva KM
    # do tempo em colunas de fila (prioridades, lotes, bloqueios externos,
    # que a capacidade não explica), com escala calibrada — e ENDÓGENA —
    # disputa pelos servidores. Casos iniciais parados na fila há mais que
    # `queue_age_cap` dias são tratados como estacionados.
    split: bool = False
    queue_age_cap: float = math.inf
    queue_km_times: list[float] = field(default_factory=list)
    queue_km_surv: list[float] = field(default_factory=list)
    queue_scale: float = 1.0
    class_km: dict[str, tuple[list[float], list[float]]] = field(default_factory=dict)
    # Penalidade de multitarefa: no início do serviço, a duração é
    # multiplicada por 1 + κ·max(0, L/c − 1), com L = casos no estágio e c =
    # servidores. κ = 0 desliga (o WIP excedente só espera em fila).
    multitask: float = 0.0
    # Idade (dias de serviço na visita) a partir da qual o caso deixa de ocupar
    # servidor e vaga de WIP, embora siga no estágio até sair (ver
    # CalibrationSettings.release_aged). inf = ocupa até o fim.
    server_age_cap: float = math.inf
    pool: str | None = None          # pool de pessoas compartilhadas com outros estágios
    pool_share: float = 0.0          # fração dos servidores cedida ao pool

    def __post_init__(self) -> None:
        if len(self.km_times) != len(self.km_surv):
            raise ValueError(f"{self.name}: km_times e km_surv com tamanhos diferentes")

    @property
    def p_parked(self) -> float:
        """Probabilidade de um caso novo nunca sair do estágio (massa residual)."""
        return self.km_surv[-1] if self.km_surv else 1.0

    def survival(self, x: float) -> float:
        i = bisect.bisect_right(self.km_times, x / self.service_scale)
        return 1.0 if i == 0 else self.km_surv[i - 1]

    @property
    def mean_service(self) -> float:
        """Média da permanência condicionada a sair do estágio."""
        t, s = self.km_times, self.km_surv
        if not t:
            return float("nan")
        mass = np.diff(np.r_[1.0, s]) * -1.0
        tot = mass.sum()
        return float((np.asarray(t) * mass).sum() / tot) * self.service_scale if tot > 0 else float("nan")


@dataclass
class SimModel:
    stages: list[StageModel]                 # em ordem de fluxo
    arrival_rate: float                      # casos/dia
    entry_probs: dict[str, float]
    routing: dict[str, dict[str, float]]     # estágio → {próximo | DONE: prob}
    initial_cases: list[tuple] = field(default_factory=list)
    # (estágio, idade do caso, idade da visita[, serviço já decorrido,
    #  estacionado[, fila já decorrida | None se o caso está em trabalho]]),
    # em dias. Sem os campos opcionais: serviço decorrido = idade da visita.
    horizon: float = 180.0
    class_probs: dict[str, float] = field(default_factory=dict)   # classes das chegadas
    initial_classes: list[str | None] = field(default_factory=list)  # paralela a initial_cases
    classes: list[str] = field(default_factory=list)                 # classes nomeadas (resto: "Outros")
    days_per_week: float = 7.0        # 5 em tempo útil (calendário de trabalho)
    sync: dict[str, list[tuple[str, float]]] = field(default_factory=dict)  # S → [(S', p)]
    # Entregas conjuntas: cada modelo = [(estágio de entrada, defasagem em dias)]
    # das partes; chegam a joint_rate entregas/dia (além das avulsas).
    joint_templates: list[list[tuple[str, float]]] = field(default_factory=list)
    joint_rate: float = 0.0
    # Entregas em andamento no instante inicial: entrega de cada caso inicial
    # (paralela a initial_cases; None = avulso) e início de cada entrega
    # (dias, negativo = antes do horizonte).
    initial_groups: list[int | None] = field(default_factory=list)
    initial_group_t0: dict[int, float] = field(default_factory=dict)
    # Controle de liberação (baseline de filas: CONWIP / DBR): estágio → grupo;
    # um caso precisa de uma ficha do grupo para entrar nos seus estágios e a
    # devolve ao sair do grupo, ao concluir ou ao estacionar. Fichas por grupo
    # em release_limits; ordem de liberação por release_policy
    # ("FIFO" = chegada à porta, "cost-of-delay" = maior custo de atraso).
    release_groups: dict[str, str] = field(default_factory=dict)
    release_limits: dict[str, int] = field(default_factory=dict)
    release_policy: str = "FIFO"
    # Custo de atraso (banca de qualificação): peso w de cada item (custo por
    # dia em sistema, da prioridade do item). cod_probs = distribuição dos
    # pesos nas chegadas; initial_cod = peso de cada caso inicial (paralela a
    # initial_cases). Vazio = desligado (prioridade "cost-of-delay" sorteada).
    cod_probs: dict[float, float] = field(default_factory=dict)
    initial_cod: list[float] = field(default_factory=list)
    cod_base: float = 2.0
    # Ponto de compromisso (perfis com upstream, ex.: ADO): a primeira entrada
    # em um destes estágios (nome sem a equipe) separa o lead time em upstream
    # e downstream. Só registro: não altera a dinâmica nem os sorteios.
    downstream_stages: tuple[str, ...] = ()
    # Roteamento por classe (opcional): classe → {estágio → {próximo | DONE: prob}}.
    # Estágio ausente para a classe usa `routing`. Não altera a sequência de
    # sorteios (números aleatórios comuns preservados). Vazio = desligado.
    class_routing: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)

    def stage(self, name: str) -> StageModel:
        return next(s for s in self.stages if s.name == name)

    @property
    def stage_names(self) -> list[str]:
        return [s.name for s in self.stages]

    def with_assignment(self, assignment: dict[str, tuple]) -> "SimModel":
        """Cópia do modelo com (limite de WIP, política[, servidores]) por estágio."""
        m = copy.copy(self)
        m.stages = [copy.copy(s) for s in self.stages]
        for s in m.stages:
            if s.name in assignment:
                v = assignment[s.name]
                s.wip_limit, s.policy = v[0], v[1]
                if len(v) > 2 and v[2] is not None:
                    s.servers = v[2]
        return m


def _q(x: np.ndarray, q: float) -> float:
    return float(np.quantile(x, q)) if len(x) else float("nan")


@dataclass
class ReplicaResult:
    lead_times: np.ndarray
    waits: np.ndarray
    throughput_week: float
    wip_avg: dict[str, float]
    sojourn_mean: dict[str, float]
    idle: dict[str, float]
    open_at_end: int
    parked: int = 0
    stage_wait: dict[str, float] = field(default_factory=dict)  # espera média por visita
    stage_endo_wait: dict[str, float] = field(default_factory=dict)  # só disputa por servidor/vaga
    sojourn_n: dict[str, int] = field(default_factory=dict)   # visitas encerradas por estágio
    transitions: dict[str, dict[str, int]] = field(default_factory=dict)  # estágio → {próximo|DONE: n}
    rework: int = 0                  # movimentos para estágio anterior (retrabalho)
    done_times: np.ndarray = field(default_factory=lambda: np.array([]))  # instantes de conclusão
    utilization: dict[str, float] = field(default_factory=dict)  # serviço / capacidade, estágios finitos
    sync_blocks: int = 0             # visitas que esperaram por bloqueador
    sync_wait_mean: float = 0.0      # espera média por bloqueador (entre as bloqueadas)
    lead_times_by_class: dict[str, np.ndarray] = field(default_factory=dict)
    waits_by_class: dict[str, np.ndarray] = field(default_factory=dict)
    wip_by_class: dict[str, float] = field(default_factory=dict)
    joint_lead_times: np.ndarray = field(default_factory=lambda: np.array([]))  # entregas conjuntas
    joint_started: int = 0
    cod_rate: float = float("nan")         # custo de atraso por dia: Σ w·(tempo ativo no horizonte) / H
    cod_weighted_lt: float = float("nan")  # lead time médio ponderado pelo peso (conclusões)
    # Desfecho robusto à censura: quantis do lead time por Kaplan–Meier com
    # TODOS os casos do horizonte (concluídos + em aberto no fim, censurados).
    km_p50: float = float("nan")
    km_p80: float = float("nan")
    joint_km_p80: float = float("nan")
    # Lead time separado no ponto de compromisso (SimModel.downstream_stages):
    # só casos concluídos com instante de compromisso conhecido (exclui os que
    # concluíram sem passar por estágio downstream e os iniciais que já
    # estavam downstream no início do horizonte).
    upstream_lead_times: np.ndarray = field(default_factory=lambda: np.array([]))
    downstream_lead_times: np.ndarray = field(default_factory=lambda: np.array([]))
    split_on: bool = False

    def metrics_by_class(self) -> dict[str, dict[str, float]]:
        out = {}
        for c, lt in self.lead_times_by_class.items():
            has = len(lt) > 0
            w = self.waits_by_class.get(c, np.array([]))
            lt_mean = float(lt.mean()) if has else float("nan")
            wt = float(w.mean()) if has else float("nan")
            out[c] = {
                "lt_p50": float(np.quantile(lt, 0.5)) if has else float("nan"),
                "lt_p80": float(np.quantile(lt, 0.8)) if has else float("nan"),
                "lt_p90": float(np.quantile(lt, 0.9)) if has else float("nan"),
                "wt_mean": wt,
                "fe": 1.0 - wt / lt_mean if has and lt_mean > 0 else float("nan"),
                "completions": float(len(lt)),
                "wip": self.wip_by_class.get(c, 0.0),
            }
        return out

    def metrics(self) -> dict[str, float]:
        lt = self.lead_times
        has = len(lt) > 0
        lt_mean = float(lt.mean()) if has else float("nan")
        wt_mean = float(self.waits.mean()) if has else float("nan")
        return {
            "lt_mean": lt_mean,
            "lt_p50": float(np.quantile(lt, 0.5)) if has else float("nan"),
            "lt_p80": float(np.quantile(lt, 0.8)) if has else float("nan"),
            "lt_p90": float(np.quantile(lt, 0.9)) if has else float("nan"),
            "wt_mean": wt_mean,
            "fe": 1.0 - wt_mean / lt_mean if has and lt_mean > 0 else float("nan"),
            "th_week": self.throughput_week,
            "wip_total": float(sum(self.wip_avg.values())),
            "completions": float(len(lt)),
            "open_at_end": float(self.open_at_end),
            "parked": float(self.parked),
            "joint_p50": float(np.quantile(self.joint_lead_times, 0.5)) if len(self.joint_lead_times) else float("nan"),
            "joint_p80": float(np.quantile(self.joint_lead_times, 0.8)) if len(self.joint_lead_times) else float("nan"),
            "joint_completions": float(len(self.joint_lead_times)),
            "joint_started": float(self.joint_started),
            "cod_rate": float(self.cod_rate),
            "cod_weighted_lt": float(self.cod_weighted_lt),
            "lt_p50_km": float(self.km_p50),
            "lt_p80_km": float(self.km_p80),
            "joint_p80_km": float(self.joint_km_p80),
            **({"lt_up_p50": _q(self.upstream_lead_times, 0.5), "lt_up_p80": _q(self.upstream_lead_times, 0.8),
                "lt_down_p50": _q(self.downstream_lead_times, 0.5),
                "lt_down_p80": _q(self.downstream_lead_times, 0.8),
                "split_completions": float(len(self.downstream_lead_times))}
               if self.split_on else {}),
        }


# ---------------------------------------------------------------------- #
# Uma réplica
# ---------------------------------------------------------------------- #

def _draw_km(times: list[float], surv: list[float], scale: float, rng: random.Random, elapsed: float) -> float:
    """Duração restante amostrada de uma curva KM, condicionada à idade já
    decorrida; math.inf = nunca termina (caso estacionado)."""
    if not times:
        return 0.0
    i = bisect.bisect_right(times, elapsed / scale)
    s_x = 1.0 if i == 0 else surv[i - 1]
    if s_x <= 0:
        return 1e-6
    u = rng.random() * s_x
    # primeiro índice com S(t) <= u  (surv é não crescente)
    lo, hi = 0, len(surv)
    while lo < hi:
        mid = (lo + hi) // 2
        if surv[mid] <= u:
            hi = mid
        else:
            lo = mid + 1
    if lo == len(surv):
        return math.inf
    return max(times[lo] * scale - elapsed, 1e-6)


def _draw_service(st: StageModel, rng: random.Random, elapsed: float, cls: str | None = None) -> float:
    """Permanência (ou serviço, em estágios separados) restante; inf = estacionado."""
    if cls is not None and cls in st.class_km:
        t, s = st.class_km[cls]
        return _draw_km(t, s, st.service_scale, rng, elapsed)
    return _draw_km(st.km_times, st.km_surv, st.service_scale, rng, elapsed)


def run_replica(model: SimModel, seed: int) -> ReplicaResult:
    env = simpy.Environment()
    stages = {s.name: s for s in model.stages}
    order = {s.name: i for i, s in enumerate(model.stages)}

    wip_res = {n: simpy.PriorityResource(env, s.wip_limit) for n, s in stages.items() if s.wip_limit}
    pool_cap: dict[str, int] = {}
    srv_res = {}
    for n, s in stages.items():
        if not s.servers:
            continue
        k = min(s.servers, int(round(s.pool_share * s.servers))) if s.pool else 0
        if k:
            pool_cap[s.pool] = pool_cap.get(s.pool, 0) + k
        if s.servers - k > 0:
            srv_res[n] = simpy.PriorityResource(env, s.servers - k)
    pool_res = {p: simpy.PriorityResource(env, c) for p, c in pool_cap.items()}
    present: dict[str, dict[int, simpy.Event]] = {n: {} for n in stages}   # casos no estágio
    parked_ids: set[int] = set()
    sync_wait = [0.0, 0]

    routes = {
        n: (list(np.cumsum(list(r.values()))), list(r.keys()))
        for n, r in model.routing.items()
    }
    cls_routes = {
        (c, n): (list(np.cumsum(list(r.values()))), list(r.keys()))
        for c, by_stage in model.class_routing.items() for n, r in by_stage.items()
    }

    def route_table(cls: str | None, stage: str) -> tuple[list[float], list[str]]:
        return cls_routes.get((cls, stage), routes[stage])

    entry = (list(np.cumsum(list(model.entry_probs.values()))), list(model.entry_probs.keys()))

    count = {n: 0 for n in stages}
    area = {n: 0.0 for n in stages}
    last = {n: 0.0 for n in stages}
    # Ocupação dos servidores integrada no tempo (inclui serviços ainda em
    # curso no fim do horizonte).
    in_srv = {n: 0 for n in stages}
    busy = {n: 0.0 for n in stages}
    last_srv = {n: 0.0 for n in stages}
    soj_sum = {n: 0.0 for n in stages}
    soj_n = {n: 0 for n in stages}
    wait_sum = {n: 0.0 for n in stages}
    wait_n = {n: 0 for n in stages}
    endo_sum = {n: 0.0 for n in stages}
    lead_times: list[float] = []
    down_set = set(model.downstream_stages)
    is_down = {n: n.rsplit(" · ", 1)[-1] in down_set for n in stages}
    up_lt: list[float] = []
    down_lt: list[float] = []
    waits: list[float] = []
    done_at: list[float] = []
    by_cls_lt: dict[str, list[float]] = {}
    by_cls_wt: dict[str, list[float]] = {}
    cls_n: dict[str, int] = {}
    cls_area: dict[str, float] = {}
    cls_last: dict[str, float] = {}

    def bump_cls(c: str, delta: int) -> None:
        cls_area[c] = cls_area.get(c, 0.0) + cls_n.get(c, 0) * (env.now - cls_last.get(c, 0.0))
        cls_last[c] = env.now
        cls_n[c] = cls_n.get(c, 0) + delta
    trans = {n: {} for n in stages}
    rework = [0]
    started = [0]
    parked = [0]

    def bump(n: str, delta: int, cid: int | None = None) -> None:
        area[n] += count[n] * (env.now - last[n])
        last[n] = env.now
        count[n] += delta
        if cid is not None:
            if delta > 0:
                present[n][cid] = env.event()
            elif delta < 0:
                ev = present[n].pop(cid, None)
                if ev is not None and not ev.triggered:
                    ev.succeed()

    def bump_srv(n: str, delta: int) -> None:
        busy[n] += in_srv[n] * (env.now - last_srv[n])
        last_srv[n] = env.now
        in_srv[n] += delta

    def pick(table: tuple[list[float], list[str]], u: float) -> str:
        cum, keys = table
        i = bisect.bisect_left(cum, u * cum[-1])
        return keys[min(i, len(keys) - 1)]

    joint_left: dict[int, int] = {}
    joint_t0: dict[int, float] = {}
    joint_lt: list[float] = []
    joint_rows: list[tuple[float, float, float]] = []
    alive: dict[int, float] = {}                  # casos em aberto → início (para a censura)
    surv_rows: list[tuple[float, float, float]] = []   # (lead time/idade, evento, idade de entrada)

    def prio(st: StageModel, start: float, cod: float, t_arrival: float, grp: int | None = None) -> float:
        if st.policy == "urgency":
            return start
        if st.policy == "delivery":     # entrega conjunta mais antiga primeiro (avulsos: o próprio início)
            return joint_t0[grp] if grp is not None else start
        if st.policy == "cost-of-delay":
            return -cod
        return t_arrival

    rel_group = model.release_groups
    rel_n = {g: 0 for g in model.release_limits}
    rel_wait: dict[str, list] = {g: [] for g in model.release_limits}
    rel_seq = [0]

    def rel_prio(cod: float, t_gate: float) -> float:
        return -cod if model.release_policy == "cost-of-delay" else t_gate

    def take_token(g: str, pr: float, force: bool = False):
        """Ficha do grupo g: None se concedida já; senão, evento de espera."""
        if force or (rel_n[g] < model.release_limits[g] and not rel_wait[g]):
            rel_n[g] += 1
            return None
        ev = env.event()
        rel_seq[0] += 1
        heapq.heappush(rel_wait[g], (pr, rel_seq[0], ev))
        return ev

    def drop_token(tok: list) -> None:
        g = tok[0]
        if g is None:
            return
        tok[0] = None
        rel_n[g] -= 1
        while rel_wait[g] and rel_n[g] < model.release_limits[g]:
            _, _, ev = heapq.heappop(rel_wait[g])
            rel_n[g] += 1
            ev.succeed()

    cod_on = bool(getattr(model, "cod_probs", None))
    cod_table = ((list(np.cumsum(list(model.cod_probs.values()))), list(model.cod_probs.keys()))
                 if cod_on else None)
    cod_active: dict[int, tuple[float, float]] = {}
    cod_area = [0.0]
    cod_done: list[tuple[float, float]] = []      # (peso, lead time) das conclusões

    def cod_stop(cid: int) -> None:
        x = cod_active.pop(cid, None)
        if x is not None:
            cod_area[0] += x[0] * (env.now - x[1])

    pull_q: dict[str, dict[int, tuple]] = {}
    pull_seq = [0]

    def pull_slot(st_name: str, d: float):
        """Vaga de puxada: no instante sorteado, puxa o caso de maior prioridade."""
        yield env.timeout(d)
        q = pull_q.get(st_name)
        if q:
            best = min(q, key=lambda c: (q[c][0], q[c][1]))
            q.pop(best)[2].succeed()

    def case(cid: int, start: float, stage: str, stage_age: float,
             elapsed: float | None = None, parked_init: bool = False,
             queue_elapsed: float | None = 0.0, cls: str | None = None, wait0: float = 0.0,
             grp: int | None = None, w0: float | None = None):
        rng = random.Random(seed * 1_000_003 + cid)
        cod = rng.expovariate(1.0)
        if cod_on:   # gerador próprio: o sorteio acima é mantido para não deslocar os demais
            cod = w0 if w0 is not None else pick(cod_table, random.Random(seed * 9_176 + cid * 7 + 3).random())
        started[0] += 1
        alive[cid] = start
        cls = cls or "—"
        bump_cls(cls, +1)
        wait = wait0                      # espera acumulada antes do horizonte
        t_arrival = env.now - stage_age
        if parked_init:
            bump(stage, +1, cid)
            parked_ids.add(cid)
            parked[0] += 1
            yield env.event()
            return
        if cod_on:
            cod_active[cid] = (cod, env.now)
        slot = None
        stage_wait = 0.0
        stage_endo = 0.0
        tok = [None]
        if stage in rel_group:
            # casos já dentro do grupo no instante inicial ficam com a ficha
            ev = take_token(rel_group[stage], rel_prio(cod, env.now), force=cid < n_init[0])
            tok[0] = rel_group[stage]
            if ev is not None:
                t0 = env.now
                yield ev
                wait += env.now - t0
                stage_wait += env.now - t0
        if stage in wip_res:
            t0 = env.now
            slot = wip_res[stage].request(priority=prio(stages[stage], start, cod, t_arrival, grp))
            yield slot
            wait += env.now - t0
            stage_wait += env.now - t0
            stage_endo += env.now - t0
        bump(stage, +1, cid)
        t_enter = env.now - stage_age
        elapsed = stage_age if elapsed is None else elapsed
        visit_no = 0
        # Compromisso: chegada nova já downstream = agora; caso inicial já
        # downstream = desconhecido (NaN, fica fora da separação).
        commit_t = (None if not is_down.get(stage) else
                    (env.now if start >= env.now - 1e-12 and stage_age == 0 else math.nan))

        nxt_pre = None
        while True:
            st = stages[stage]
            visit_no += 1
            if model.sync and elapsed == 0 and stage in model.sync:
                srng = random.Random(seed * 104_729 + cid * 13 + visit_no)
                for blk_stage, p in model.sync[stage]:
                    if srng.random() >= p:
                        continue
                    cands = sorted(c for c in present.get(blk_stage, {}) if c != cid and c not in parked_ids)
                    if cands:
                        t0 = env.now
                        yield present[blk_stage][srng.choice(cands)]
                        wait += env.now - t0
                        stage_wait += env.now - t0
                        sync_wait[0] += env.now - t0
                        sync_wait[1] += 1
                    break
            if st.split and st.queue_km_times and queue_elapsed is not None:
                dq = _draw_km(st.queue_km_times, st.queue_km_surv, st.queue_scale, rng, queue_elapsed)
                if dq == math.inf:
                    if slot is not None:
                        wip_res[stage].release(slot)
                    drop_token(tok)
                    cod_stop(cid)
                    parked_ids.add(cid)
                    parked[0] += 1
                    yield env.event()
                    return
                yield env.timeout(dq)
                wait += dq
                stage_wait += dq
            queue_elapsed = 0.0
            d = _draw_service(st, rng, elapsed, cls)
            if d == math.inf and not (st.servers and elapsed < st.server_age_cap < math.inf):
                # Estacionado: continua no estágio (WIP), sem servidor/vaga.
                if slot is not None:
                    wip_res[stage].release(slot)
                drop_token(tok)
                cod_stop(cid)
                parked_ids.add(cid)
                parked[0] += 1
                yield env.event()
                return
            # parte da permanência que ocupa servidor (o resto é envelhecimento)
            hold = min(d, max(st.server_age_cap - elapsed, 0.0))
            if st.servers and hold > 0:
                t0 = env.now
                pr = prio(st, start, cod, t_arrival, grp)
                reqs = [(r, r.request(priority=pr)) for r in
                        (srv_res.get(stage), pool_res.get(st.pool) if st.pool else None) if r is not None]
                if len(reqs) == 1:
                    res, req = reqs[0]
                    yield req
                else:   # primeiro servidor livre: dedicado ou do pool compartilhado
                    got = yield simpy.AnyOf(env, [q for _, q in reqs])
                    res, req = next((r, q) for r, q in reqs if q in got)
                    for r, q in reqs:
                        if q is not req:
                            if q.triggered:
                                r.release(q)
                            else:
                                q.cancel()
                if st.multitask > 0:
                    d *= 1.0 + st.multitask * max(0.0, count[stage] / st.servers - 1.0)
                    hold = min(d, st.server_age_cap - elapsed)
                wait += env.now - t0
                stage_wait += env.now - t0
                stage_endo += env.now - t0
                bump_srv(stage, +1)
                yield env.timeout(hold)
                bump_srv(stage, -1)
                res.release(req)
                if d > hold:
                    if d == math.inf:   # estacionado: ativo só até o corte de idade
                        if slot is not None:
                            wip_res[stage].release(slot)
                        drop_token(tok)
                        cod_stop(cid)
                        parked_ids.add(cid)
                        parked[0] += 1
                        yield env.event()
                        return
                    if slot is not None:
                        wip_res[stage].release(slot)
                        slot = None
                    yield env.timeout(d - hold)
            else:
                if st.servers and slot is not None:   # já entrou envelhecido
                    wip_res[stage].release(slot)
                    slot = None
                if not st.servers and st.policy in PULL_POLICIES:
                    # Puxada do backlog como decisão: o destino é sorteado já
                    # (mesma sequência de sorteios); se for estágio de trabalho,
                    # o caso entra na fila de puxada e o instante sorteado vira
                    # uma VAGA de puxada da equipe, que leva o caso de maior
                    # prioridade da fila — conserva o número e os instantes de
                    # puxada, muda só a ordem.
                    nxt_pre = pick(route_table(cls, stage), rng.random()) if stage in routes else DONE
                    if nxt_pre in stages and stages[nxt_pre].servers:
                        ev = env.event()
                        pull_seq[0] += 1
                        pull_q.setdefault(stage, {})[cid] = (prio(st, start, cod, t_arrival, grp), pull_seq[0], ev)
                        env.process(pull_slot(stage, d))
                        t0 = env.now
                        yield ev
                        if st.counts_as_wait:
                            wait += env.now - t0
                    else:
                        yield env.timeout(d)
                        if st.counts_as_wait:
                            wait += d
                else:
                    yield env.timeout(d)
                    if st.counts_as_wait:
                        wait += d
            elapsed = 0.0

            nxt = nxt_pre if nxt_pre is not None else (pick(route_table(cls, stage), rng.random()) if stage in routes else DONE)
            nxt_pre = None
            if nxt not in stages:
                nxt = DONE
            trans[stage][nxt] = trans[stage].get(nxt, 0) + 1
            if nxt != DONE and order[nxt] < order[stage]:
                rework[0] += 1

            if nxt == DONE:
                if slot is not None:
                    wip_res[stage].release(slot)
                bump(stage, -1, cid)
                soj_sum[stage] += env.now - t_enter
                soj_n[stage] += 1
                wait_sum[stage] += stage_wait
                endo_sum[stage] += stage_endo
                wait_n[stage] += 1
                lead_times.append(env.now - start)
                if commit_t is not None and not math.isnan(commit_t):
                    up_lt.append(commit_t - start)
                    down_lt.append(env.now - commit_t)
                alive.pop(cid, None)
                surv_rows.append((env.now - start, 1.0, max(0.0, -start)))
                waits.append(wait)
                done_at.append(env.now)
                by_cls_lt.setdefault(cls, []).append(env.now - start)
                by_cls_wt.setdefault(cls, []).append(wait)
                bump_cls(cls, -1)
                drop_token(tok)
                if cod_on:
                    cod_stop(cid)
                    cod_done.append((cod, env.now - start))
                if grp is not None:
                    joint_left[grp] -= 1
                    if joint_left[grp] == 0:
                        joint_lt.append(env.now - joint_t0[grp])
                        joint_rows.append((env.now - joint_t0[grp], 1.0, max(0.0, -joint_t0[grp])))
                return

            wait_sum[stage] += stage_wait
            endo_sum[stage] += stage_endo
            wait_n[stage] += 1
            stage_wait = 0.0
            stage_endo = 0.0
            g_next = rel_group.get(nxt)
            if tok[0] is not None and tok[0] != g_next:
                drop_token(tok)
            if g_next is not None and tok[0] is None:
                ev = take_token(g_next, rel_prio(cod, env.now))
                tok[0] = g_next
                if ev is not None:        # espera na porta: continua no estágio atual
                    t0 = env.now
                    yield ev
                    wait += env.now - t0
                    stage_wait += env.now - t0
            t_next = env.now
            new_slot = None
            if nxt in wip_res:
                forward = order[nxt] > order[stage]
                if not forward:
                    if slot is not None:
                        wip_res[stage].release(slot)
                    bump(stage, -1, cid)
                    soj_sum[stage] += env.now - t_enter
                    soj_n[stage] += 1
                t0 = env.now
                new_slot = wip_res[nxt].request(priority=prio(stages[nxt], start, cod, t_next, grp))
                yield new_slot
                wait += env.now - t0
                stage_wait += env.now - t0   # espera por vaga conta para o estágio de destino
                stage_endo += env.now - t0
                if forward:
                    if slot is not None:
                        wip_res[stage].release(slot)
                    bump(stage, -1, cid)
                    soj_sum[stage] += env.now - t_enter
                    soj_n[stage] += 1
            else:
                if slot is not None:
                    wip_res[stage].release(slot)
                bump(stage, -1, cid)
                soj_sum[stage] += env.now - t_enter
                soj_n[stage] += 1

            bump(nxt, +1, cid)
            if commit_t is None and is_down.get(nxt):
                commit_t = t_next      # pedido de entrada (a espera por vaga já é downstream)
            stage, slot, t_enter, t_arrival = nxt, new_slot, env.now, t_next

    def arrivals():
        rng = random.Random(seed)
        cid = len(model.initial_cases)
        while True:
            yield env.timeout(rng.expovariate(model.arrival_rate))
            cls = None
            if classes:
                # gerador próprio: não altera chegadas nem os sorteios do caso
                cls = pick(classes, random.Random(seed * 7_919 + cid * 31 + 17).random())
            env.process(case(cid, env.now, pick(entry, rng.random()), 0.0, cls=cls))
            cid += 1

    def joint_arrivals():
        # gerador e identificadores próprios: não alteram as chegadas avulsas
        rng = random.Random(seed * 2_654_435 + 11)
        gid, cid = 0, 50_000_000
        while True:
            yield env.timeout(rng.expovariate(model.joint_rate))
            tpl = model.joint_templates[rng.randrange(len(model.joint_templates))]
            parts = [(st, off) for st, off in tpl if st in stages]
            if not parts:
                continue
            joint_t0[gid], joint_left[gid] = env.now, len(parts)
            for st, off in parts:
                cls = pick(classes, random.Random(seed * 7_919 + cid * 31 + 17).random()) if classes else None
                env.process(delayed_case(off, cid, st, cls, gid))
                cid += 1
            gid += 1

    def delayed_case(off: float, cid: int, st: str, cls: str | None, gid: int):
        if off > 0:
            yield env.timeout(off)
        yield env.process(case(cid, env.now, st, 0.0, cls=cls, grp=gid))

    # Casos iniciais: os mais antigos no estágio primeiro (FIFO consistente).
    def _norm(c: tuple) -> tuple:
        c = tuple(c)
        if len(c) == 3:
            c = c + (c[2], False)
        if len(c) == 5:
            c = c + (None,)   # sem informação de fila: caso em trabalho
        if len(c) == 6:
            c = c + (0.0,)    # sem espera acumulada
        return c

    classes = ((list(np.cumsum(list(model.class_probs.values()))), list(model.class_probs.keys()))
               if model.class_probs else None)
    init_cls = list(model.initial_classes) + [None] * (len(model.initial_cases) - len(model.initial_classes))
    n_init = [0]
    init_grp = list(model.initial_groups) + [None] * (len(model.initial_cases) - len(model.initial_groups))
    init_w = list(getattr(model, "initial_cod", []))
    init_w += [None] * (len(model.initial_cases) - len(init_w))
    init = sorted(((_norm(c), k, g, w) for c, k, g, w in zip(model.initial_cases, init_cls, init_grp, init_w)
                   if c[0] in stages), key=lambda x: -x[0][2])
    n_init[0] = len(init)
    for _, _, g, _ in init:
        if g is not None:
            gid = 10_000_000 + g
            joint_t0[gid] = model.initial_group_t0[g]
            joint_left[gid] = joint_left.get(gid, 0) + 1
    for cid, ((stage, case_age, stage_age, elapsed, parked_init, q_el, w0), k, g, w) in enumerate(init):
        env.process(case(cid, -case_age, stage, stage_age, elapsed, parked_init, q_el, cls=k, wait0=w0,
                         grp=None if g is None else 10_000_000 + g, w0=w))
    if model.arrival_rate > 0:
        env.process(arrivals())
    if model.joint_rate > 0 and model.joint_templates:
        env.process(joint_arrivals())

    env.run(until=model.horizon)
    for n in stages:
        bump(n, 0)
        bump_srv(n, 0)
    for c in list(cls_n):
        bump_cls(c, 0)
    for c in list(cod_active):
        cod_stop(c)

    H = model.horizon
    # Itens estacionados (sorteados como nunca concluídos: abandono) ficam fora,
    # como no custo de atraso; os demais em aberto entram censurados.
    for c, st0 in alive.items():
        if c not in parked_ids:
            surv_rows.append((H - st0, 0.0, max(0.0, -st0)))
    sr = np.asarray(surv_rows, float).reshape(-1, 3)
    km50 = km_quantile(sr[:, 0], sr[:, 1] > 0, sr[:, 2], 0.5)
    km80 = km_quantile(sr[:, 0], sr[:, 1] > 0, sr[:, 2], 0.8)
    jrows = [(H - joint_t0[g], 0.0, max(0.0, -joint_t0[g])) for g in joint_t0 if joint_left.get(g, 0) > 0]
    jk = float("nan")
    if joint_lt:
        jt = np.asarray(joint_rows + jrows, float)
        jk = km_quantile(jt[:, 0], jt[:, 1] > 0, jt[:, 2], 0.8)
    return ReplicaResult(
        lead_times=np.asarray(lead_times, dtype=float),
        waits=np.asarray(waits, dtype=float),
        throughput_week=len(lead_times) / (H / model.days_per_week),
        wip_avg={n: area[n] / H for n in stages},
        sojourn_mean={n: soj_sum[n] / soj_n[n] for n in stages if soj_n[n]},
        idle={n: 1.0 - min(busy[n] / (stages[n].servers * H), 1.0) for n in stages if stages[n].servers},
        open_at_end=started[0] - len(lead_times),
        parked=parked[0],
        stage_wait={n: wait_sum[n] / wait_n[n] for n in stages if wait_n[n]},
        stage_endo_wait={n: endo_sum[n] / wait_n[n] for n in stages if wait_n[n]},
        sojourn_n={n: soj_n[n] for n in stages},
        transitions=trans,
        rework=rework[0],
        done_times=np.asarray(done_at, dtype=float),
        utilization={n: min(busy[n] / (stages[n].servers * H), 1.0) for n in stages if stages[n].servers},
        sync_blocks=sync_wait[1],
        sync_wait_mean=sync_wait[0] / sync_wait[1] if sync_wait[1] else 0.0,
        lead_times_by_class={c: np.asarray(v, float) for c, v in by_cls_lt.items()},
        waits_by_class={c: np.asarray(v, float) for c, v in by_cls_wt.items()},
        wip_by_class={c: a / H for c, a in cls_area.items()},
        joint_lead_times=np.asarray(joint_lt, dtype=float),
        joint_started=len(joint_t0),
        cod_rate=cod_area[0] / model.horizon if cod_on else float("nan"),
        km_p50=km50, km_p80=km80, joint_km_p80=jk,
        upstream_lead_times=np.asarray(up_lt, dtype=float),
        downstream_lead_times=np.asarray(down_lt, dtype=float),
        split_on=bool(down_set),
        cod_weighted_lt=(sum(w * lt for w, lt in cod_done) / sum(w for w, _ in cod_done)
                         if cod_done else float("nan")),
    )


def _run_job(args: tuple[SimModel, int]) -> ReplicaResult:
    model, seed = args
    return run_replica(model, seed)


# ---------------------------------------------------------------------- #
# Execução em lote (paralela)
# ---------------------------------------------------------------------- #

class Simulator:
    """Executa réplicas em paralelo. Use como context manager."""

    def __init__(self, n_jobs: int | None = None) -> None:
        self.n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
        self._pool: ProcessPoolExecutor | None = None

    def __enter__(self) -> "Simulator":
        if self.n_jobs > 1:
            self._pool = ProcessPoolExecutor(max_workers=self.n_jobs)
        return self

    def __exit__(self, *exc) -> None:
        if self._pool:
            self._pool.shutdown()
            self._pool = None

    def run_batch(self, jobs: list[tuple[SimModel, int]]) -> list[ReplicaResult]:
        if self._pool is None:
            return [_run_job(j) for j in jobs]
        chunk = max(1, len(jobs) // (self.n_jobs * 4))
        return list(self._pool.map(_run_job, jobs, chunksize=chunk))

    def run(self, model: SimModel, seeds: list[int]) -> list[ReplicaResult]:
        return self.run_batch([(model, s) for s in seeds])

    def run_many(
        self, models: list[SimModel], seeds: list[int]
    ) -> list[list[ReplicaResult]]:
        """Roda vários modelos com as mesmas sementes (números aleatórios comuns)."""
        flat = self.run_batch([(m, s) for m in models for s in seeds])
        k = len(seeds)
        return [flat[i * k:(i + 1) * k] for i in range(len(models))]


def mean_metrics(results: list[ReplicaResult]) -> dict[str, float]:
    """Média, entre réplicas, das métricas-resumo de cada réplica."""
    rows = [r.metrics() for r in results]
    return {k: float(np.nanmean([row[k] for row in rows])) for k in rows[0]}
