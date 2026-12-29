"""_summ: réplicas sem P80 recebem valor pessimista em vez de sair da média."""
import math
from types import SimpleNamespace

from ezekiel.dcop.costs import _summ


def _rep(p80, p80_km):
    m = {"wt_mean": 1.0, "th_week": 2.0, "lt_p80": p80, "lt_p80_km": p80_km,
         "joint_p80": math.nan, "joint_completions": 0.0, "cod_rate": math.nan}
    return SimpleNamespace(metrics=lambda: m, wip_avg={"A": 1.0}, idle={"A": 0.0},
                           sojourn_mean={"A": 1.0}, sojourn_n={"A": 1})


def test_sem_falta_igual_a_media():
    s = _summ([_rep(10.0, 12.0), _rep(20.0, 14.0)])
    assert s["lt_p80"] == 15.0 and s["lt_p80_km"] == 13.0
    assert s["lt_p80_missing"] == 0 and s["lt_p80_km_missing"] == 0


def test_falta_imputada_com_referencia():
    # referência 10 → imputação 2 × 10 = 20 (maior que o máximo observado, 12)
    s = _summ([_rep(12.0, 12.0), _rep(math.nan, math.nan)], {"lt_p80": 10.0, "lt_p80_km": 10.0})
    assert s["lt_p80"] == 16.0 and s["lt_p80_km"] == 16.0
    assert s["lt_p80_missing"] == 1


def test_falta_imputada_no_minimo_o_maior_observado():
    s = _summ([_rep(30.0, 30.0), _rep(math.nan, math.nan)], {"lt_p80": 10.0, "lt_p80_km": 10.0})
    assert s["lt_p80"] == 30.0


def test_falta_nao_favorece_a_opcao():
    # antes: a média ignorava a réplica sem P80 e dava 12 (melhor que a referência)
    s = _summ([_rep(12.0, 12.0), _rep(math.nan, math.nan)], {"lt_p80": 12.0, "lt_p80_km": 12.0})
    assert s["lt_p80"] > 12.0


def test_sem_referencia_usa_a_propria_media():
    s = _summ([_rep(10.0, 10.0), _rep(math.nan, math.nan)])
    assert s["lt_p80"] == 15.0          # imputação 2 × 10 = 20


def test_tudo_ausente():
    assert math.isnan(_summ([_rep(math.nan, math.nan)])["lt_p80"])
    assert _summ([_rep(math.nan, math.nan)], {"lt_p80": 5.0, "lt_p80_km": 5.0})["lt_p80"] == 10.0
