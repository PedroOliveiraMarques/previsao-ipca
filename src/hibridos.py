"""Modelos híbridos: o modelo estatístico mais a informação que o mercado e o
IBGE já têm na data da previsão (notebook 07).

Dois momentos de previsão, com informação diferente em cada um:

- **Dia 15 do mês seguinte à origem** (o mesmo dos outros notebooks): já saiu o
  IPCA da origem t; a pesquisa Focus até essa data tem a expectativa para t+1..t+6.
  O IPCA-15 de t+1 ainda não saiu (o IBGE divulga por volta do dia 25).
- **Dia 28 do mês seguinte** (previsão de fim de mês): além disso, já saiu o
  IPCA-15 de t+1 — a prévia, que cobre do dia 16 de t ao dia 15 de t+1 — e o
  Focus foi atualizado com ela.

As variáveis ficam numa tabela com uma linha por origem e colunas
``<nome>_h<k>`` (ver ``extras_do_horizonte`` em src/features.py). O backtest
corta essa tabela na origem, então o modelo só vê o que se sabia nela.
"""
import numpy as np
import pandas as pd

from src.avaliacao import HORIZONTE_MAX
from src.modelos import _direto, _ridge

DIA_ATUAL = 15
DIA_FIM_DO_MES = 28


def focus_por_origem(focus: pd.DataFrame, origens, dia: int, horizonte: int = HORIZONTE_MAX) -> pd.DataFrame:
    """Expectativa do Focus (mediana), na data limite de cada origem, para os
    ``horizonte`` meses seguintes: colunas focus_h1..focus_h<horizonte>.
    A data limite é o dia ``dia`` do mês seguinte à origem."""
    datas = np.sort(focus["data_pesquisa"].unique())
    por_data = {d: g.set_index("mes_referencia")["mediana"] for d, g in focus.groupby("data_pesquisa")}
    linhas = {}
    for origem in pd.DatetimeIndex(origens):
        limite = origem + pd.DateOffset(months=1, days=dia - 1)
        n = np.searchsorted(datas, np.datetime64(limite), side="right")
        if n == 0:
            continue
        retrato = por_data[pd.Timestamp(datas[n - 1])]
        alvos = pd.date_range(origem, periods=horizonte + 1, freq="MS")[1:]
        linhas[origem] = {f"focus_h{k}": retrato.get(alvo, np.nan) for k, alvo in enumerate(alvos, start=1)}
    tabela = pd.DataFrame.from_dict(linhas, orient="index")
    tabela.index.name = "data"
    return tabela


def ipca15_por_origem(ipca15: pd.Series, origens, horizonte: int = HORIZONTE_MAX) -> pd.DataFrame:
    """IPCA-15 do mês seguinte à origem (conhecido no fim desse mês), repetido
    em todos os horizontes: colunas ipca15_h1..ipca15_h<horizonte>."""
    origens = pd.DatetimeIndex(origens)
    proximo = ipca15.reindex(origens + pd.DateOffset(months=1)).to_numpy()
    tabela = pd.DataFrame({f"ipca15_h{k}": proximo for k in range(1, horizonte + 1)}, index=origens)
    tabela.index.name = "data"
    return tabela


def ridge_com_extras(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """Ridge com as defasagens do IPCA, o mês do alvo e as variáveis por
    horizonte de ``X`` (Focus e/ou IPCA-15). Sem Selic e câmbio: o notebook 05
    mostrou que não ajudam de forma consistente."""
    return _direto(_ridge, y, h, extras=X)


def focus_como_previsao(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """A expectativa do Focus na data da origem (colunas focus_h1..h<h> de X)."""
    return X[[f"focus_h{k}" for k in range(1, h + 1)]].iloc[-1].to_numpy()


def ipca15_como_previsao(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """Usa a prévia como previsão do mês seguinte (e repete nos outros horizontes)."""
    return np.repeat(X["ipca15_h1"].iloc[-1], h)
