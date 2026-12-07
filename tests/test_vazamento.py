"""Nenhum modelo pode usar dados posteriores à origem da previsão.

Troca todos os dados depois de uma origem por ruído e confere que as
previsões feitas naquela origem não mudam.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.avaliacao import backtest
from src.coleta import carregar_series
from src.features import macro_defasadas, macro_estacionarias
from src.modelos import BASELINES, CLASSICOS, ML

ORIGEM = pd.Timestamp("2020-06-01")
MODELOS = {**BASELINES, **CLASSICOS, **ML}


@pytest.mark.parametrize("nome", list(MODELOS))
def test_previsao_nao_depende_do_futuro(nome):
    modelo = MODELOS[nome]
    # os clássicos recebem a macro defasada em 6 meses; os de ML, a macro até a origem
    exogenas = macro_estacionarias if nome in ML else macro_defasadas
    df = carregar_series()
    alterado = df.copy()
    depois = alterado.index > ORIGEM
    alterado.loc[depois] = np.random.default_rng(0).normal(5, 3, size=(depois.sum(), df.shape[1]))

    def previsoes(dados):
        p = backtest(dados["ipca"], modelo, X=exogenas(dados), primeira_origem=ORIGEM, ultima_origem=ORIGEM)
        return p.loc[p["origem"] == ORIGEM, "previsto"].to_numpy()

    np.testing.assert_allclose(previsoes(df), previsoes(alterado))


def test_janela_movel_treina_so_com_os_ultimos_meses():
    vistos = []

    def espiao(y, h, X=None, X_futuro=None):
        vistos.append((y.index[0], y.index[-1], len(y), None if X is None else (X.index[0], X.index[-1])))
        return np.zeros(h)

    df = carregar_series()
    backtest(df["ipca"], espiao, X=macro_defasadas(df), primeira_origem=ORIGEM, ultima_origem=ORIGEM, janela=120)
    inicio, fim, n, (x_inicio, x_fim) = vistos[0]
    assert (n, fim) == (120, ORIGEM)
    assert (x_inicio, x_fim) == (inicio, fim)  # X no mesmo período de y
