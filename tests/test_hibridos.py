"""Variáveis dos modelos híbridos: só o que se sabia na data da previsão."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.hibridos import focus_por_origem, ipca15_por_origem


def _focus():
    """Uma pesquisa por dia, com a mediana = dia do mês, para os 8 meses seguintes."""
    linhas = []
    for data in pd.date_range("2020-01-01", "2020-06-30", freq="D"):
        for k in range(8):
            linhas.append((data, data.to_period("M").to_timestamp() + pd.DateOffset(months=k), float(data.day)))
    return pd.DataFrame(linhas, columns=["data_pesquisa", "mes_referencia", "mediana"])


def test_focus_usa_a_ultima_pesquisa_ate_o_dia_limite():
    tabela = focus_por_origem(_focus(), [pd.Timestamp("2020-02-01")], dia=15, horizonte=3)
    # origem 02/2020 -> pesquisa de 15/03/2020; focus_h1 é a expectativa para 03/2020
    assert tabela.loc["2020-02-01"].tolist() == [15.0, 15.0, 15.0]


def test_focus_ignora_pesquisas_depois_do_limite():
    focus = _focus()
    alterado = focus.copy()
    alterado.loc[alterado["data_pesquisa"] > "2020-03-15", "mediana"] = 99.0
    origem = [pd.Timestamp("2020-02-01")]
    pd.testing.assert_frame_equal(focus_por_origem(focus, origem, 15), focus_por_origem(alterado, origem, 15))


def test_ipca15_e_o_do_mes_seguinte_a_origem():
    ipca15 = pd.Series([0.1, 0.2, 0.3], index=pd.date_range("2020-01-01", periods=3, freq="MS"))
    tabela = ipca15_por_origem(ipca15, ipca15.index, horizonte=2)
    assert tabela.loc["2020-01-01"].tolist() == [0.2, 0.2]
    assert np.isnan(tabela.loc["2020-03-01", "ipca15_h1"])  # o de 04/2020 ainda não existe
