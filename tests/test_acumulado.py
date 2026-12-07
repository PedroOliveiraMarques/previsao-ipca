"""IPCA acumulado em 12 meses a partir das previsões mensais."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.acumulado import acumulado_12m_observado, previsoes_12m

Y = pd.Series(0.5, index=pd.date_range("2020-01-01", periods=30, freq="MS"))


def _previsoes(origem, valores, modelo="M"):
    origem = pd.Timestamp(origem)
    alvos = pd.date_range(origem, periods=len(valores) + 1, freq="MS")[1:]
    return pd.DataFrame({"origem": origem, "alvo": alvos, "h": range(1, len(valores) + 1),
                         "previsto": valores, "modelo": modelo})


def test_previsao_perfeita_reproduz_o_observado():
    origem = Y.index[20]
    perfeita = _previsoes(origem, Y.loc[origem:].iloc[1:7].tolist())
    r = previsoes_12m(perfeita, Y)
    assert r["erro"].abs().max() == pytest.approx(0, abs=1e-12)
    assert r["previsto"].iloc[0] == pytest.approx(acumulado_12m_observado(Y).loc[origem + pd.DateOffset(months=1)])


def test_combina_meses_conhecidos_e_previstos():
    origem = Y.index[20]
    r = previsoes_12m(_previsoes(origem, [1.0, 2.0]), Y)
    esperado_h2 = (1.005 ** 10 * 1.01 * 1.02 - 1) * 100
    assert r.loc[r["h"] == 2, "previsto"].iloc[0] == pytest.approx(esperado_h2)


def test_horizonte_faltando_nao_gera_acumulado():
    p = _previsoes(Y.index[20], [0.5, 0.5, 0.5])
    r = previsoes_12m(p[p["h"] != 2], Y)  # sem h=2, o h=3 não pode ser calculado
    assert r["h"].tolist() == [1]


def test_sem_12_meses_de_historia_fica_nan():
    r = previsoes_12m(_previsoes(Y.index[5], [0.5]), Y)
    assert np.isnan(r["previsto"].iloc[0])
