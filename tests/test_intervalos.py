"""Intervalos empíricos: sem vazamento e com a avaliação certa."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.intervalos import avaliar_intervalos, intervalos_empiricos, limites_futuros


def _previsoes(n=60, semente=0):
    rng = np.random.default_rng(semente)
    origens = pd.date_range("2015-01-01", periods=n, freq="MS")
    real = rng.normal(0.4, 0.3, n)
    previsto = real + rng.normal(0, 0.2, n)
    return pd.DataFrame({"origem": origens, "alvo": origens + pd.DateOffset(months=1), "h": 1,
                         "previsto": previsto, "real": real, "modelo": "M", "erro": previsto - real})


def test_intervalo_nao_usa_erros_do_futuro():
    base = _previsoes()
    origem = base["origem"].iloc[40]
    alterado = base.copy()
    depois = alterado["alvo"] > origem
    alterado.loc[depois, "erro"] = 99.0  # erros que ainda não eram conhecidos na origem
    a = intervalos_empiricos(base, minimo=10).set_index("origem").loc[origem, ["inf", "sup"]]
    b = intervalos_empiricos(alterado, minimo=10).set_index("origem").loc[origem, ["inf", "sup"]]
    pd.testing.assert_series_equal(a, b)


def test_sem_erros_suficientes_nao_ha_intervalo():
    com = intervalos_empiricos(_previsoes(), minimo=24)
    assert com["inf"].iloc[:24].isna().all()  # a origem i conhece i erros
    assert com["inf"].iloc[25:].notna().all()


def test_avaliacao_cobertura_e_penalidade():
    d = pd.DataFrame({"modelo": "M", "h": 1, "inf": [0.0, 0.0], "sup": [1.0, 1.0], "real": [0.5, 1.5]})
    r = avaliar_intervalos(d, nivel=0.8).iloc[0]
    assert r["cobertura"] == 0.5
    assert r["largura"] == 1.0
    assert r["score"] == pytest.approx((1.0 + (1.0 + 2 / 0.2 * 0.5)) / 2)  # 2º caiu 0,5 acima


def test_limites_futuros_usam_so_erros_conhecidos():
    historico = _previsoes()
    origem = historico["alvo"].iloc[29]  # conhece 30 erros
    nova = pd.DataFrame({"origem": [origem], "alvo": [origem + pd.DateOffset(months=1)], "h": [1],
                         "modelo": ["M"], "previsto": [0.5]})
    esperado = historico.loc[historico["alvo"] <= origem, "erro"]
    r = limites_futuros(nova, historico).iloc[0]
    assert r["inf"] == pytest.approx(0.5 - esperado.quantile(0.9))
    assert r["sup"] == pytest.approx(0.5 - esperado.quantile(0.1))
