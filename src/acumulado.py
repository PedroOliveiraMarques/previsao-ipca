"""IPCA acumulado em 12 meses a partir das previsões mensais.

É o número que o Banco Central (meta de inflação), a imprensa e o Focus anual
usam. Na origem t, o acumulado em 12 meses que termina em t + h junta os
12 - h meses já conhecidos (de t + h - 11 até t) com as previsões de t + 1 a
t + h do mesmo modelo, feitas na mesma origem:

    (1 + IPCA_12m) = prod(1 + IPCA conhecido) * prod(1 + IPCA previsto)

Nada além do que se sabia em t entra no cálculo.
"""
import numpy as np
import pandas as pd

# Meta de inflação contínua desde 2025: 3%, com tolerância de 1,5 p.p.
META = 3.0
TOLERANCIA = 1.5
# Metas anuais do Conselho Monetário Nacional antes disso: ano -> (centro, tolerância), em %.
METAS_ANUAIS = {2015: (4.5, 2.0), 2016: (4.5, 2.0), 2017: (4.5, 1.5), 2018: (4.5, 1.5), 2019: (4.25, 1.5),
                2020: (4.0, 1.5), 2021: (3.75, 1.5), 2022: (3.5, 1.5), 2023: (3.25, 1.5), 2024: (3.0, 1.5)}


def meta_por_mes(indice: pd.DatetimeIndex) -> pd.DataFrame:
    """Centro, piso e teto da meta vigente em cada mês."""
    centro, tolerancia = zip(*[METAS_ANUAIS.get(d.year, (META, TOLERANCIA)) for d in indice])
    centro, tolerancia = np.array(centro), np.array(tolerancia)
    return pd.DataFrame({"centro": centro, "piso": centro - tolerancia, "teto": centro + tolerancia}, index=indice)


def acumulado_12m_observado(y: pd.Series) -> pd.Series:
    """IPCA acumulado nos 12 meses terminados em cada mês (%)."""
    return ((1 + y / 100).rolling(12).apply(np.prod, raw=True) - 1) * 100


def previsoes_12m(previsoes: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Converte previsões mensais (colunas origem, alvo, h, previsto, modelo)
    em previsões do acumulado em 12 meses terminado em ``alvo``.

    Exige as previsões de todos os horizontes de 1 a h na mesma origem; o
    real (``real``/``erro``) só aparece quando os 12 meses já são conhecidos."""
    fator = 1 + y / 100
    d = previsoes.sort_values(["modelo", "origem", "h"]).copy()
    d["fator_previsto"] = d.groupby(["modelo", "origem"])["previsto"].transform(
        lambda p: (1 + p / 100).cumprod())
    # horizontes faltando quebram a sequência: só vale se h == número de previsões até ele
    d["completo"] = d.groupby(["modelo", "origem"]).cumcount() + 1 == d["h"]

    def conhecido(origem, h):
        meses = fator.loc[:origem].iloc[-(12 - h):] if h < 12 else fator.iloc[:0]
        return meses.prod() if len(meses) == 12 - h else np.nan

    chaves = d[["origem", "h"]].drop_duplicates()
    chaves["fator_conhecido"] = [conhecido(o, h) for o, h in zip(chaves["origem"], chaves["h"])]
    d = d.merge(chaves, on=["origem", "h"])
    d = d[d["completo"]]
    real_12m = acumulado_12m_observado(y)
    resultado = d.assign(
        previsto=(d["fator_conhecido"] * d["fator_previsto"] - 1) * 100,
        real=d["alvo"].map(real_12m),
    )
    resultado["erro"] = resultado["previsto"] - resultado["real"]
    colunas = [c for c in ["origem", "alvo", "h", "previsto", "real", "modelo", "erro", "registrado_em"]
               if c in resultado]
    return resultado[colunas].sort_values(["modelo", "origem", "h"]).reset_index(drop=True)
