"""Testes de robustez: as conclusões dependem de escolhas arbitrárias?

Cada cenário muda uma escolha do backtest original e roda de novo os modelos
principais. Os cenários que só mudam o período avaliado não precisam rodar
nada: filtram o backtest original.

Uso: ``rodar_cenarios()`` (paralelo, ~3 min) e grava data/processed/robustez.csv.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src.avaliacao import rodar_modelos
from src.coleta import carregar_series
from src.features import macro_estacionarias
from src.modelos import ML, criar_lightgbm, ingenuo, media_historica, sarima
from src.resultados import PROCESSADOS, carregar_backtest

ARQUIVO = PROCESSADOS / "robustez.csv"
MODELOS = ["Ingênuo", "Média histórica", "SARIMA", "Ridge", "Ridge + macro", "LightGBM", "LightGBM + macro"]

# Cenários que exigem rodar o backtest de novo: (argumentos do backtest, ajustes do LightGBM)
CENARIOS = {
    "Janela móvel de 10 anos": (dict(janela=120), None),
    "Treino desde 2008": (dict(inicio_treino="2008-01-01"), None),
    "LightGBM mais raso": ({}, dict(max_depth=2, num_leaves=4)),
    "LightGBM mais fundo": ({}, dict(max_depth=5, num_leaves=24, min_child_samples=8)),
    "LightGBM com mais árvores": ({}, dict(n_estimators=800, learning_rate=0.015)),
}
# Cenários que só mudam os meses avaliados (filtram o backtest original)
FILTROS = {
    "Teste a partir de 2018": lambda d: d["alvo"].dt.year >= 2018,
    "Sem 2020–23 no teste": lambda d: ~d["alvo"].dt.year.between(2020, 2023),
}


def _rodar(cenario: str) -> pd.DataFrame:
    argumentos, ajustes = CENARIOS[cenario]
    df = carregar_series()
    if ajustes is None:
        base = rodar_modelos(df["ipca"], {"Ingênuo": ingenuo, "Média histórica": media_historica, "SARIMA": sarima},
                             **argumentos)
        ml = rodar_modelos(df["ipca"], ML, X=macro_estacionarias(df), **argumentos)
        previsoes = pd.concat([base, ml])
    else:  # só o LightGBM muda; o resto vem do backtest original
        modelos = {"LightGBM": criar_lightgbm(False, **ajustes), "LightGBM + macro": criar_lightgbm(True, **ajustes)}
        previsoes = rodar_modelos(df["ipca"], modelos, X=macro_estacionarias(df), **argumentos)
    return previsoes.assign(cenario=cenario)


def rodar_cenarios(processos: int = len(CENARIOS)) -> pd.DataFrame:
    """Roda os cenários em paralelo e grava ``ARQUIVO``. Cada processo usa uma
    thread só (numpy/LightGBM), para não disputarem os núcleos."""
    for variavel in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variavel, "1")
    with ProcessPoolExecutor(processos) as executor:
        resultado = pd.concat(executor.map(_rodar, CENARIOS), ignore_index=True)
    resultado.to_csv(ARQUIVO, index=False, date_format="%Y-%m-%d")
    return resultado


def carregar_cenarios() -> pd.DataFrame:
    """Todos os cenários num só DataFrame (coluna ``cenario``), o original
    incluído; nos cenários do LightGBM, os outros modelos vêm do original."""
    original = carregar_backtest()
    original = original[original["modelo"].isin(MODELOS)]
    rodados = pd.read_csv(ARQUIVO, parse_dates=["origem", "alvo"])
    partes = [original.assign(cenario="Original")]
    for cenario, grupo in rodados.groupby("cenario", sort=False):
        if CENARIOS[cenario][1] is not None:
            grupo = pd.concat([original[~original["modelo"].isin(grupo["modelo"].unique())], grupo])
        partes.append(grupo.assign(cenario=cenario))
    for cenario, filtro in FILTROS.items():
        partes.append(original[filtro(original)].assign(cenario=cenario))
    return pd.concat(partes, ignore_index=True)
