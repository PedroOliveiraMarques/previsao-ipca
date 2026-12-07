"""Modelos de previsão do IPCA mensal.

Todos seguem a mesma assinatura, usada pelo backtest (src/avaliacao.py):

    modelo(y, h, X=None, X_futuro=None) -> np.ndarray com h previsões

``y`` é o IPCA até a origem (inclusive); ``X``/``X_futuro`` são as variáveis
exógenas no mesmo período de ``y`` e nos h meses seguintes (já defasadas, ver
src/features.py — não há valor futuro desconhecido nelas).
"""
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from src.features import tabela_direta
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ── Baselines ────────────────────────────────────────────────────────────────
def ingenuo(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """Repete o último valor observado."""
    return np.repeat(y.iloc[-1], h)


def ingenuo_sazonal(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """Repete o valor do mesmo mês do ano anterior (vale para h <= 12)."""
    return y.iloc[-12:].to_numpy()[:h]


def media_historica(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """Média de todo o histórico de treino."""
    return np.repeat(y.mean(), h)


# ── Modelos clássicos ────────────────────────────────────────────────────────
def ets(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """ETS(A,N,A): erro e sazonalidade aditivos, sem tendência — a EDA mostrou
    um IPCA estacionário com sazonalidade de 12 meses. Aditivo porque o IPCA
    tem valores negativos (deflação)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        ajuste = ExponentialSmoothing(
            y, trend=None, seasonal="add", seasonal_periods=12, initialization_method="estimated"
        ).fit()
    return ajuste.forecast(h).to_numpy()


def _sarimax(y, h, X=None, X_futuro=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)  # avisos de chute inicial dos parâmetros
        ajuste = SARIMAX(
            y, exog=X, order=(1, 0, 0), seasonal_order=(1, 0, 0, 12), trend="c"
        ).fit(disp=False)
    return ajuste.forecast(h, exog=X_futuro).to_numpy()


def sarima(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """SARIMA(1,0,0)(1,0,0)12 com constante: AR(1) + AR sazonal, como
    sugerem a ACF/PACF da EDA. Sem variáveis exógenas."""
    return _sarimax(y, h)


def sarimax(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """Mesmo SARIMA com Selic e câmbio (defasados) como regressores."""
    return _sarimax(y, h, X, X_futuro)


BASELINES = {"Ingênuo": ingenuo, "Ingênuo sazonal": ingenuo_sazonal, "Média histórica": media_historica}
CLASSICOS = {"ETS(A,N,A)": ets, "SARIMA": sarima, "SARIMAX (Selic + câmbio)": sarimax}


# ── Modelos de ML (notebook 03) ──────────────────────────────────────────────
# Estratégia direta: para cada horizonte k, um modelo próprio aprende a levar os
# atributos da origem t (src/features.py) ao IPCA de t + k. Aqui ``X`` é a saída
# de ``macro_estacionarias`` SEM defasagem extra: o modelo só usa X até a origem
# (o backtest corta X em t) e ignora ``X_futuro``.
#
# Hiperparâmetros fixados antes do backtest, sem busca: com ~130 a 270 meses de
# treino, escolher pelo erro do teste seria vazamento disfarçado.

def _ridge():
    # Atributos padronizados; a penalidade é escolhida por validação cruzada
    # dentro do treino (leave-one-out eficiente do RidgeCV).
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 40)))


# Árvores rasas e muitas folhas mínimas: a amostra é pequena e ruidosa.
PARAMETROS_LIGHTGBM = dict(
    n_estimators=300, learning_rate=0.03, num_leaves=8, max_depth=3, min_child_samples=15,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=0, n_jobs=1, verbose=-1,
)


def _lightgbm(**ajustes):
    return LGBMRegressor(**{**PARAMETROS_LIGHTGBM, **ajustes})


def _direto(fabrica, y, h, X=None, extras=None):
    previsoes = []
    for k in range(1, h + 1):
        atributos, alvo = tabela_direta(y, k, X, extras)
        treino = atributos.notna().all(axis=1) & alvo.notna()
        estimador = fabrica().fit(atributos[treino], alvo[treino])
        previsoes.append(estimador.predict(atributos.iloc[[-1]])[0])  # linha da origem
    return np.array(previsoes)


def ridge(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """Regressão Ridge com defasagens do IPCA e mês do alvo."""
    return _direto(_ridge, y, h)


def ridge_macro(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """Ridge com as defasagens de Selic e câmbio também."""
    return _direto(_ridge, y, h, X)


def lightgbm(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """LightGBM com defasagens do IPCA e mês do alvo."""
    return _direto(_lightgbm, y, h)


def lightgbm_macro(y: pd.Series, h: int, X=None, X_futuro=None) -> np.ndarray:
    """LightGBM com as defasagens de Selic e câmbio também."""
    return _direto(_lightgbm, y, h, X)


def criar_lightgbm(com_macro: bool, **ajustes):
    """LightGBM com hiperparâmetros alterados (teste de sensibilidade)."""
    def modelo(y, h, X=None, X_futuro=None):
        return _direto(lambda: _lightgbm(**ajustes), y, h, X if com_macro else None)
    return modelo


ML = {"Ridge": ridge, "Ridge + macro": ridge_macro, "LightGBM": lightgbm, "LightGBM + macro": lightgbm_macro}
