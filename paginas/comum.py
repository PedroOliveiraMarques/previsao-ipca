"""Peças compartilhadas pelas páginas do app: dados em cache, cores e gráficos.

Toda conta vem de src/ (avaliacao.py e resultados.py); aqui só há leitura,
formatação e desenho — se o app mudar de ferramenta, só esta pasta muda.
"""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.avaliacao import metricas
from src.coleta import ARQUIVO_METADADOS, carregar_series
from src.ao_vivo import ARQUIVO_STATUS, avaliar, carregar_registro, carregar_series_ao_vivo
from src.intervalos import intervalos_empiricos, limites_futuros
from src.resultados import FOCUS, carregar_backtest, combinar

# Ordem de exibição e estilo. Cor = família do modelo; tracejado = com Selic e câmbio.
MODELOS = ["Ingênuo", "Ingênuo sazonal", "Média histórica", "ETS(A,N,A)", "SARIMA", "SARIMAX (Selic + câmbio)",
           "Ridge", "Ridge + macro", "LightGBM", "LightGBM + macro", FOCUS]
BASELINES = ["Ingênuo", "Ingênuo sazonal", "Média histórica"]
CORES = {"Ingênuo": "#2a78d6", "Ingênuo sazonal": "#eb6834", "Média histórica": "#1baf7a",
         "ETS(A,N,A)": "#8a8984", "SARIMA": "#e87ba4", "SARIMAX (Selic + câmbio)": "#e87ba4",
         "Ridge": "#7b5cd6", "Ridge + macro": "#7b5cd6", "LightGBM": "#eda100", "LightGBM + macro": "#eda100",
         FOCUS: "#0b0b0b"}
COR_COMBINACAO = "#c4302b"
MARCADORES = {"Ingênuo": "circle", "Ingênuo sazonal": "square", "Média histórica": "diamond",
              "ETS(A,N,A)": "triangle-down", "SARIMA": "triangle-down", "SARIMAX (Selic + câmbio)": "triangle-down",
              "Ridge": "square", "Ridge + macro": "square", "LightGBM": "triangle-up",
              "LightGBM + macro": "triangle-up", FOCUS: "star"}
TEXTO, TEXTO_2, GRADE, FUNDO = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
PERIODOS = {"2015–19": (2015, 2019), "2020–23": (2020, 2023), "2024–26": (2024, 2026)}


# ── Dados ────────────────────────────────────────────────────────────────────
@st.cache_data
def backtest() -> pd.DataFrame:
    return carregar_backtest()


@st.cache_data(ttl="1h")  # o registro ao vivo muda uma vez por mês, com o app no ar
def registro() -> pd.DataFrame:
    return carregar_registro()


@st.cache_data(ttl="1h")
def series_ao_vivo() -> pd.DataFrame:
    return carregar_series_ao_vivo()


@st.cache_data(ttl="1h")
def status_ao_vivo() -> dict:
    return json.loads(ARQUIVO_STATUS.read_text(encoding="utf-8"))


def futuras() -> pd.DataFrame:
    """Previsões da origem mais recente do registro ao vivo."""
    previsoes = registro()
    return previsoes[previsoes["origem"] == previsoes["origem"].max()]


@st.cache_data
def series() -> pd.DataFrame:
    return carregar_series()


@st.cache_data
def metadados() -> dict:
    return json.loads(ARQUIVO_METADADOS.read_text(encoding="utf-8"))


@st.cache_data
def com_combinacao(modelos: tuple[str, ...]) -> pd.DataFrame:
    """Backtest com a combinação de ``modelos`` acrescentada (se houver 2+)."""
    previsoes = backtest()
    if len(modelos) < 2:
        return previsoes
    return pd.concat([previsoes, combinar(previsoes, modelos)], ignore_index=True)


@st.cache_data
def com_intervalos(modelos_combinacao: tuple[str, ...]) -> pd.DataFrame:
    """Backtest (com a combinação, se houver) e intervalos empíricos de 80%."""
    return intervalos_empiricos(com_combinacao(modelos_combinacao))


@st.cache_data(ttl="1h")
def futuras_com_intervalos() -> pd.DataFrame:
    """Previsão mais recente com intervalo de 80%, a partir dos erros do
    backtest e das previsões ao vivo já conferidas."""
    conferidas = avaliar(registro(), series_ao_vivo()["ipca"])
    return limites_futuros(futuras(), pd.concat([backtest(), conferidas], ignore_index=True))


def adicionar_faixa(fig: go.Figure, x, inf, sup, nome: str) -> None:
    """Faixa de 80% na cor do modelo, translúcida, atrás das linhas."""
    cor = estilo(nome)["cor"].lstrip("#")
    rgba = f"rgba({int(cor[0:2], 16)}, {int(cor[2:4], 16)}, {int(cor[4:6], 16)}, 0.18)"
    x = list(x)
    fig.add_scatter(x=x + x[::-1], y=list(sup) + list(inf)[::-1], fill="toself", fillcolor=rgba, mode="lines",
                    line={"width": 0}, hoverinfo="skip", name=f"faixa de 80% — {nome}")


def filtrar_periodo(previsoes: pd.DataFrame, anos: tuple[int, int]) -> pd.DataFrame:
    ano = previsoes["alvo"].dt.year
    return previsoes[(ano >= anos[0]) & (ano <= anos[1])]


def periodo(alvos: pd.Series) -> pd.Series:
    rotulos = pd.Series(pd.NA, index=alvos.index, dtype="object")
    for nome, (ini, fim) in PERIODOS.items():
        rotulos[(alvos.dt.year >= ini) & (alvos.dt.year <= fim)] = nome
    return rotulos


def tabela_metricas(previsoes: pd.DataFrame, modelos, metrica: str = "MAE") -> pd.DataFrame:
    """Modelos nas linhas, horizontes nas colunas."""
    tabela = metricas(previsoes)[metrica].unstack("h")
    return tabela.loc[[m for m in modelos if m in tabela.index]]


# ── Formatação ───────────────────────────────────────────────────────────────
def num(x: float, casas: int = 3) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def pct(x: float, casas: int = 0) -> str:
    return f"{x * 100:+.{casas}f}%".replace(".", ",").replace("-", "−")


def p_valor(p: float) -> str:
    return "< 0,001" if p < 0.001 else num(p, 3)


def mes(data) -> str:
    return f"{pd.Timestamp(data):%m/%Y}"


# ── Estilo dos gráficos ──────────────────────────────────────────────────────
def estilo(nome: str) -> dict:
    if nome not in CORES:  # combinação
        return {"cor": COR_COMBINACAO, "traco": "solid", "marcador": "x"}
    return {"cor": CORES[nome], "traco": "dash" if ("macro" in nome or "SARIMAX" in nome) else "solid",
            "marcador": MARCADORES[nome]}


def layout(fig: go.Figure, titulo: str, eixo_x: str = "", eixo_y: str = "", altura: int = 420) -> go.Figure:
    fig.update_layout(
        title={"text": titulo, "x": 0, "xanchor": "left", "font": {"size": 16, "color": TEXTO}},
        height=altura, plot_bgcolor=FUNDO, paper_bgcolor=FUNDO, separators=",.",
        font={"color": TEXTO_2, "size": 13}, margin={"l": 10, "r": 10, "t": 60, "b": 10},
        legend={"orientation": "h", "yanchor": "top", "y": -0.18, "x": 0, "title": None},
        hovermode="x unified",
    )
    fig.update_xaxes(title=eixo_x, gridcolor=GRADE, linecolor=GRADE, zeroline=False)
    fig.update_yaxes(title=eixo_y, gridcolor=GRADE, linecolor=GRADE, zeroline=False)
    return fig


def grafico_por_horizonte(tabela: pd.DataFrame, titulo: str, eixo_y: str = "MAE (p.p.)") -> go.Figure:
    fig = go.Figure()
    for nome, linha in tabela.iterrows():
        e = estilo(nome)
        fig.add_scatter(x=linha.index, y=linha.values, name=nome, mode="lines+markers",
                        line={"color": e["cor"], "dash": e["traco"], "width": 2.5},
                        marker={"symbol": e["marcador"], "size": 10, "line": {"color": FUNDO, "width": 1.5}},
                        hovertemplate="%{y:.3f}")
    fig.update_xaxes(tickvals=list(tabela.columns))
    return layout(fig, titulo, "horizonte (meses à frente)", eixo_y)
