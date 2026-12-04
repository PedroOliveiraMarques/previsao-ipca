"""Resultados prontos para consulta (app e notebooks): leitura, alinhamento,
combinação de modelos e previsão dos próximos meses.

O app não treina nada no backtest: lê as previsões gravadas pelo pipeline em
data/processed/. A única conta "nova" é a combinação de modelos, que é só a
média das previsões já feitas, origem a origem — então também não usa nada que
não se soubesse na data da previsão.
"""
import numpy as np
import pandas as pd

from src.avaliacao import DIA_PESQUISA_FOCUS, HORIZONTE_MAX, INICIO_TREINO
from src.coleta import RAIZ
from src.features import macro_defasadas, macro_estacionarias
from src.modelos import BASELINES, CLASSICOS, ML

PROCESSADOS = RAIZ / "data" / "processed"
ARQUIVOS_BACKTEST = ["backtest_classicos.csv", "backtest_ml.csv", "previsoes_focus.csv"]
ARQUIVO_FUTURO = PROCESSADOS / "previsoes_futuras.csv"
CHAVE = ["origem", "alvo", "h"]
FOCUS = "Focus (mercado)"


def carregar_backtest() -> pd.DataFrame:
    """Todas as previsões do backtest (modelos e Focus), num só DataFrame com
    as colunas origem, alvo, h, previsto, real, modelo, erro."""
    partes = []
    for nome in ARQUIVOS_BACKTEST:
        caminho = PROCESSADOS / nome
        if not caminho.exists():
            raise FileNotFoundError(f"{caminho} não existe — rode `python -m src.pipeline` primeiro.")
        partes.append(pd.read_csv(caminho, parse_dates=["origem", "alvo"]))
    colunas = [*CHAVE, "previsto", "real", "modelo", "erro"]
    return pd.concat([p[colunas] for p in partes], ignore_index=True)


def alinhar(previsoes: pd.DataFrame, modelos) -> pd.DataFrame:
    """Só as previsões de ``modelos``, e só nos (origem, alvo, h) em que todos
    eles têm previsão — para comparar todos nos mesmos alvos (o Focus, por
    exemplo, não tem pesquisa para alguns meses)."""
    modelos = list(modelos)
    sub = previsoes[previsoes["modelo"].isin(modelos)]
    contagem = sub.groupby(CHAVE)["modelo"].transform("nunique")
    return sub[contagem == len(modelos)].reset_index(drop=True)


def nome_combinacao(modelos) -> str:
    return "Combinação: " + " + ".join(modelos)


def combinar(previsoes: pd.DataFrame, modelos, nome: str | None = None) -> pd.DataFrame:
    """Previsão combinada: média simples das previsões de ``modelos`` em cada
    (origem, alvo, h) em que todos existem. Pesos iguais de propósito: estimar
    pesos com o próprio backtest seria olhar o teste para montar o modelo."""
    modelos = list(modelos)
    if len(modelos) < 2:
        raise ValueError("A combinação precisa de pelo menos dois modelos.")
    base = alinhar(previsoes, modelos)
    combinada = base.groupby(CHAVE, as_index=False).agg(previsto=("previsto", "mean"), real=("real", "first"))
    combinada["modelo"] = nome or nome_combinacao(modelos)
    combinada["erro"] = combinada["previsto"] - combinada["real"]
    return combinada


# ── Previsão para os próximos meses (gravada pelo pipeline) ──────────────────
def _previsao_focus_futura(focus: pd.DataFrame, origem: pd.Timestamp, horizonte: int) -> pd.DataFrame:
    """Mesma regra do backtest: última pesquisa até o dia 15 do mês seguinte à
    origem (ou a mais recente, se esse dia ainda não chegou)."""
    limite = origem + pd.DateOffset(months=1, days=DIA_PESQUISA_FOCUS - 1)
    pesquisa = focus.loc[focus["data_pesquisa"] <= limite, "data_pesquisa"].max()
    retrato = focus[focus["data_pesquisa"] == pesquisa].set_index("mes_referencia")["mediana"]
    alvos = pd.date_range(origem, periods=horizonte + 1, freq="MS")[1:]
    return pd.DataFrame({
        "origem": origem, "alvo": alvos, "h": range(1, horizonte + 1),
        "previsto": retrato.reindex(alvos).to_numpy(), "modelo": FOCUS, "data_pesquisa": pesquisa,
    }).dropna(subset=["previsto"])


def gerar_previsoes_futuras(df: pd.DataFrame, focus: pd.DataFrame | None = None,
                            horizonte: int = HORIZONTE_MAX) -> pd.DataFrame:
    """Todos os modelos treinados com os dados até o último mês disponível,
    prevendo os ``horizonte`` meses seguintes (e o Focus da mesma data)."""
    y = df["ipca"].loc[INICIO_TREINO:]
    origem = y.index[-1]
    futuro = pd.date_range(origem, periods=horizonte + 1, freq="MS")[1:]
    exogenas = {**{n: macro_defasadas(df) for n in CLASSICOS}, **{n: macro_estacionarias(df) for n in ML}}
    linhas = []
    for nome, modelo in {**BASELINES, **CLASSICOS, **ML}.items():
        X = exogenas.get(nome)
        if X is None:
            previsto = modelo(y, horizonte)
        else:
            X = X.loc[INICIO_TREINO:]
            previsto = modelo(y, horizonte, X.loc[:origem], X.reindex(futuro))
        linhas.append(pd.DataFrame({"origem": origem, "alvo": futuro, "h": range(1, horizonte + 1),
                                    "previsto": np.asarray(previsto, dtype=float), "modelo": nome}))
    if focus is not None:
        linhas.append(_previsao_focus_futura(focus, origem, horizonte))
    return pd.concat(linhas, ignore_index=True)


def carregar_previsoes_futuras() -> pd.DataFrame:
    if not ARQUIVO_FUTURO.exists():
        raise FileNotFoundError(f"{ARQUIVO_FUTURO} não existe — rode `python -m src.pipeline` primeiro.")
    return pd.read_csv(ARQUIVO_FUTURO, parse_dates=["origem", "alvo", "data_pesquisa"])
