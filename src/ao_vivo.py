"""Previsões ao vivo: todo mês, depois que o IBGE divulga o IPCA, todos os
modelos preveem os 6 meses seguintes e a previsão é registrada.

O estudo (data/raw/, notebooks, backtest) fica congelado: os números dele não
mudam. O acompanhamento ao vivo usa outra pasta, data/live/:

- ``series_bcb.csv``: cópia mais recente das séries do SGS (mesmo corte no
  último mês completo das três séries);
- ``previsoes_registradas.csv``: registro só de acréscimo. Cada origem é
  registrada uma única vez e nunca é reescrita — como fica versionado no git,
  qualquer alteração deixaria rastro. É o teste fora da amostra mais honesto:
  previsões feitas antes de o IPCA acontecer.

Uso (a GitHub Action ``atualizacao-mensal`` roda isto todo mês):
    python -m src.ao_vivo
"""
import json
from datetime import datetime

import pandas as pd

from src import coleta
from src.resultados import gerar_previsoes_futuras

PASTA = coleta.RAIZ / "data" / "live"
ARQUIVO_SERIES = PASTA / "series_bcb.csv"
ARQUIVO_REGISTRO = PASTA / "previsoes_registradas.csv"
ARQUIVO_STATUS = PASTA / "status.json"
COLUNAS = ["origem", "alvo", "h", "modelo", "previsto", "data_pesquisa", "registrado_em"]


def carregar_registro() -> pd.DataFrame:
    if not ARQUIVO_REGISTRO.exists():
        return pd.DataFrame(columns=COLUNAS)
    return pd.read_csv(ARQUIVO_REGISTRO, parse_dates=["origem", "alvo", "data_pesquisa", "registrado_em"])


def carregar_series_ao_vivo() -> pd.DataFrame:
    if not ARQUIVO_SERIES.exists():
        raise FileNotFoundError(f"{ARQUIVO_SERIES} não existe — rode `python -m src.ao_vivo` primeiro.")
    return pd.read_csv(ARQUIVO_SERIES, index_col="data", parse_dates=["data"]).asfreq("MS")


def registrar(registro: pd.DataFrame, novas: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta ao registro as previsões de origens ainda não registradas.
    As linhas já existentes nunca mudam."""
    ja_registradas = set(pd.to_datetime(registro["origem"]))
    novas = novas[~novas["origem"].isin(ja_registradas)]
    if novas.empty:
        return registro
    return pd.concat([registro, novas[COLUNAS]], ignore_index=True) if len(registro) else novas[COLUNAS].copy()


def avaliar(registro: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Registro com o IPCA observado e o erro, só nos alvos que já aconteceram."""
    avaliadas = registro.assign(real=registro["alvo"].map(y)).dropna(subset=["real"])
    return avaliadas.assign(erro=avaliadas["previsto"] - avaliadas["real"])


def atualizar() -> str:
    """Baixa os dados; se há um mês novo de IPCA, registra as previsões feitas
    a partir dele. Devolve uma mensagem de uma linha sobre o que aconteceu."""
    df = coleta.coleta_series()
    origem = df.index[-1]
    registro = carregar_registro()
    if len(registro) and origem <= registro["origem"].max():
        return f"Sem novidade: o último IPCA disponível ({origem:%m/%Y}) já tem previsão registrada."

    # Focus: só as pesquisas a partir do mês da origem bastam para a regra do dia 15.
    focus = coleta.coleta_focus(inicio=f"{origem:%Y-%m-%d}")
    novas = gerar_previsoes_futuras(df, focus).assign(registrado_em=pd.Timestamp.today().normalize())

    PASTA.mkdir(parents=True, exist_ok=True)
    df.to_csv(ARQUIVO_SERIES, date_format="%Y-%m-%d")
    registrar(registro, novas).to_csv(ARQUIVO_REGISTRO, index=False, date_format="%Y-%m-%d")
    ARQUIVO_STATUS.write_text(json.dumps({
        "ultima_atualizacao": datetime.now().astimezone().isoformat(timespec="seconds"),
        "ultimo_ipca": f"{origem:%Y-%m}",
        "origens_registradas": int(pd.concat([registro["origem"], novas["origem"]]).nunique()),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return (f"IPCA de {origem:%m/%Y} ({df['ipca'].iloc[-1]:.2f}%) disponível: previsões de "
            f"{novas['modelo'].nunique()} modelos registradas para {novas['alvo'].min():%m/%Y} a "
            f"{novas['alvo'].max():%m/%Y}.")


if __name__ == "__main__":
    print(atualizar())
