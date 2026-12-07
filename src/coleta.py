"""Coleta das séries mensais do Banco Central (SGS) usadas na previsão do IPCA.

Baixar e usar os dados são etapas separadas: este script baixa do SGS e grava
a cópia bruta em data/raw/ (CSV + metadados); os notebooks e o resto de src/
só leem essa cópia com ``carregar_series()``, sem nunca chamar a API. Assim
quem clonar o repositório trabalha exatamente com os mesmos números.

Também baixa as expectativas do mercado para o IPCA mensal (pesquisa Focus),
usadas no notebook 03 como referência externa: a previsão de quem vive disso.

Uso:
    python -m src.coleta    # baixa do SGS e do Focus e regrava data/raw/
"""
import json
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from bcb import Expectativas, sgs
from bcb.exceptions import SGSError

# Código das séries no SGS (https://www3.bcb.gov.br/sgspub).
SERIES = {
    "ipca": 433,     # IPCA — variação mensal (%)
    "selic": 4390,   # Selic acumulada no mês (%)
    "cambio": 3698,  # Dólar (venda), média mensal (R$/US$)
}
# Início do período: regime de metas de inflação já consolidado.
INICIO = "2003-01-01"
# O SGS às vezes responde 502/503 de forma passageira.
TENTATIVAS = 3
ESPERA_S = 10

RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO_DADOS = RAIZ / "data" / "raw" / "series_bcb.csv"
ARQUIVO_METADADOS = RAIZ / "data" / "raw" / "metadados.json"
ARQUIVO_FOCUS = RAIZ / "data" / "raw" / "focus_ipca_mensal.csv"
# Desde 2003: o backtest compara com o Focus a partir de 2015, mas os modelos
# híbridos (notebook 07) usam o Focus como variável e precisam dele no treino.
INICIO_FOCUS = "2003-01-01"
# IPCA-15 (prévia do IPCA, divulgada por volta do dia 25 do próprio mês).
SERIE_IPCA15 = 7478
ARQUIVO_IPCA15 = RAIZ / "data" / "raw" / "ipca15.csv"


def ultimo_mes_completo(df: pd.DataFrame, hoje: pd.Timestamp | None = None) -> pd.Timestamp:
    """Último mês com valor publicado nas TRÊS séries ao mesmo tempo.

    Cada série tem seu calendário: a Selic e o câmbio de um mês saem logo no
    início do mês seguinte, mas o IBGE só divulga o IPCA entre os dias 8 e 11.
    O corte é o menor entre os últimos meses com valor de cada série. O mês
    corrente nunca entra: o SGS já devolve a Selic dele acumulada só até hoje.
    """
    hoje = hoje or pd.Timestamp.today()
    mes_corrente = hoje.to_period("M").to_timestamp()
    ultimos = df[df.index < mes_corrente].apply(pd.Series.last_valid_index)
    return ultimos.min()


def coleta_series(inicio: str = INICIO) -> pd.DataFrame:
    """Baixa as séries do SGS e devolve o DataFrame (formato largo: uma
    coluna por série, índice = 1º dia do mês) cortado no último mês completo
    das três séries."""
    for tentativa in range(1, TENTATIVAS + 1):
        try:
            df = sgs.get(SERIES, start=inicio)
            break
        except SGSError as erro:
            if tentativa == TENTATIVAS:
                raise
            print(f"SGS falhou ({erro}); nova tentativa em {ESPERA_S} s...")
            time.sleep(ESPERA_S)
    df.index = pd.DatetimeIndex(df.index, name="data")
    df = df.loc[: ultimo_mes_completo(df)].asfreq("MS")
    faltando = df.isna().sum()
    if faltando.any():
        raise ValueError(f"Meses sem valor dentro do período: {faltando[faltando > 0].to_dict()}")
    return df


def coleta_focus(inicio: str = INICIO_FOCUS) -> pd.DataFrame:
    """Mediana das expectativas do Focus para o IPCA de cada mês.

    Uma linha por (data da pesquisa, mês de referência). ``baseCalculo == 0``
    é a estatística com todas as respostas válidas dos últimos 30 dias (a
    divulgada no boletim; a base 1 usa só as dos últimos 5 dias úteis)."""
    for tentativa in range(1, TENTATIVAS + 1):
        try:
            ep = Expectativas().get_endpoint("ExpectativaMercadoMensais")
            focus = (ep.query()
                     .filter(ep.Indicador == "IPCA", ep.Data >= inicio)
                     .filter(ep.baseCalculo == 0)
                     .select(ep.Data, ep.DataReferencia, ep.Mediana, ep.numeroRespondentes)
                     .collect())
            break
        except Exception as erro:  # a API OData do BC também tem falhas passageiras
            if tentativa == TENTATIVAS:
                raise
            print(f"Focus falhou ({erro}); nova tentativa em {ESPERA_S} s...")
            time.sleep(ESPERA_S)
    focus = pd.DataFrame({
        "data_pesquisa": pd.to_datetime(focus["Data"]),
        "mes_referencia": pd.to_datetime(focus["DataReferencia"], format="%m/%Y"),
        "mediana": focus["Mediana"],
        "respondentes": focus["numeroRespondentes"].astype("Int64"),  # vazio em parte dos anos 2000
    })
    return focus.sort_values(["data_pesquisa", "mes_referencia"]).reset_index(drop=True)


def coleta_ipca15(fim: pd.Timestamp, inicio: str = INICIO) -> pd.Series:
    """IPCA-15 mensal (%) do SGS, cortado em ``fim`` (o mesmo corte das outras séries)."""
    for tentativa in range(1, TENTATIVAS + 1):
        try:
            serie = sgs.get({"ipca15": SERIE_IPCA15}, start=inicio)["ipca15"]
            break
        except SGSError as erro:
            if tentativa == TENTATIVAS:
                raise
            print(f"SGS falhou ({erro}); nova tentativa em {ESPERA_S} s...")
            time.sleep(ESPERA_S)
    serie.index = pd.DatetimeIndex(serie.index, name="data")
    return serie.loc[:fim].asfreq("MS")


def salvar_complementos(focus: pd.DataFrame, ipca15: pd.Series) -> None:
    """Grava o Focus e o IPCA-15 e atualiza só os blocos deles nos metadados
    (as séries principais e a data do download delas não mudam)."""
    focus.to_csv(ARQUIVO_FOCUS, index=False, date_format="%Y-%m-%d")
    ipca15.to_csv(ARQUIVO_IPCA15, date_format="%Y-%m-%d")
    agora = datetime.now().astimezone().isoformat(timespec="seconds")
    metadados = json.loads(ARQUIVO_METADADOS.read_text(encoding="utf-8"))
    metadados["focus"] = _metadados_focus(focus) | {"data_download": agora}
    metadados["ipca15"] = {
        "fonte": "Banco Central do Brasil — SGS", "serie": SERIE_IPCA15, "data_download": agora,
        "periodo_inicio": f"{ipca15.index.min():%Y-%m}", "periodo_fim": f"{ipca15.index.max():%Y-%m}",
        "meses": int(ipca15.notna().sum()),
    }
    ARQUIVO_METADADOS.write_text(json.dumps(metadados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _metadados_focus(focus: pd.DataFrame) -> dict:
    return {
        "fonte": "Banco Central do Brasil — Expectativas de Mercado (Focus), ExpectativaMercadoMensais",
        "indicador": "IPCA", "estatistica": "mediana, baseCalculo 0",
        "pesquisa_inicio": f"{focus['data_pesquisa'].min():%Y-%m-%d}",
        "pesquisa_fim": f"{focus['data_pesquisa'].max():%Y-%m-%d}",
        "linhas": len(focus),
    }


def salvar(df: pd.DataFrame, focus: pd.DataFrame | None = None, ipca15: pd.Series | None = None) -> None:
    """Grava os CSVs brutos e os metadados da coleta em data/raw/."""
    ARQUIVO_DADOS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ARQUIVO_DADOS, date_format="%Y-%m-%d")
    metadados = {
        "fonte": "Banco Central do Brasil — SGS",
        "series": SERIES,
        "data_download": datetime.now().astimezone().isoformat(timespec="seconds"),
        "periodo_inicio": f"{df.index.min():%Y-%m}",
        "periodo_fim": f"{df.index.max():%Y-%m}",
        "meses": len(df),
        "python_bcb": version("python-bcb"),
    }
    if focus is not None:
        focus.to_csv(ARQUIVO_FOCUS, index=False, date_format="%Y-%m-%d")
        metadados["focus"] = _metadados_focus(focus)
    if ipca15 is not None:
        ipca15.to_csv(ARQUIVO_IPCA15, date_format="%Y-%m-%d")
        metadados["ipca15"] = {"fonte": "Banco Central do Brasil — SGS", "serie": SERIE_IPCA15,
                               "periodo_inicio": f"{ipca15.index.min():%Y-%m}",
                               "periodo_fim": f"{ipca15.index.max():%Y-%m}", "meses": int(ipca15.notna().sum())}
    ARQUIVO_METADADOS.write_text(json.dumps(metadados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def carregar_series() -> pd.DataFrame:
    """Lê a cópia bruta de data/raw/ (não chama a API)."""
    if not ARQUIVO_DADOS.exists():
        raise FileNotFoundError(f"{ARQUIVO_DADOS} não existe — rode `python -m src.coleta` primeiro.")
    df = pd.read_csv(ARQUIVO_DADOS, index_col="data", parse_dates=["data"])
    return df.asfreq("MS")


def carregar_ipca15() -> pd.Series:
    """Lê a cópia bruta do IPCA-15 (não chama a API)."""
    if not ARQUIVO_IPCA15.exists():
        raise FileNotFoundError(f"{ARQUIVO_IPCA15} não existe — rode `python -m src.coleta` primeiro.")
    return pd.read_csv(ARQUIVO_IPCA15, index_col="data", parse_dates=["data"])["ipca15"].asfreq("MS")


def carregar_focus() -> pd.DataFrame:
    """Lê a cópia bruta das expectativas do Focus (não chama a API)."""
    if not ARQUIVO_FOCUS.exists():
        raise FileNotFoundError(f"{ARQUIVO_FOCUS} não existe — rode `python -m src.coleta` primeiro.")
    return pd.read_csv(ARQUIVO_FOCUS, parse_dates=["data_pesquisa", "mes_referencia"], dtype={"respondentes": "Int64"})


if __name__ == "__main__":
    df = coleta_series()
    focus = coleta_focus()
    salvar(df, focus, coleta_ipca15(df.index[-1]))
    print(f"{len(df)} meses, de {df.index.min():%m/%Y} a {df.index.max():%m/%Y}")
    print(f"Focus: {len(focus):,} expectativas, pesquisas de {focus['data_pesquisa'].min():%d/%m/%Y} "
          f"a {focus['data_pesquisa'].max():%d/%m/%Y}")
    for arquivo in (ARQUIVO_DADOS, ARQUIVO_FOCUS, ARQUIVO_IPCA15, ARQUIVO_METADADOS):
        print(f"-> {arquivo.relative_to(RAIZ)}")
    print(df.tail())
