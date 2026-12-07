"""Transformações das séries para a modelagem.

A EDA (notebook 01) mostrou que o IPCA mensal é estacionário, mas a Selic e o
câmbio em nível não são: eles entram nos modelos como diferença mensal e
variação percentual mensal.
"""
import pandas as pd

# Defasagem mínima das variáveis macro: para prever t+h a partir da origem t,
# só podem entrar valores até t. Com h até 6, a defasagem precisa ser >= 6.
DEFASAGEM_MACRO = 6


def macro_estacionarias(df: pd.DataFrame) -> pd.DataFrame:
    """Selic em diferença mensal (p.p.) e câmbio em variação % mensal."""
    return pd.DataFrame({
        "selic_dif": df["selic"].diff(),
        "cambio_var": df["cambio"].pct_change() * 100,
    })


def macro_defasadas(df: pd.DataFrame, defasagem: int = DEFASAGEM_MACRO) -> pd.DataFrame:
    """Variáveis macro estacionárias defasadas: a linha do mês m traz os
    valores de m - ``defasagem``. Assim, prever qualquer mês até
    ``defasagem`` meses à frente usa só dados já publicados na origem. O
    índice vai ``defasagem`` meses além do fim dos dados: esses meses futuros
    já têm valor conhecido (vêm do passado)."""
    macro = macro_estacionarias(df)
    indice = pd.date_range(macro.index[0], periods=len(macro) + defasagem, freq="MS", name=macro.index.name)
    return macro.reindex(indice).shift(defasagem).add_suffix(f"_l{defasagem}")


# ── Tabela para os modelos de ML (notebook 03) ───────────────────────────────
DEFASAGENS_IPCA = 12   # 0 a 11: inclui o mesmo mês do ano anterior para qualquer h <= 6
DEFASAGENS_SELIC = 6
DEFASAGENS_CAMBIO = 12  # a EDA viu repasse cambial em 4 e 7 meses


def _defasagens(serie: pd.Series, n: int, nome: str) -> pd.DataFrame:
    return pd.concat({f"{nome}_l{k}": serie.shift(k) for k in range(n)}, axis=1)


def atributos_origem(y: pd.Series, macro: pd.DataFrame | None = None) -> pd.DataFrame:
    """Atributos conhecidos em cada mês de origem t (uma linha por t).

    Só usam valores até t: defasagens do IPCA, médias móveis e, se ``macro``
    for dado (saída de ``macro_estacionarias``), defasagens da Selic e do
    câmbio a partir de t. Selic e câmbio de t já saíram quando o IPCA de t é
    divulgado, então podem entrar sem a defasagem de 6 meses do SARIMAX.
    """
    partes = [
        _defasagens(y, DEFASAGENS_IPCA, "ipca"),
        y.rolling(3).mean().rename("ipca_media3"),
        y.rolling(12).mean().rename("ipca_media12"),
    ]
    if macro is not None:
        macro = macro.reindex(y.index)
        partes += [
            _defasagens(macro["selic_dif"], DEFASAGENS_SELIC, "selic_dif"),
            macro["selic_dif"].rolling(6).sum().rename("selic_dif_6m"),
            _defasagens(macro["cambio_var"], DEFASAGENS_CAMBIO, "cambio_var"),
            macro["cambio_var"].rolling(12).sum().rename("cambio_var_12m"),
        ]
    return pd.concat(partes, axis=1)


def mes_alvo(indice: pd.DatetimeIndex, k: int) -> pd.DataFrame:
    """Mês do calendário do alvo t + k em variáveis 0/1 (sazonalidade)."""
    meses = (indice + pd.DateOffset(months=k)).month
    return pd.DataFrame({f"mes_{m:02d}": (meses == m).astype(float) for m in range(1, 13)}, index=indice)


def extras_do_horizonte(extras: pd.DataFrame, k: int, indice: pd.DatetimeIndex) -> pd.DataFrame:
    """Das variáveis "por horizonte" (colunas ``<nome>_h<k>``, uma linha por
    origem), pega as do horizonte k e tira o sufixo. Ex.: ``focus_h3`` é a
    expectativa do Focus, na data da origem, para o IPCA de 3 meses depois."""
    sufixo = f"_h{k}"
    colunas = [c for c in extras.columns if c.endswith(sufixo)]
    return extras[colunas].rename(columns=lambda c: c[: -len(sufixo)]).reindex(indice)


def tabela_direta(y: pd.Series, k: int, macro: pd.DataFrame | None = None, extras: pd.DataFrame | None = None):
    """Estratégia direta: um modelo por horizonte k. Devolve (atributos de
    todas as origens, alvo y[t + k]) — o alvo é NaN nas k últimas origens.

    ``extras``: variáveis por horizonte (ver ``extras_do_horizonte``)."""
    atributos = atributos_origem(y, macro)
    partes = [atributos, mes_alvo(atributos.index, k)]
    if extras is not None:
        partes.append(extras_do_horizonte(extras, k, atributos.index))
    return pd.concat(partes, axis=1), y.shift(-k).rename("alvo")
