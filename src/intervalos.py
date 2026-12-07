"""Intervalos de previsão empíricos e sua avaliação.

O intervalo de uma previsão feita na origem t vem dos erros que o mesmo modelo
cometeu, no mesmo horizonte, em previsões cujo alvo já era conhecido em t
(alvo <= t). Como ``erro = previsto - real``, o IPCA real fica entre
``previsto - quantil_alto(erro)`` e ``previsto - quantil_baixo(erro)``.

É a ideia da previsão conformal (split conformal) aplicada a séries: vale para
qualquer modelo — inclusive o Focus — e não usa nada do futuro. A versão com
``janela`` usa só os erros mais recentes, para se adaptar a mudanças de
volatilidade (a de 2020–23 foi o dobro da de 2009–14).
"""
import numpy as np
import pandas as pd

NIVEL = 0.8
MINIMO_ERROS = 24  # sem ao menos 2 anos de erros no horizonte, não há intervalo


def intervalos_empiricos(previsoes: pd.DataFrame, nivel: float = NIVEL, janela: int | None = None,
                         minimo: int = MINIMO_ERROS) -> pd.DataFrame:
    """Acrescenta ``inf`` e ``sup`` (limites do intervalo de ``nivel``) a cada
    previsão; NaN onde ainda não há ``minimo`` erros conhecidos na origem.

    ``janela``: usa só os últimos ``janela`` erros conhecidos (None = todos)."""
    q_baixo, q_alto = (1 - nivel) / 2, 1 - (1 - nivel) / 2
    partes = []
    for _, grupo in previsoes.groupby(["modelo", "h"], sort=False):
        grupo = grupo.sort_values("origem")
        conhecidos = grupo.sort_values("alvo")[["alvo", "erro"]].dropna()
        alvos, erros = conhecidos["alvo"].to_numpy(), conhecidos["erro"].to_numpy()
        inf, sup = np.full(len(grupo), np.nan), np.full(len(grupo), np.nan)
        for i, (origem, previsto) in enumerate(zip(grupo["origem"].to_numpy(), grupo["previsto"].to_numpy())):
            n = np.searchsorted(alvos, origem, side="right")  # erros com alvo <= origem
            passado = erros[:n] if janela is None else erros[max(0, n - janela):n]
            if len(passado) >= minimo:
                inf[i] = previsto - np.quantile(passado, q_alto)
                sup[i] = previsto - np.quantile(passado, q_baixo)
        partes.append(grupo.assign(inf=inf, sup=sup))
    return pd.concat(partes).sort_index()


def avaliar_intervalos(com_intervalos: pd.DataFrame, nivel: float = NIVEL, por=("modelo", "h")) -> pd.DataFrame:
    """Cobertura (fração do real dentro do intervalo; o ideal é ``nivel``),
    largura média e interval score de Winkler (largura + penalidade pelo
    quanto o real caiu fora; quanto menor, melhor)."""
    d = com_intervalos.dropna(subset=["inf", "sup", "real"])
    alfa = 1 - nivel
    abaixo = (d["inf"] - d["real"]).clip(lower=0)
    acima = (d["real"] - d["sup"]).clip(lower=0)
    d = d.assign(dentro=(abaixo == 0) & (acima == 0), largura=d["sup"] - d["inf"],
                 score=d["sup"] - d["inf"] + 2 / alfa * (abaixo + acima))
    return d.groupby(list(por)).agg(cobertura=("dentro", "mean"), largura=("largura", "mean"),
                                    score=("score", "mean"), n=("dentro", "size"))


def limites_futuros(novas: pd.DataFrame, historico: pd.DataFrame, nivel: float = NIVEL,
                    minimo: int = MINIMO_ERROS) -> pd.DataFrame:
    """Intervalos para previsões cujo alvo ainda não aconteceu (``novas``),
    com os erros de ``historico`` (mesmo modelo e horizonte) já conhecidos na
    origem de cada previsão. Usado na previsão dos próximos meses do app."""
    q_baixo, q_alto = (1 - nivel) / 2, 1 - (1 - nivel) / 2
    conhecidos = historico.dropna(subset=["erro"])
    inf, sup = [], []
    for _, linha in novas.iterrows():
        erros = conhecidos.loc[(conhecidos["modelo"] == linha["modelo"]) & (conhecidos["h"] == linha["h"])
                               & (conhecidos["alvo"] <= linha["origem"]), "erro"]
        ok = len(erros) >= minimo
        inf.append(linha["previsto"] - erros.quantile(q_alto) if ok else np.nan)
        sup.append(linha["previsto"] - erros.quantile(q_baixo) if ok else np.nan)
    return novas.assign(inf=inf, sup=sup)
