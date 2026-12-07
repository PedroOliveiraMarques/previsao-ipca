import plotly.graph_objects as go
import streamlit as st

from paginas.comum import (FOCUS, MODELOS, com_combinacao, estilo, filtrar_periodo, grafico_por_horizonte, layout,
                           num, p_valor, pct, periodo, tabela_metricas)
from src.avaliacao import HORIZONTE_MAX, comparar_com
from src.resultados import alinhar, nome_combinacao

st.title("Modelos × mercado")
st.markdown("""
A **pesquisa Focus** reúne as previsões de mais de cem instituições (bancos, consultorias, gestoras), e a mediana
delas é a expectativa de mercado que o Banco Central publica toda segunda-feira. É o adversário mais forte possível.

**Como a comparação é feita.** Os modelos preveem logo depois da divulgação do IPCA de um mês (entre os dias 8 e 12
do mês seguinte). Do Focus, uso a última pesquisa publicada **até o dia 15** desse mês seguinte. Isso favorece o
mercado: na data da pesquisa, os economistas já viram metade do primeiro mês previsto — preços de combustível,
alimentos, índices semanais. Em 1 mês a vantagem é grande; em 3 a 6 meses, pesa bem menos.
""")

proprios = [m for m in MODELOS if m != FOCUS]
c1, c2 = st.columns([3, 2])
selecionados = c1.multiselect("Modelos", proprios, default=["SARIMA", "Ridge + macro"])
na_combinacao = c2.multiselect("Combinação (média de 2 ou mais modelos)", proprios, default=[])
combinacao = tuple(na_combinacao) if len(na_combinacao) >= 2 else ()
modelos = list(selecionados) + ([nome_combinacao(combinacao)] if combinacao else [])
if not modelos:
    st.info("Escolha pelo menos um modelo.")
    st.stop()

base = com_combinacao(combinacao)
anos_disponiveis = sorted(base["alvo"].dt.year.unique())
anos = st.select_slider("Período dos meses previstos", options=anos_disponiveis,
                        value=(anos_disponiveis[0], anos_disponiveis[-1]))
previsoes = alinhar(filtrar_periodo(base, anos), [*modelos, FOCUS])

tabela = tabela_metricas(previsoes, [*modelos, FOCUS])
st.plotly_chart(grafico_por_horizonte(tabela, "Erro médio absoluto por horizonte, nos mesmos meses"),
                width="stretch")

st.subheader("Os modelos chegam perto do mercado?")
linhas = []
for nome in modelos:
    teste = comparar_com(alinhar(previsoes, [nome, FOCUS]), FOCUS, horizontes=range(1, HORIZONTE_MAX + 1)).loc[nome]
    linha = {"modelo": nome}
    for k, (relativo, p) in teste.iterrows():
        marca = " *" if p < 0.05 else ""
        linha[f"h={k}"] = f"{pct(relativo - 1)}{marca}"
    linhas.append(linha)
st.dataframe(linhas, width="stretch", hide_index=True)
st.caption("Quanto o modelo erra a mais (+) ou a menos (−) que o Focus, em MAE. * = diferença significativa "
           "(Diebold-Mariano, p < 0,05); sem asterisco, empate estatístico.")

st.subheader("Quando o mercado erra mais?")
h = st.select_slider("Horizonte", options=list(range(1, HORIZONTE_MAX + 1)), value=6,
                     format_func=lambda k: f"{k} {'mês' if k == 1 else 'meses'} à frente")
do_h = previsoes[previsoes["h"] == h]
por_periodo = (do_h.assign(periodo=periodo(do_h["alvo"])).dropna(subset=["periodo"])
               .groupby(["periodo", "modelo"])["erro"].apply(lambda e: e.abs().mean()).unstack("modelo"))
fig = go.Figure()
for nome in [*modelos, FOCUS]:
    fig.add_bar(x=por_periodo.index, y=por_periodo[nome], name=nome, marker_color=estilo(nome)["cor"],
                marker_pattern_shape="/" if estilo(nome)["traco"] == "dash" else "", hovertemplate="%{y:.3f}")
fig.update_layout(barmode="group", hovermode="closest")
st.plotly_chart(layout(fig, f"MAE por período — {h} {'mês' if h == 1 else 'meses'} à frente", eixo_y="MAE (p.p.)"),
                width="stretch")
if "2020–23" in por_periodo.index and h >= 3:
    melhor = por_periodo.loc["2020–23", modelos].idxmin()
    st.markdown(
        f"Em 2020–23, {h} meses à frente, o Focus errou em média {num(por_periodo.loc['2020–23', FOCUS])} p.p. e o "
        f"{melhor}, {num(por_periodo.loc['2020–23', melhor])} p.p.: na alta da inflação pós-pandemia, os economistas "
        "também foram surpreendidos."
    )

st.subheader("E com a mesma informação do mercado?")


@st.cache_data
def hibridos():
    import pandas as pd
    from src.resultados import PROCESSADOS
    return pd.read_csv(PROCESSADOS / "backtest_hibridos.csv", parse_dates=["origem", "alvo"])


DEGRAUS = [("Só o IPCA passado<br>(SARIMA, dia 15)", "SARIMA", "#e87ba4"),
           ("+ IPCA-15 do mês<br>(Ridge, dia 28)", "Ridge + IPCA-15 (dia 28)", "#7b5cd6"),
           ("Mercado no dia 15<br>(Focus)", "Focus (dia 15)", "#52514e"),
           ("Mercado no dia 28<br>(Focus, com o IPCA-15)", "Focus (dia 28)", "#0b0b0b"),
           ("Modelo + IPCA-15 + mercado<br>(Ridge, dia 28)", "Ridge + IPCA-15 + Focus (dia 28)", "#2a78d6")]
um_mes = alinhar(hibridos().query("h == 1"), [m for _, m, _ in DEGRAUS])
mae_1 = um_mes.groupby("modelo")["erro"].apply(lambda e: e.abs().mean())
fig = go.Figure(go.Bar(x=[r for r, _, _ in DEGRAUS], y=[mae_1[m] for _, m, _ in DEGRAUS],
                       marker_color=[c for _, _, c in DEGRAUS], text=[num(mae_1[m]) for _, m, _ in DEGRAUS],
                       textposition="outside", hovertemplate="%{y:.3f} p.p.<extra></extra>"))
fig.update_layout(showlegend=False)
st.plotly_chart(layout(fig, "Erro em 1 mês conforme chega informação", eixo_y="MAE em 1 mês (p.p.)"),
                width="stretch")
st.markdown("""
A vantagem do Focus em 1 mês vem da informação, não do método. A prévia do IBGE (**IPCA-15**, divulgada por volta
do dia 25) cobre metade do mês previsto. Com ela, o erro do modelo cai quase pela metade e chega ao nível do Focus
do dia 15. Mas no fim do mês o mercado também já viu a prévia, e o modelo que junta IPCA-15 e Focus só **empata**
com ele (diferença não significativa). E pôr o Focus como variável no dia 15 também não ajuda: o modelo não
acrescenta nada ao que o mercado já sabe.
""")
st.caption("Backtest de 12/2014 a 09/2026, mesmas origens dos outros modelos. Detalhes no notebook 07.")
