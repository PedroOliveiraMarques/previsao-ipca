import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from paginas.comum import (BASELINES, FOCUS, MODELOS, adicionar_faixa, backtest, estilo, futuras_com_intervalos, layout, mes, metadados, num,
                           pct, series, series_ao_vivo, status_ao_vivo, tabela_metricas)
from src.avaliacao import HORIZONTES, comparar_com
from src.acumulado import META, TOLERANCIA, acumulado_12m_observado, meta_por_mes, previsoes_12m

previsoes = backtest()
y = series()["ipca"]
meta = metadados()

st.title("Previsão do IPCA")
st.markdown(
    "**Dá para prever a inflação mensal de 1, 3 e 6 meses à frente com erro menor do que um modelo ingênuo? "
    "E Selic e câmbio ajudam?**"
)
st.caption(
    f"Dados do Banco Central (SGS e pesquisa Focus) até {mes(y.index[-1])}, baixados em "
    f"{pd.Timestamp(meta['data_download']):%d/%m/%Y}. Backtest com janela expansiva: em cada mês de "
    f"{mes(previsoes['origem'].min())} a {mes(previsoes['origem'].max())}, cada modelo é treinado só com o "
    f"passado e prevê os 6 meses seguintes — {previsoes['origem'].nunique()} rodadas por modelo."
)

# ── Números principais ───────────────────────────────────────────────────────
modelos_proprios = [m for m in MODELOS if m != FOCUS]
mae = tabela_metricas(previsoes, modelos_proprios)
st.subheader("Menor erro no backtest, por horizonte")
colunas = st.columns(len(HORIZONTES))
for coluna, h in zip(colunas, HORIZONTES):
    melhor = mae[h].idxmin()
    relativo = mae.loc[melhor, h] / mae.loc["Ingênuo", h] - 1
    coluna.metric(f"{h} {'mês' if h == 1 else 'meses'} à frente — {melhor}",
                  f"{num(mae.loc[melhor, h])} p.p.", f"{pct(relativo).replace('−', '-')} vs. ingênuo", delta_color="inverse",  # hífen: o st.metric só reconhece "-" como negativo
                  help="Erro médio absoluto (MAE) em pontos percentuais de IPCA mensal.")

melhor_geral = mae.mean(axis=1).idxmin()
vs_ingenuo = comparar_com(previsoes[previsoes["modelo"].isin(["Ingênuo", melhor_geral])], "Ingênuo")
mae_media = mae.loc["Média histórica"]
vs_focus = comparar_com(previsoes[previsoes["modelo"].isin([FOCUS, melhor_geral])], FOCUS)
mae_focus = tabela_metricas(previsoes, [FOCUS]).loc[FOCUS]

ablacao = pd.concat([
    comparar_com(previsoes[previsoes["modelo"].isin([com, sem])], sem, horizontes=range(1, 7)).loc[com]
    for com, sem in [("Ridge + macro", "Ridge"), ("LightGBM + macro", "LightGBM")]
])
ganho = 1 - ablacao["MAE relativo"]
significativos = (ablacao["p-valor DM"] < 0.05).sum()

st.subheader("Respostas")
st.markdown(f"""
- **Dá para bater o ingênuo? Sim.** O modelo com menor erro no backtest, **{melhor_geral}**, erra
  {pct(vs_ingenuo.loc[(melhor_geral, 1), 'MAE relativo'] - 1)}, {pct(vs_ingenuo.loc[(melhor_geral, 3), 'MAE relativo'] - 1)}
  e {pct(vs_ingenuo.loc[(melhor_geral, 6), 'MAE relativo'] - 1)} em relação a repetir o último IPCA (1, 3 e 6 meses).
  Mas ele **empata com o SARIMA**, um modelo de 3 parâmetros: a diferença nunca é significativa e, mudando o período
  de treino ou de teste, o SARIMA passa à frente (página *Robustez*). Contra a média histórica, o baseline mais
  difícil em 6 meses, a vantagem é pequena ({num(mae.loc[melhor_geral, 6])} contra {num(mae_media[6])} p.p.).
- **Selic e câmbio ajudam? Não de forma consistente.** No backtest original, reduzem o erro do Ridge e do LightGBM
  em {(ganho > 0).sum()} de {len(ganho)} horizontes, em no máximo {num(ganho.max() * 100, 1)}%, sem significância em
  nenhum ({significativos} significativos). Nos testes de robustez, esse ganho some e às vezes vira perda. Veja
  *Selic e câmbio ajudam?*.
- **E contra o mercado?** A mediana do Focus erra bem menos em 1 mês ({num(mae_focus[1])} p.p.), porque a pesquisa
  sai quando metade do mês previsto já passou. De 3 a 6 meses, o {melhor_geral} fica praticamente empatado com ele
  ({num(mae.loc[melhor_geral, 6])} contra {num(mae_focus[6])} p.p. em 6 meses). Veja *Modelos × mercado*.
""")

# ── Próximos meses ───────────────────────────────────────────────────────────
st.subheader("Previsão para os próximos 6 meses")
futuro = futuras_com_intervalos()
y_vivo = series_ao_vivo()["ipca"]
origem = futuro["origem"].max()
disponiveis = [m for m in MODELOS if m in set(futuro["modelo"]) and m not in BASELINES]
r1, r2 = st.columns([3, 2])
escolhidos = r1.multiselect("Modelos", disponiveis, default=[m for m in ["SARIMA", "Ridge + macro", FOCUS]
                                                            if m in disponiveis])
com_faixa = r2.selectbox("Faixa de 80% de", ["nenhum", *escolhidos],
                         index=escolhidos.index("Ridge + macro") + 1 if "Ridge + macro" in escolhidos else 0,
                         help="Intervalo empírico, a partir dos erros que o modelo cometeu no passado: "
                              "em cerca de 80% dos meses o IPCA ficou dentro dele.")

historico = y_vivo.loc[origem - pd.DateOffset(months=23):origem]
fig = go.Figure()
fig.add_scatter(x=historico.index, y=historico.values, name="IPCA observado", mode="lines+markers",
                line={"color": "#0b0b0b", "width": 2}, marker={"size": 5}, hovertemplate="%{y:.2f}%")
if com_faixa != "nenhum":
    faixa = futuro[futuro["modelo"] == com_faixa].dropna(subset=["inf"]).set_index("alvo").sort_index()
    ultimo = historico.iloc[-1]
    adicionar_faixa(fig, [historico.index[-1], *faixa.index], [ultimo, *faixa["inf"]], [ultimo, *faixa["sup"]],
                    com_faixa)
for nome in escolhidos:
    serie = futuro[futuro["modelo"] == nome].set_index("alvo")["previsto"]
    serie = pd.concat([historico.iloc[-1:], serie])  # liga a previsão ao último valor observado
    e = estilo(nome)
    fig.add_scatter(x=serie.index, y=serie.values, name=nome, mode="lines+markers",
                    line={"color": e["cor"], "dash": e["traco"], "width": 2.5},
                    marker={"symbol": e["marcador"], "size": 9}, hovertemplate="%{y:.2f}%")
fig.add_vline(x=origem, line={"color": "#a3a29d", "dash": "dot", "width": 1})
fig.add_hline(y=0, line={"color": "#a3a29d", "width": 0.8})
st.plotly_chart(layout(fig, f"IPCA mensal: últimos 24 meses e previsão a partir de {mes(origem)}",
                       eixo_y="% ao mês"), width="stretch")

if escolhidos:
    tabela = (futuro[futuro["modelo"].isin(escolhidos)]
              .pivot_table(index="modelo", columns="alvo", values="previsto").loc[escolhidos])
    acumulado = ((1 + tabela / 100).prod(axis=1) - 1) * 100
    tabela.columns = [mes(c) for c in tabela.columns]
    tabela["acumulado"] = acumulado
    st.dataframe(tabela.style.format(lambda v: num(v, 2) + "%"), width="stretch")
    if com_faixa != "nenhum":
        faixa = futuro[futuro["modelo"] == com_faixa].set_index("alvo").sort_index()
        st.caption(f"Faixa de 80% do {com_faixa}: " + "; ".join(
            f"{mes(alvo)} de {num(linha['inf'], 2)}% a {num(linha['sup'], 2)}%" for alvo, linha in faixa.iterrows()))
    if FOCUS in escolhidos:
        pesquisa = futuro.loc[futuro["modelo"] == FOCUS, "data_pesquisa"].iloc[0]
        st.caption(f"Focus: mediana da pesquisa de {pd.Timestamp(pesquisa):%d/%m/%Y}, a última até o dia 15 do mês "
                   "seguinte ao último IPCA conhecido (mesma regra do backtest).")
# ── Inflação em 12 meses ─────────────────────────────────────────────────────
st.subheader("E a inflação em 12 meses?")
doze = previsoes_12m(futuro[futuro["modelo"].isin(escolhidos)], y_vivo)
observado_12m = acumulado_12m_observado(y_vivo).loc[origem - pd.DateOffset(months=23):origem]
meta = meta_por_mes(pd.date_range(observado_12m.index[0], futuro["alvo"].max(), freq="MS"))
fig = go.Figure()
fig.add_scatter(x=list(meta.index) + list(meta.index[::-1]), y=list(meta["teto"]) + list(meta["piso"][::-1]),
                fill="toself", fillcolor="rgba(27, 175, 122, 0.12)", line={"width": 0}, mode="lines",
                hoverinfo="skip", name="tolerância da meta")
fig.add_scatter(x=meta.index, y=meta["centro"], mode="lines", name="centro da meta",
                line={"color": "#1baf7a", "dash": "dash", "width": 1}, hovertemplate="%{y:.2f}%")
fig.add_scatter(x=observado_12m.index, y=observado_12m.values, name="IPCA 12 meses observado",
                mode="lines+markers", line={"color": "#0b0b0b", "width": 2}, marker={"size": 5},
                hovertemplate="%{y:.2f}%")
for nome in escolhidos:
    serie = pd.concat([observado_12m.iloc[-1:], doze[doze["modelo"] == nome].set_index("alvo")["previsto"]])
    e = estilo(nome)
    fig.add_scatter(x=serie.index, y=serie.values, name=nome, mode="lines+markers",
                    line={"color": e["cor"], "dash": e["traco"], "width": 2.5},
                    marker={"symbol": e["marcador"], "size": 9}, hovertemplate="%{y:.2f}%")
fig.add_vline(x=origem, line={"color": "#a3a29d", "dash": "dot", "width": 1})
st.plotly_chart(layout(fig, "IPCA acumulado em 12 meses: observado e previsto", eixo_y="% em 12 meses"),
                width="stretch")
if escolhidos:
    ultimo = doze[doze["h"] == doze["h"].max()].set_index("modelo")["previsto"]
    st.markdown(f"Em **{mes(futuro['alvo'].max())}**, a inflação em 12 meses prevista é de " + "; ".join(
        f"**{num(ultimo[m], 2)}%** ({m})" for m in escolhidos if m in ultimo.index)
        + f". A meta é {num(META, 1)}%, com tolerância até {num(META + TOLERANCIA, 1)}%.")
st.caption("O acumulado junta os meses já conhecidos com as previsões mensais de cada modelo. Seis meses à frente, o "
           "erro típico no backtest passa de 1 ponto percentual (notebook 06).")

st.caption(f"Previsão registrada em {pd.Timestamp(futuro['registrado_em'].iloc[0]):%d/%m/%Y}, com o IPCA até "
           f"{mes(origem)}; atualizada todo mês, sozinha, quando o IBGE divulga um IPCA novo (última verificação: "
           f"{pd.Timestamp(status_ao_vivo()['ultima_atualizacao']):%d/%m/%Y}). O acerto das previsões passadas está "
           "em *Previsões ao vivo*.")
