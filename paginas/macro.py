import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from paginas.comum import CORES, backtest, filtrar_periodo, layout, num, p_valor, pct
from src.avaliacao import HORIZONTE_MAX, comparar_com

st.title("Selic e câmbio ajudam a prever o IPCA?")
st.markdown("""
Cada par abaixo é **o mesmo modelo com e sem** as variáveis macro (Selic em diferença mensal e câmbio em variação %
mensal). A razão entre os erros isola a contribuição delas — é a chamada **ablação**.

- **SARIMA × SARIMAX:** no SARIMAX, Selic e câmbio entram com 6 meses de defasagem, porque o modelo precisa dos
  valores delas nos meses que está prevendo.
- **Ridge e LightGBM:** usam a Selic e o câmbio até o mês da previsão, com várias defasagens. Por isso aproveitam o
  repasse cambial de 4 a 7 meses visto na análise exploratória.
""")

PARES = {"SARIMA": ("SARIMAX (Selic + câmbio)", "SARIMA"), "Ridge": ("Ridge + macro", "Ridge"),
         "LightGBM": ("LightGBM + macro", "LightGBM")}

anos_disponiveis = sorted(backtest()["alvo"].dt.year.unique())
anos = st.select_slider("Período dos meses previstos", options=anos_disponiveis,
                        value=(anos_disponiveis[0], anos_disponiveis[-1]))
previsoes = filtrar_periodo(backtest(), anos)

ablacao = pd.concat({
    familia: comparar_com(previsoes[previsoes["modelo"].isin([com, sem])], sem,
                          horizontes=range(1, HORIZONTE_MAX + 1)).loc[com]
    for familia, (com, sem) in PARES.items()
}, names=["família"])

fig = go.Figure()
for familia in PARES:
    bloco = ablacao.loc[familia]
    variacao = (bloco["MAE relativo"] - 1) * 100
    texto = ["*" if p < 0.05 else "" for p in bloco["p-valor DM"]]
    fig.add_bar(x=bloco.index, y=variacao, name=familia, marker_color=CORES[familia], text=texto,
                textposition="outside", customdata=bloco["p-valor DM"],
                hovertemplate="%{y:+.1f}% (p-valor %{customdata:.3f})")
fig.add_hline(y=0, line={"color": "#52514e", "width": 1})
fig.update_layout(barmode="group", hovermode="closest")
fig.update_xaxes(tickvals=list(range(1, HORIZONTE_MAX + 1)))
st.plotly_chart(layout(fig, "Variação do erro com Selic e câmbio — abaixo de zero, elas ajudam (* = p < 0,05)",
                       "horizonte (meses à frente)", "variação do MAE (%)"), width="stretch")

tabela = pd.DataFrame({
    "variação do MAE": ablacao["MAE relativo"].map(lambda r: pct(r - 1, 1)),
    "p-valor": ablacao["p-valor DM"].map(p_valor),
}).unstack("h")
tabela.columns = [f"{c} h={h}" for c, h in tabela.columns]
st.dataframe(tabela, width="stretch")

ajudam = (ablacao["MAE relativo"] < 1).sum()
significativas = (ablacao["p-valor DM"] < 0.05).sum()
st.subheader("Leitura")
st.markdown(f"""
Entre {anos[0]} e {anos[1]}, Selic e câmbio reduzem o erro em **{ajudam} de {len(ablacao)}** combinações de modelo e
horizonte, e a diferença é estatisticamente significativa em **{significativas}**. Ganhos de poucos por cento,
medidos em cerca de {previsoes['origem'].nunique()} previsões por horizonte, não se distinguem do acaso.

O sinal existe — o Ridge dá peso ao câmbio de 4 e 7 meses antes do mês previsto, o repasse cambial que a teoria
prevê —, mas é fraco perto do que o próprio passado do IPCA e a sazonalidade já explicam. E não é estável: nos
testes da página *Robustez*, o pequeno ganho some com janela móvel de treino e vira perda quando o teste começa em
2018. Mude o período acima para ver como a conclusão muda entre anos calmos e agitados.
""")
st.caption(f"Erro médio de referência (sem macro, {anos[0]}–{anos[1]}): " + "; ".join(
    f"{familia} {num(previsoes.loc[previsoes['modelo'] == sem, 'erro'].abs().mean())} p.p."
    for familia, (_, sem) in PARES.items()))
