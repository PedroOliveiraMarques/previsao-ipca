import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from paginas.comum import CORES, estilo, layout, num, pct
from src.avaliacao import HORIZONTE_MAX, comparar_com
from src.robustez import MODELOS, carregar_cenarios

st.title("Robustez: as conclusões dependem de escolhas arbitrárias?")
st.markdown("""
O backtest tem escolhas que poderiam ter sido outras: o teste começa em 2015, o treino em 2004, cada modelo usa
todo o histórico (janela expansiva), o LightGBM tem certos hiperparâmetros. Se uma conclusão só vale com essas
escolhas exatas, é um acidente, não uma conclusão. Aqui cada escolha muda, uma de cada vez:

| Cenário | O que muda |
|---|---|
| Janela móvel de 10 anos | cada modelo treina só com os 120 meses anteriores à previsão |
| Treino desde 2008 | descarta 2004–07 do treino |
| LightGBM mais raso / mais fundo / com mais árvores | só os hiperparâmetros do LightGBM |
| Teste a partir de 2018 | avalia só os meses de 2018 em diante |
| Sem 2020–23 no teste | tira da avaliação os anos da alta da inflação pós-pandemia |
""")


@st.cache_data
def cenarios() -> pd.DataFrame:
    return carregar_cenarios()


dados = cenarios()
ordem = list(dict.fromkeys(dados["cenario"]))
h_max = st.select_slider("Horizontes considerados", options=list(range(1, HORIZONTE_MAX + 1)), value=HORIZONTE_MAX,
                         format_func=lambda k: f"1 a {k} {'mês' if k == 1 else 'meses'}",
                         help="O erro de cada modelo é a média do MAE nos horizontes de 1 até o escolhido.")
dados = dados[dados["h"] <= h_max]
mae = dados.assign(abs=dados["erro"].abs()).groupby(["cenario", "modelo", "h"])["abs"].mean() \
    .groupby(["cenario", "modelo"]).mean().unstack("modelo").loc[ordem, MODELOS]
relativo = (mae.div(mae["SARIMA"], axis=0) - 1) * 100

fig = go.Figure()
for nome in ["Média histórica", "Ridge", "Ridge + macro", "LightGBM", "LightGBM + macro"]:
    e = estilo(nome)
    vazio = nome in ("Ridge", "LightGBM")
    fig.add_scatter(x=relativo[nome], y=ordem, mode="markers", name=nome,
                    marker={"symbol": e["marcador"] + ("-open" if vazio else ""), "size": 13, "color": e["cor"],
                            "line": {"width": 2, "color": e["cor"]}},
                    hovertemplate="%{x:+.1f}% vs. SARIMA")
fig.add_vline(x=0, line={"color": CORES["SARIMA"], "width": 3},
              annotation_text="SARIMA", annotation_position="top")
fig.update_yaxes(autorange="reversed")
fig.update_layout(hovermode="closest")
st.plotly_chart(layout(fig, "Erro médio de cada modelo em relação ao SARIMA — à esquerda, erra menos",
                       eixo_x="MAE em relação ao SARIMA (%)", altura=460), width="stretch")

st.subheader("O que resiste e o que não resiste")
linhas = []
for cenario in ordem:
    d = dados[dados["cenario"] == cenario]
    horizontes = range(1, h_max + 1)
    vs_ingenuo = comparar_com(d[d["modelo"].isin(["Ingênuo", "SARIMA"])], "Ingênuo", horizontes=horizontes)
    vs_sarima = comparar_com(d[d["modelo"].isin(["SARIMA", "Ridge + macro"])], "SARIMA", horizontes=horizontes)
    linhas.append({
        "cenário": cenario,
        "menor erro": mae.loc[cenario].idxmin(),
        "SARIMA bate o ingênuo": "sim" if ((vs_ingenuo["p-valor DM"] < 0.05)
                                           & (vs_ingenuo["MAE relativo"] < 1)).all() else "não em todo h",
        "Ridge + macro vs. SARIMA": pct(mae.loc[cenario, "Ridge + macro"] / mae.loc[cenario, "SARIMA"] - 1, 1)
                                    + (" (signif.)" if (vs_sarima["p-valor DM"] < 0.05).any() else " (empate)"),
        "Selic e câmbio no Ridge": pct(mae.loc[cenario, "Ridge + macro"] / mae.loc[cenario, "Ridge"] - 1, 1),
        "Selic e câmbio no LightGBM": pct(mae.loc[cenario, "LightGBM + macro"] / mae.loc[cenario, "LightGBM"] - 1, 1),
        "LightGBM + macro vs. Ridge + macro":
            pct(mae.loc[cenario, "LightGBM + macro"] / mae.loc[cenario, "Ridge + macro"] - 1, 1),
    })
st.dataframe(pd.DataFrame(linhas), width="stretch", hide_index=True)
st.caption("Variações em MAE: negativo = erra menos. \"Signif.\" = diferença significativa em algum horizonte "
           "(Diebold-Mariano, p < 0,05).")

vencedores = pd.Series([l["menor erro"] for l in linhas]).value_counts()
st.markdown(f"""
- **Resiste:** bater o ingênuo, com folga, em todos os cenários. SARIMA e Ridge + macro **empatam** sempre — o MAE
  de um fica a no máximo {num(relativo['Ridge + macro'].abs().max(), 1)}% do outro, sem diferença significativa. E
  o LightGBM nunca supera o Ridge, com nenhum dos hiperparâmetros testados.
- **Não resiste:** "o Ridge + macro é o melhor" — ele tem o menor erro em {vencedores.get('Ridge + macro', 0)} de
  {len(ordem)} cenários, e o SARIMA ou o Ridge sem macro nos demais. E "Selic e câmbio ajudam um pouco": o pequeno
  ganho do cenário original some com janela móvel e vira perda no teste a partir de 2018.
""")
st.caption("Detalhes e testes horizonte a horizonte no notebook 05.")
