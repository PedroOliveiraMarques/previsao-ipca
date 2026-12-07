import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from paginas.comum import (FOCUS, MODELOS, adicionar_faixa, backtest, com_combinacao, com_intervalos, estilo,
                           filtrar_periodo, grafico_por_horizonte, layout, num, p_valor, pct, periodo, tabela_metricas)
from src.intervalos import avaliar_intervalos
from src.avaliacao import HORIZONTE_MAX, comparar_com
from src.resultados import alinhar, nome_combinacao

st.title("Comparar modelos")
st.markdown(
    "Escolha os modelos, o período e, se quiser, monte uma **combinação** — a média simples das previsões de dois ou "
    "mais modelos. Combinar previsões costuma reduzir o erro, porque os erros de modelos diferentes se compensam em "
    "parte."
)

with st.expander("O que é cada modelo"):
    st.markdown("""
| Modelo | Ideia |
|---|---|
| Ingênuo | repete o último IPCA |
| Ingênuo sazonal | repete o IPCA do mesmo mês do ano anterior |
| Média histórica | média de todo o histórico de treino |
| ETS(A,N,A) | suavização exponencial com sazonalidade |
| SARIMA | AR(1) + AR sazonal de 12 meses |
| SARIMAX | o SARIMA com Selic e câmbio (defasados em 6 meses) |
| Ridge | regressão linear penalizada com 12 defasagens do IPCA, médias móveis e o mês do alvo |
| LightGBM | árvores de decisão (gradient boosting) com os mesmos atributos do Ridge |
| *+ macro* | o mesmo modelo com defasagens da Selic e do câmbio |
| Focus (mercado) | mediana das expectativas dos economistas na pesquisa Focus do Banco Central |
""")

# ── Controles ────────────────────────────────────────────────────────────────
c1, c2 = st.columns([3, 2])
selecionados = c1.multiselect("Modelos", MODELOS, default=["Ingênuo", "Média histórica", "SARIMA", "Ridge + macro"])
na_combinacao = c2.multiselect("Combinação (média de 2 ou mais modelos)", [m for m in MODELOS if m != FOCUS],
                               default=["SARIMA", "Ridge + macro"])
anos_disponiveis = sorted(backtest()["alvo"].dt.year.unique())
c3, c4, c5 = st.columns([3, 1, 2])
anos = c3.select_slider("Período dos meses previstos", options=anos_disponiveis,
                        value=(anos_disponiveis[0], anos_disponiveis[-1]))
metrica = c4.radio("Métrica", ["MAE", "RMSE"], horizontal=True,
                   help="MAE: erro médio absoluto. RMSE: raiz do erro quadrático médio, que pesa mais os erros grandes.")
mesmos_alvos = c5.toggle("Comparar só nos mesmos meses", value=True,
                         help="O Focus não tem pesquisa para alguns meses; ligado, todos os modelos são medidos "
                              "exatamente nos mesmos alvos.")

combinacao = tuple(na_combinacao) if len(na_combinacao) >= 2 else ()
modelos = list(selecionados) + ([nome_combinacao(combinacao)] if combinacao else [])
if not modelos:
    st.info("Escolha pelo menos um modelo.")
    st.stop()

previsoes = filtrar_periodo(com_combinacao(combinacao), anos)
previsoes = alinhar(previsoes, modelos) if mesmos_alvos else previsoes[previsoes["modelo"].isin(modelos)]
st.caption(f"{previsoes['alvo'].nunique()} meses previstos entre {anos[0]} e {anos[1]}.")

# ── Erro por horizonte ───────────────────────────────────────────────────────
tabela = tabela_metricas(previsoes, modelos, metrica)
st.plotly_chart(grafico_por_horizonte(tabela, f"{metrica} por horizonte — quanto menor, melhor",
                                      f"{metrica} (p.p.)"), width="stretch")
destaque = tabela.style.format(num).highlight_min(axis=0, props="font-weight: bold; background-color: #e3eefb")
st.dataframe(destaque, width="stretch")

# ── Previsto × real ──────────────────────────────────────────────────────────
st.subheader("Previsto × observado")
e1, e2 = st.columns([3, 2])
h = e1.select_slider("Horizonte", options=list(range(1, HORIZONTE_MAX + 1)), value=1,
                     format_func=lambda k: f"{k} {'mês' if k == 1 else 'meses'} à frente")
com_faixa = e2.selectbox("Faixa de 80% de", ["nenhum", *modelos],
                         index=min(len(modelos), 1 + next((i for i, m in enumerate(modelos)
                                                            if m not in ("Ingênuo", "Média histórica")), 0)),
                         help="Intervalo empírico: vem dos erros que o modelo cometeu antes de cada previsão.")
do_h = previsoes[previsoes["h"] == h]
real = do_h.drop_duplicates("alvo").set_index("alvo")["real"].sort_index()
fig = go.Figure()
intervalos = filtrar_periodo(com_intervalos(combinacao), anos)
if com_faixa != "nenhum":
    faixa = (intervalos[(intervalos["modelo"] == com_faixa) & (intervalos["h"] == h)]
             .dropna(subset=["inf"]).set_index("alvo").sort_index())
    adicionar_faixa(fig, faixa.index, faixa["inf"], faixa["sup"], com_faixa)
fig.add_scatter(x=real.index, y=real.values, name="IPCA observado", line={"color": "#0b0b0b", "width": 2},
                hovertemplate="%{y:.2f}%")
for nome in modelos:
    serie = do_h[do_h["modelo"] == nome].set_index("alvo")["previsto"].sort_index()
    e = estilo(nome)
    fig.add_scatter(x=serie.index, y=serie.values, name=nome, line={"color": e["cor"], "dash": e["traco"], "width": 1.8},
                    hovertemplate="%{y:.2f}%")
fig.add_hline(y=0, line={"color": "#a3a29d", "width": 0.8})
st.plotly_chart(layout(fig, f"Previsões feitas {h} {'mês' if h == 1 else 'meses'} antes × IPCA observado",
                       eixo_y="% ao mês", altura=460), width="stretch")

# ── Intervalos ───────────────────────────────────────────────────────────────
st.subheader("A incerteza está bem medida?")
st.markdown(
    "Cada previsão tem um **intervalo de 80%**, calculado com os erros que o modelo cometeu no mesmo horizonte "
    "antes daquela data. Se a incerteza está bem medida, o IPCA real cai dentro do intervalo em cerca de **80%** "
    "dos meses. O *interval score* junta largura e acerto: penaliza intervalos largos e, mais ainda, o real fora "
    "deles (quanto menor, melhor)."
)
calibracao = avaliar_intervalos(intervalos[intervalos["modelo"].isin(modelos) & (intervalos["h"] == h)],
                                por=["modelo"]).reindex(modelos).dropna(subset=["n"])
st.dataframe(pd.DataFrame({
    "cobertura": calibracao["cobertura"].map(lambda c: f"{c:.0%}"),
    "largura média (p.p.)": calibracao["largura"].map(num),
    "interval score": calibracao["score"].map(num),
    "meses avaliados": calibracao["n"].astype(int),
}), width="stretch")
st.caption("Os intervalos começam em 2017, quando cada modelo já tem 2 anos de erros conhecidos. Em 2020–23 todos "
           "ficaram estreitos demais (a alta da inflação superou os erros vistos antes); em 2024–26, largos. "
           "Detalhes no notebook 04.")

# ── Erro por período ─────────────────────────────────────────────────────────
st.subheader("Erro por período")
st.caption("2020–23 foi o período mais volátil (pandemia e alta da inflação); 2024–26, o mais calmo.")
por_periodo = (do_h.assign(periodo=periodo(do_h["alvo"])).dropna(subset=["periodo"])
               .groupby(["periodo", "modelo"])["erro"].apply(lambda e: e.abs().mean()).unstack("modelo"))
fig = go.Figure()
for nome in modelos:
    if nome in por_periodo:
        fig.add_bar(x=por_periodo.index, y=por_periodo[nome], name=nome, marker_color=estilo(nome)["cor"],
                    marker_pattern_shape="/" if estilo(nome)["traco"] == "dash" else "",
                    hovertemplate="%{y:.3f}")
fig.update_layout(barmode="group", hovermode="closest")
st.plotly_chart(layout(fig, f"MAE por período — {h} {'mês' if h == 1 else 'meses'} à frente", eixo_y="MAE (p.p.)"),
                width="stretch")

# ── Teste de Diebold-Mariano ─────────────────────────────────────────────────
st.subheader("A diferença entre dois modelos é real ou acaso?")
st.markdown(
    "O **teste de Diebold-Mariano** (com a correção de Harvey, Leybourne e Newbold para amostras pequenas) compara "
    "os erros de dois modelos nos mesmos meses. Um p-valor abaixo de 0,05 indica uma diferença que dificilmente "
    "seria só acaso."
)
if len(modelos) < 2:
    st.info("Escolha pelo menos dois modelos para comparar.")
else:
    d1, d2 = st.columns(2)
    modelo_a = d1.selectbox("Modelo", modelos, index=len(modelos) - 1)
    modelo_b = d2.selectbox("Contra", [m for m in modelos if m != modelo_a])
    par = alinhar(previsoes, [modelo_a, modelo_b])
    teste = comparar_com(par, modelo_b, horizontes=range(1, HORIZONTE_MAX + 1)).loc[modelo_a]
    linhas = []
    for k, (relativo, p) in teste.iterrows():
        if p < 0.05:
            leitura = f"{modelo_a} erra {'menos' if relativo < 1 else 'mais'} (significativo)"
        else:
            leitura = "empate: diferença não significativa"
        linhas.append({"horizonte": f"{k} {'mês' if k == 1 else 'meses'}",
                       f"MAE de {modelo_a} vs. {modelo_b}": pct(relativo - 1, 1),
                       "p-valor": p_valor(p), "leitura": leitura})
    st.dataframe(linhas, width="stretch", hide_index=True)
