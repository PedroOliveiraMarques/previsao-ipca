import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from paginas.comum import (BASELINES, FOCUS, MODELOS, backtest, estilo, layout, mes, num, registro, series_ao_vivo,
                           status_ao_vivo, tabela_metricas)
from src.ao_vivo import avaliar

URL_REGISTRO = ("https://github.com/PedroOliveiraMarques/previsao-ipca/commits/main/"
                "data/live/previsoes_registradas.csv")

st.title("Previsões ao vivo")
st.markdown(f"""
O backtest das outras páginas simula previsões no passado. Aqui estão previsões **feitas antes de o IPCA
acontecer**: todo mês, quando o IBGE divulga um IPCA novo, uma rotina automática (GitHub Actions) baixa os dados,
roda todos os modelos e **registra** a previsão para os 6 meses seguintes, junto com a do mercado (Focus) naquela data.

O registro só cresce: nenhuma previsão é reescrita depois de feita, e cada atualização fica no
[histórico do git]({URL_REGISTRO}). Com o tempo, esta página vira o teste mais honesto do projeto.
""")

previsoes = registro()
y = series_ao_vivo()["ipca"]
status = status_ao_vivo()
avaliadas = avaliar(previsoes, y)

c1, c2, c3 = st.columns(3)
c1.metric("Meses com previsão registrada", previsoes["origem"].nunique())
c2.metric("Último IPCA divulgado", f"{mes(y.index[-1])}: {num(y.iloc[-1], 2)}%")
c3.metric("Previsões já conferidas", f"{avaliadas['alvo'].nunique()} meses")
st.caption(f"Última verificação da rotina: {pd.Timestamp(status['ultima_atualizacao']):%d/%m/%Y %H:%M}.")

# ── Desempenho até agora ─────────────────────────────────────────────────────
st.subheader("Acerto até agora")
if avaliadas.empty:
    proximo = previsoes["alvo"].min()
    st.info(f"Ainda não há previsão conferida: a primeira será a de {mes(proximo)}, quando o IBGE divulgar esse IPCA "
            f"(por volta do dia 10 de {mes(proximo + pd.DateOffset(months=1))}). A rotina confere sozinha.")
else:
    modelos = [m for m in MODELOS if m in set(avaliadas["modelo"])]
    ao_vivo = avaliadas.groupby(["modelo", "h"])["erro"].agg(MAE=lambda e: e.abs().mean(), n="size")
    tabela = ao_vivo["MAE"].unstack("h").loc[modelos]
    contagem = ao_vivo["n"].unstack("h").max()
    referencia = tabela_metricas(backtest(), modelos)
    st.markdown("MAE das previsões ao vivo (p.p.), com o MAE do backtest entre parênteses, para comparar:")
    exibida = tabela.copy().astype(object)
    for modelo in tabela.index:
        for h in tabela.columns:
            if pd.notna(tabela.loc[modelo, h]):
                exibida.loc[modelo, h] = f"{num(tabela.loc[modelo, h])} ({num(referencia.loc[modelo, h])})"
    exibida.columns = [f"h={h} (n={contagem[h]})" for h in tabela.columns]
    st.dataframe(exibida.fillna("—"), width="stretch")
    st.caption("Com poucos meses conferidos, o MAE ao vivo oscila muito: um mês atípico pesa bastante. Ele fica "
               "comparável ao do backtest depois de um ou dois anos de registro.")

    escolhidos = st.multiselect("Modelos no gráfico", modelos,
                                default=[m for m in ["SARIMA", "Ridge + macro", FOCUS] if m in modelos])
    um_passo = avaliadas[avaliadas["h"] == 1]
    real = y.loc[um_passo["alvo"].min():]
    fig = go.Figure()
    fig.add_scatter(x=real.index, y=real.values, name="IPCA observado", mode="lines+markers",
                    line={"color": "#0b0b0b", "width": 2}, hovertemplate="%{y:.2f}%")
    for nome in escolhidos:
        serie = um_passo[um_passo["modelo"] == nome].set_index("alvo")["previsto"].sort_index()
        e = estilo(nome)
        fig.add_scatter(x=serie.index, y=serie.values, name=nome, mode="lines+markers",
                        line={"color": e["cor"], "dash": e["traco"], "width": 2},
                        marker={"symbol": e["marcador"], "size": 9}, hovertemplate="%{y:.2f}%")
    st.plotly_chart(layout(fig, "Previsão feita 1 mês antes × IPCA observado", eixo_y="% ao mês"), width="stretch")

# ── Como a previsão de um mês evoluiu ────────────────────────────────────────
st.subheader("Como a previsão de cada mês foi mudando")
st.markdown("Cada mês é previsto até 6 vezes: com 6 meses de antecedência, com 5, e assim por diante. Escolha um "
            "mês para ver como as previsões se ajustaram conforme chegavam dados novos.")
alvos = sorted(previsoes["alvo"].unique())
alvo = st.select_slider("Mês previsto", options=alvos, value=alvos[0], format_func=mes)
do_alvo = previsoes[previsoes["alvo"] == alvo]
proprios = [m for m in MODELOS if m in set(do_alvo["modelo"]) and m not in BASELINES]
fig = go.Figure()
for nome in proprios:
    serie = do_alvo[do_alvo["modelo"] == nome].sort_values("h", ascending=False)
    e = estilo(nome)
    fig.add_scatter(x=[f"{h} {'mês' if h == 1 else 'meses'} antes" for h in serie["h"]], y=serie["previsto"],
                    name=nome, mode="lines+markers", line={"color": e["cor"], "dash": e["traco"], "width": 2},
                    marker={"symbol": e["marcador"], "size": 9}, hovertemplate="%{y:.2f}%")
if pd.Timestamp(alvo) in y.index:
    fig.add_hline(y=y.loc[alvo], line={"color": "#0b0b0b", "dash": "dot", "width": 1.5},
                  annotation_text=f"observado: {num(y.loc[alvo], 2)}%", annotation_position="top left")
st.plotly_chart(layout(fig, f"Previsões para o IPCA de {mes(alvo)}", eixo_y="% ao mês"), width="stretch")
if do_alvo["origem"].nunique() == 1:
    st.caption("Por enquanto há só um registro para este mês; a cada IPCA divulgado entra mais um ponto.")

with st.expander("Todas as previsões registradas"):
    tabela = previsoes.assign(origem=previsoes["origem"].map(mes), alvo=previsoes["alvo"].map(mes),
                              registrado_em=previsoes["registrado_em"].dt.strftime("%d/%m/%Y"))
    st.dataframe(tabela.drop(columns="data_pesquisa"), width="stretch", hide_index=True)
