"""App com os resultados do projeto. Rodar com:

    streamlit run app.py

Só lê os resultados gravados pelo pipeline em data/processed/ e o registro ao
vivo em data/live/ (não treina modelos nem chama APIs); as páginas estão em paginas/.
"""
import streamlit as st

st.set_page_config(page_title="Previsão do IPCA", page_icon="📈", layout="wide")

# Títulos com fundo azul-claro (título da página mais forte, subtítulos mais leves).
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] h1 {
    background: #dcebfc; border-left: 6px solid #2a78d6; border-radius: 6px;
    padding: 0.5rem 1rem; margin-bottom: 0.75rem; color: #0b2a4e;
}
[data-testid="stMainBlockContainer"] h2, [data-testid="stMainBlockContainer"] h3 {
    background: #eef5fd; border-left: 4px solid #2a78d6; border-radius: 4px;
    padding: 0.3rem 0.8rem; margin-top: 1.25rem; color: #0b2a4e;
}
</style>
""", unsafe_allow_html=True)

paginas = st.navigation([
    st.Page("paginas/resumo.py", title="Resumo", icon=":material/home:", default=True),
    st.Page("paginas/comparar.py", title="Comparar modelos", icon=":material/compare_arrows:"),
    st.Page("paginas/macro.py", title="Selic e câmbio ajudam?", icon=":material/currency_exchange:"),
    st.Page("paginas/mercado.py", title="Modelos × mercado", icon=":material/groups:"),
    st.Page("paginas/robustez.py", title="Robustez", icon=":material/verified:"),
    st.Page("paginas/ao_vivo.py", title="Previsões ao vivo", icon=":material/sensors:"),
])
st.sidebar.caption(
    "Projeto de portfólio: previsão do IPCA mensal com dados públicos do Banco Central. "
    "[Código no GitHub](https://github.com/PedroOliveiraMarques/previsao-ipca)"
)
paginas.run()
