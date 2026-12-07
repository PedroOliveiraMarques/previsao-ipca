# Previsão do IPCA

Previsão da inflação mensal (IPCA) a partir de séries do Banco Central (SGS).

**App com os resultados:** [previsao-ipca.streamlit.app](https://previsao-ipca.streamlit.app/) — compare modelos,
monte combinações e veja os modelos contra a expectativa do mercado.

## Etapas

1. **Coleta** (`src/coleta.py`) — IPCA, Selic e câmbio mensais do SGS, desde 2003, e expectativas do mercado (Focus). ✅
2. **Análise exploratória** (`notebooks/01_eda.ipynb`) ✅ — figuras em `reports/figures/`
3. **Backtest, baselines e modelos clássicos** (`notebooks/02_baselines_classicos.ipynb`, `src/avaliacao.py`, `src/modelos.py`) ✅
4. **Modelos de ML, ablação e comparação com o mercado** (`notebooks/03_modelos_ml_backtest.ipynb`) ✅
5. **Intervalos de previsão** (`notebooks/04_intervalos.ipynb`, `src/intervalos.py`) ✅ — intervalos empíricos de 80% para todos os modelos e sua calibração.
   - **Robustez** (`notebooks/05_robustez.ipynb`, `src/robustez.py`) ✅ — as conclusões em 7 cenários alternativos (janela móvel, outro período de treino e de teste, outros hiperparâmetros).
   - **IPCA em 12 meses** (`notebooks/06_ipca_12_meses.ipynb`, `src/acumulado.py`) ✅ — previsões mensais convertidas no acumulado em 12 meses e comparadas à meta.
   - **Modelos híbridos** (`notebooks/07_hibridos.ipynb`, `src/hibridos.py`) ✅ — Focus e IPCA-15 (prévia do IBGE) como variáveis, respeitando a data em que cada informação sai.
6. **App** (`app.py`, páginas em `paginas/`) ✅ — resumo, comparação e combinação de modelos, intervalos, ablação, modelos × mercado e previsões ao vivo. Rodar com `.venv/bin/streamlit run app.py`; só lê `data/processed/` e `data/live/`.
7. **Previsões ao vivo** (`src/ao_vivo.py`, `.github/workflows/atualizacao-mensal.yml`) ✅ — todo mês, quando o IBGE divulga o IPCA, uma GitHub Action registra as previsões dos 6 meses seguintes em `data/live/previsoes_registradas.csv` (só acréscimo). O estudo (`data/raw/` e notebooks) fica congelado em out/2026.

## Resultados (backtest jan/2015 a out/2026)

Janela expansiva com 142 origens; em cada uma o modelo treina com todo o passado e prevê 1 a 6 meses à frente.
MAE em pontos percentuais:

| Modelo | 1 mês | 3 meses | 6 meses |
|---|---|---|---|
| Ingênuo (repete o último valor) | 0,296 | 0,387 | 0,412 |
| Ingênuo sazonal | 0,380 | 0,377 | 0,380 |
| Média histórica | 0,315 | 0,310 | 0,308 |
| ETS(A,N,A) | 0,264 | 0,313 | 0,322 |
| **SARIMA(1,0,0)(1,0,0)₁₂** | **0,258** | **0,285** | **0,300** |
| SARIMAX (+ Selic e câmbio) | 0,259 | 0,289 | 0,304 |
| Ridge (defasagens do IPCA + mês) | 0,260 | 0,286 | 0,296 |
| **Ridge + Selic e câmbio** | **0,256** | **0,281** | **0,291** |
| LightGBM | 0,267 | 0,306 | 0,314 |
| LightGBM + Selic e câmbio | 0,261 | 0,304 | 0,309 |
| *Focus — mediana do mercado (referência)* | *0,144* | *0,272* | *0,290* |

- O SARIMA bate o ingênuo em todos os horizontes (−13% em 1 mês, −26% em 3 e −27% em 6; Diebold-Mariano p < 0,01).
- Em 3 e 6 meses, o baseline mais difícil é a média histórica: o SARIMA a bate em 3 meses (−8%, p = 0,02), mas
  não em 6 (−2,5%, p = 0,38).
- Selic e câmbio, defasados em 6 meses para não haver vazamento, não melhoraram o SARIMA.
- O **Ridge + Selic e câmbio** tem o menor erro em todos os horizontes, mas **empata com o SARIMA** (diferenças de 1
  a 3%, p ≥ 0,29) — e, nos testes de robustez, o SARIMA passa à frente com janela móvel ou treino desde 2008. O
  LightGBM, com os mesmos atributos, erra mais que o Ridge em todos os cenários e hiperparâmetros testados: a não
  linearidade não ajuda nesta série.
- Ablação: nos modelos de ML, Selic e câmbio reduzem o erro em 11 de 12 combinações (1 a 4%), sem significância — e
  o ganho não é estável: some com janela móvel e vira perda com teste a partir de 2018. **Não há evidência de que
  Selic e câmbio ajudem a prever o IPCA mensal.**
- O mercado (Focus) erra 44% menos em 1 mês, com a vantagem de já ter visto metade do mês previsto; de 3 a 6 meses,
  o Ridge + macro empata com ele (p ≥ 0,59).
- **Intervalos de 80%** feitos com os erros passados de cada modelo cobrem de 73% a 77% dos meses — um pouco
  estreitos, quase só por causa de 2020–23 (cobertura de 60–75%, contra 82–94% em 2024–26). O intervalo teórico do
  SARIMA é otimista demais (63% em 1 mês). No interval score, o Ridge + macro é o melhor em 3 e 6 meses, à frente
  até do Focus em 6.
- **IPCA em 12 meses:** o mercado fica à frente em todos os horizontes (1,12 contra 1,18 p.p. do Ridge + macro em 6
  meses), porque o primeiro mês, onde ele tem vantagem de informação, entra em todas as somas. Ninguém — modelos nem
  Focus — antecipou a alta de 2021–22 com 6 meses de antecedência.
- **Modelos híbridos:** a vantagem do Focus em 1 mês é informação, não método. Com o IPCA-15 do mês (que sai por
  volta do dia 25), o erro do Ridge em 1 mês cai de 0,26 para 0,145 p.p., o nível do Focus no dia 15. Mas no fim do
  mês o mercado também já viu a prévia: Ridge com IPCA-15 + Focus empata com ele (0,093 contra 0,094 p.p.; p = 0,89).
  Nenhuma combinação de modelo e mercado bate o Focus de forma significativa.

## Principais achados da análise exploratória

- O IPCA mensal é **estacionário** e tem **memória curta** (autocorrelação de 0,54 em 1 mês, 0,15 em 3), com
  sazonalidade moderada: mais alto de dezembro a março, mais baixo de junho a agosto.
- Selic e câmbio em nível não são estacionários; entram nos modelos como diferença mensal e variação % mensal.
- O câmbio tem correlação com o IPCA de 4 e 7 meses depois (repasse cambial); a Selic, nenhuma relevante. Sinais
  fracos — quem decide se ajudam é a ablação com backtest.
- A volatilidade do IPCA dobrou em 2020–23 em relação a 2009–14: os erros serão reportados também por período.
- Baseline a bater: o ingênuo (repetir o último valor) erra em média 0,24 p.p. em 1 mês e 0,37 p.p. em 6; o
  ingênuo sazonal (mesmo mês do ano anterior), 0,31 p.p.

## Séries usadas

| Coluna | Série SGS | Descrição |
|---|---|---|
| `ipca` | 433 | IPCA — variação mensal (%) |
| `selic` | 4390 | Selic acumulada no mês (%) |
| `cambio` | 3698 | Dólar (venda), média mensal (R$/US$) |

Período: desde jan/2003, com o regime de metas de inflação já consolidado.

## Dados

- **Baixar e usar são etapas separadas.** `src/coleta.py` baixa do SGS uma vez e grava a cópia bruta em
  `data/raw/series_bcb.csv`. Os notebooks e o resto de `src/` só leem essa cópia (`carregar_series()`), sem chamar a API,
  então quem clonar o repositório trabalha com exatamente os mesmos números.
- **Corte no último mês completo das três séries**, descoberto pelo código: a Selic e o câmbio saem no início do mês
  seguinte, mas o IPCA só é divulgado pelo IBGE entre os dias 8 e 11. O mês corrente nunca entra (a Selic dele ainda
  está acumulada só até a data do download).
- **Metadados** em `data/raw/metadados.json`: data do download, período, códigos das séries e versão do `python-bcb`.
- **Formato largo** (uma coluna por série, uma linha por mês): as três séries têm a mesma frequência e o mesmo índice
  mensal, e os modelos usam cada variável como uma coluna (com suas defasagens), então o formato largo já é o que a
  modelagem consome.

## Expectativas do mercado (Focus)

`data/raw/focus_ipca_mensal.csv`: mediana das expectativas para o IPCA de cada mês (`ExpectativaMercadoMensais`,
`baseCalculo` 0), uma linha por data de pesquisa e mês de referência, desde dez/2014. Para a origem t do backtest
usa-se a última pesquisa até o dia 15 de t+1, já depois da divulgação do IPCA de t (`previsoes_focus` em
`src/avaliacao.py`).

## Como rodar

Requer Python 3.14 (fixado em `.python-version`). Com o [uv](https://docs.astral.sh/uv/), que baixa essa versão
sozinho se ela não estiver instalada:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt

# refaz tudo a partir de data/raw/: executa os notebooks em ordem e regrava saídas, figuras e data/processed/
.venv/bin/python -m src.pipeline                 # ~3,5 min; os números saem idênticos
.venv/bin/python -m src.pipeline --baixar        # antes, baixa de novo do SGS e do Focus (muda os números)
.venv/bin/python -m src.pipeline --notebooks 03_modelos_ml_backtest   # só um notebook

# testes (inclui o de vazamento: nenhum modelo pode usar dados posteriores à origem)
.venv/bin/python -m pytest -q tests
```

Os testes rodam no GitHub Actions a cada push (`.github/workflows/testes.yml`).
