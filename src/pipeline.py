"""Refaz o projeto inteiro com um comando: dados (opcional) → notebooks → figuras.

Os notebooks são executados em ordem, no lugar, e gravam as saídas, as figuras
de reports/figures/ e os resultados do backtest em data/processed/. As
previsões ao vivo, mês a mês, ficam à parte: veja src/ao_vivo.py. Sem
``--baixar``, usa a cópia congelada de data/raw/ e os números saem idênticos.

Uso:
    python -m src.pipeline              # só reexecuta os notebooks
    python -m src.pipeline --baixar     # antes, baixa de novo do SGS e do Focus
    python -m src.pipeline --notebooks 03_modelos_ml_backtest   # só alguns
"""
import argparse
import time

import nbformat
from nbclient import NotebookClient

from src import coleta

PASTA_NOTEBOOKS = coleta.RAIZ / "notebooks"
NOTEBOOKS = ["01_eda", "02_baselines_classicos", "03_modelos_ml_backtest", "04_intervalos", "05_robustez",
             "06_ipca_12_meses", "07_hibridos"]  # 03 e 04 leem resultados anteriores
TEMPO_MAX_CELULA_S = 1800


def executar_notebook(nome: str) -> float:
    """Executa ``notebooks/<nome>.ipynb`` a partir da pasta notebooks/ e grava
    o resultado no mesmo arquivo. Para no primeiro erro. Devolve a duração em s."""
    caminho = PASTA_NOTEBOOKS / f"{nome}.ipynb"
    notebook = nbformat.read(caminho, as_version=4)
    inicio = time.perf_counter()
    NotebookClient(notebook, timeout=TEMPO_MAX_CELULA_S, kernel_name="python3", record_timing=False,
                   resources={"metadata": {"path": str(PASTA_NOTEBOOKS)}}).execute()
    nbformat.write(notebook, caminho)
    return time.perf_counter() - inicio


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baixar", action="store_true", help="baixa de novo os dados do SGS e do Focus")
    parser.add_argument("--notebooks", nargs="+", choices=NOTEBOOKS, default=NOTEBOOKS, metavar="NOME",
                        help=f"quais executar (padrão: todos, nesta ordem: {', '.join(NOTEBOOKS)})")
    args = parser.parse_args(argv)

    if args.baixar:
        print("Baixando dados do SGS e do Focus...")
        df = coleta.coleta_series()
        coleta.salvar(df, coleta.coleta_focus())
        print(f"  {len(df)} meses, até {df.index.max():%m/%Y}")
    for nome in [n for n in NOTEBOOKS if n in args.notebooks]:
        print(f"Executando {nome}...", flush=True)
        print(f"  ok em {executar_notebook(nome):.0f} s")


if __name__ == "__main__":
    main()
