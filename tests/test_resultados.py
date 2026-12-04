"""Combinação e alinhamento de modelos (usados pelo app)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.resultados import alinhar, combinar


def _previsoes():
    """Dois modelos em três alvos; o modelo B não tem o terceiro."""
    linhas = []
    for alvo, real in [("2020-01-01", 0.5), ("2020-02-01", 0.3), ("2020-03-01", 0.1)]:
        linhas.append(("2019-12-01", alvo, 1, real + 0.2, real, "A"))
        if alvo != "2020-03-01":
            linhas.append(("2019-12-01", alvo, 1, real - 0.1, real, "B"))
    df = pd.DataFrame(linhas, columns=["origem", "alvo", "h", "previsto", "real", "modelo"])
    df[["origem", "alvo"]] = df[["origem", "alvo"]].apply(pd.to_datetime)
    return df.assign(erro=df["previsto"] - df["real"])


def test_alinhar_mantem_so_alvos_comuns():
    alinhado = alinhar(_previsoes(), ["A", "B"])
    assert len(alinhado) == 4
    assert set(alinhado["alvo"].dt.month) == {1, 2}


def test_combinacao_e_a_media_das_previsoes():
    combinada = combinar(_previsoes(), ["A", "B"], nome="A+B")
    assert len(combinada) == 2
    assert (combinada["modelo"] == "A+B").all()
    # A erra +0,2 e B erra -0,1: a média erra +0,05
    assert combinada["erro"].tolist() == pytest.approx([0.05, 0.05])


def test_combinacao_exige_dois_modelos():
    with pytest.raises(ValueError):
        combinar(_previsoes(), ["A"])
