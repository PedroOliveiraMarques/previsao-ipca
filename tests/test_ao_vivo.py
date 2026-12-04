"""O registro de previsões ao vivo só cresce: nada já registrado muda."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ao_vivo import COLUNAS, avaliar, carregar_registro, registrar


def _previsoes(origem: str, valor: float) -> pd.DataFrame:
    origem = pd.Timestamp(origem)
    alvos = pd.date_range(origem, periods=3, freq="MS")[1:]
    return pd.DataFrame({"origem": origem, "alvo": alvos, "h": [1, 2], "modelo": "SARIMA", "previsto": valor,
                         "data_pesquisa": pd.NaT, "registrado_em": pd.Timestamp("2026-12-04")})[COLUNAS]


def test_registrar_acrescenta_origem_nova():
    registro = registrar(_previsoes("2026-10-01", 0.3), _previsoes("2026-11-01", 0.4))
    assert sorted(registro["origem"].dt.month.unique()) == [10, 11]
    assert len(registro) == 4


def test_registrar_nao_reescreve_origem_existente():
    original = _previsoes("2026-10-01", 0.3)
    registro = registrar(original, _previsoes("2026-10-01", 9.9))  # mesma origem, outro valor
    pd.testing.assert_frame_equal(registro, original)


def test_registrar_no_registro_vazio():
    registro = registrar(pd.DataFrame(columns=COLUNAS), _previsoes("2026-10-01", 0.3))
    assert len(registro) == 2


def test_avaliar_so_alvos_que_ja_aconteceram():
    y = pd.Series([0.25], index=[pd.Timestamp("2026-11-01")])
    avaliadas = avaliar(_previsoes("2026-10-01", 0.3), y)
    assert len(avaliadas) == 1
    assert avaliadas["erro"].iloc[0] == 0.3 - 0.25


def test_registro_versionado_tem_uma_previsao_por_origem_alvo_modelo():
    registro = carregar_registro()
    assert not registro.duplicated(["origem", "alvo", "modelo"]).any()
