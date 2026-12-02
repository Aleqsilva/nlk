import re
import unittest
from pathlib import Path

import pandas as pd
from wordfreq import zipf_frequency

from funcoes import (
    calcular_zipf_medio,
    calcular_zipf_por_nivel,
    contar_pontuacao,
    contar_pontuacao_por_nivel,
    eh_palavra_canonica,
    extrair_palavras,
    separar_silabas,
)

BASE = Path(__file__).resolve().parent / "dataset_caed"
def extrair_palavras_dataset(limite=100):
    """Obtém palavras reais dos textos do dataset para usar nos testes."""
    if not BASE.exists():
        raise FileNotFoundError(f"Dataset não encontrado: {BASE}")

    palavras = []
    for arquivo in sorted(BASE.rglob("*.txt")):
        texto = arquivo.read_text(encoding="utf-8-sig")
        palavras.extend(re.findall(r"\b[^\W\d_]+\b", texto.lower()))
        if len(palavras) >= limite:
            break

    return palavras[:limite]


def criar_amostra_palavras():
    """Cria uma amostra fixa com palavras conhecidas e palavras do dataset."""
    palavras_dataset = extrair_palavras_dataset(limite=20)
    return ["casa", "banana", "como", "fruta"] + palavras_dataset


class TestFuncoes(unittest.TestCase):
    def test_calcular_zipf_medio(self):
        textos = ["casa casa", "banana"]
        esperado = (
            zipf_frequency("casa", lang="pt") * 2
            + zipf_frequency("banana", lang="pt")
        ) / 3

        self.assertAlmostEqual(calcular_zipf_medio(textos), esperado)
        self.assertGreater(calcular_zipf_medio(["casa"]), 0)
        self.assertEqual(calcular_zipf_medio([]), 0)
        self.assertEqual(calcular_zipf_medio(["123 !!!"]), 0)

    def test_contar_pontuacao(self):
        textos = [
            "Olá, mundo!",
            "Tudo bem? Sim.",
            "Sem pontuação",
        ]

        self.assertEqual(contar_pontuacao(textos), 4)
        self.assertEqual(contar_pontuacao([]), 0)
        self.assertEqual(contar_pontuacao(["abc 123"]), 0)

    def test_metricas_sao_agrupadas_por_nivel(self):
        dados = pd.DataFrame(
            [
                {"nivel": "1_Ensino_Fundamental_I", "texto": "casa!"},
                {"nivel": "1_Ensino_Fundamental_I", "texto": "banana."},
                {"nivel": "2_Ensino_Fundamental_II", "texto": "casa?"},
            ]
        )

        zipf_por_nivel = calcular_zipf_por_nivel(dados)
        pontuacao_por_nivel = contar_pontuacao_por_nivel(dados)

        esperado_zipf_fundamental_i = (
            zipf_frequency("casa", lang="pt")
            + zipf_frequency("banana", lang="pt")
        ) / 2
        self.assertAlmostEqual(
            zipf_por_nivel["1_Ensino_Fundamental_I"],
            esperado_zipf_fundamental_i,
        )
        self.assertGreater(zipf_por_nivel["2_Ensino_Fundamental_II"], 0)
        self.assertEqual(
            pontuacao_por_nivel["1_Ensino_Fundamental_I"],
            2,
        )
        self.assertEqual(
            pontuacao_por_nivel["2_Ensino_Fundamental_II"],
            1,
        )

    def test_separar_silabas(self):
        casos = {
            "casa": ["ca", "sa"],
            "banana": ["ba", "na", "na"],
            "como": ["co", "mo"],
            "fruta": ["fru", "ta"],
            "educação": ["edu", "ca", "ção"],
        }

        for palavra, esperado in casos.items():
            with self.subTest(palavra=palavra):
                silabas = separar_silabas(palavra)
                print(f"{palavra}: {'-'.join(silabas)}")
                self.assertEqual(silabas, esperado)

        self.assertEqual(separar_silabas("casa,"), ["ca", "sa"])
        self.assertEqual(separar_silabas("123"), [])

    def test_eh_palavra_canonica(self):
        casos = [
            ("casa", True),
            ("banana", True),
            ("como", True),
            ("fruta", False),
            ("arroz", False),
            ("árvore", False),
            ("casa,", True),
            ("CASA", True),
            ("", False),
            ("123", False),
            ("casa2", False),
        ]

        for palavra, esperado in casos:
            with self.subTest(palavra=palavra):
                self.assertIs(eh_palavra_canonica(palavra), esperado)

    def test_criar_amostra_palavras_usa_palavras_do_dataset(self):
        amostra = criar_amostra_palavras()

        self.assertGreater(len(amostra), 4)
        self.assertIn("casa", amostra)
        self.assertTrue(all(isinstance(palavra, str) for palavra in amostra))
        self.assertTrue(all(amostra))

    def test_palavras_da_amostra_podem_ser_classificadas(self):
        amostra = criar_amostra_palavras()
        classificadas = [eh_palavra_canonica(palavra) for palavra in amostra]

        self.assertEqual(len(classificadas), len(amostra))
        self.assertTrue(any(classificadas))
        self.assertTrue(any(not classificacao for classificacao in classificadas))

    def test_dataset_tem_textos_em_multiplos_niveis(self):
        niveis = {
            arquivo.relative_to(BASE).parts[0]
            for arquivo in BASE.rglob("*.txt")
        }

        self.assertGreaterEqual(len(niveis), 2)


if __name__ == "__main__":
    unittest.main()
