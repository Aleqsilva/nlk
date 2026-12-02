import re
from functools import lru_cache

import pyphen
from wordfreq import zipf_frequency


SEPARADOR = pyphen.Pyphen(lang="pt_BR")
VOGAIS = "aeiouáéíóúâêôãõ"
CONSOANTES = "bçcdfghjklmnpqrstvwxyz"


def eh_silaba_cv(silaba):
    """Retorna True quando a sílaba tem o formato consoante + vogal."""
    silaba = silaba.lower()
    return (
        len(silaba) == 2
        and silaba[0] in CONSOANTES
        and silaba[1] in VOGAIS
    )


def separar_silabas(palavra):
    """Retorna as sílabas identificadas pelo separador português."""
    palavra = palavra.lower()
    palavra = re.sub(r"^\W+|\W+$", "", palavra)
    if not palavra or not palavra.isalpha():
        return []
    return SEPARADOR.inserted(palavra).split("-")


@lru_cache(maxsize=None)
def eh_palavra_canonica(palavra):
    """Retorna True quando a palavra é formada apenas por sílabas CV."""
    palavra = palavra.lower()
    palavra = re.sub(r"^\W+|\W+$", "", palavra)

    if not palavra or not palavra.isalpha() or len(palavra) % 2 != 0:
        return False

    return all(eh_silaba_cv(silaba) for silaba in separar_silabas(palavra))


def extrair_palavras(texto):
    """Extrai palavras sem números ou pontuação."""
    return re.findall(r"\b[^\W\d_]+\b", texto.lower())


@lru_cache(maxsize=None)
def zipf(palavra):
    return zipf_frequency(palavra, "pt")


@lru_cache(maxsize=None)
def silabas(palavra):
    return separar_silabas(palavra)


def calcular_zipf_medio(textos):
    """Calcula a frequência Zipf média de uma coleção de textos."""
    palavras = [p for texto in textos for p in extrair_palavras(texto)]
    if not palavras:
        return 0
    return sum(zipf(p) for p in palavras) / len(palavras)


def contar_pontuacao(textos):
    """Conta sinais de pontuação em uma coleção de textos."""
    return sum(len(re.findall(r"[^\w\s]", texto)) for texto in textos)


def calcular_zipf_por_nivel(dados):
    """Retorna a média Zipf agrupada pelo nível de ensino."""
    return {
        nivel: calcular_zipf_medio(grupo["texto"])
        for nivel, grupo in dados.groupby("nivel")
    }


def contar_pontuacao_por_nivel(dados):
    """Retorna a pontuação total agrupada pelo nível de ensino."""
    return {
        nivel: contar_pontuacao(grupo["texto"])
        for nivel, grupo in dados.groupby("nivel")
    }
