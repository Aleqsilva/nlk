"""Treino e inferência dos classificadores de nível textual."""

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from funcoes import eh_palavra_canonica, extrair_palavras, silabas, zipf


BASE = Path(__file__).resolve().parent / "dataset_caed"
LIMIAR_RARA = 3.0
NIVEIS = {
    "1_Ensino_Fundamental_I": "Fundamental I",
    "2_Ensino_Fundamental_II": "Fundamental II",
    "3_Ensino_Medio": "Ensino Médio",
    "4_Ensino_Superior": "Superior",
}


def ajustar_ranks(textos):
    frequencias = Counter()
    for texto in textos:
        frequencias.update(extrair_palavras(texto))

    ordenadas = sorted(
        frequencias.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return {
        palavra: posicao
        for posicao, (palavra, _) in enumerate(ordenadas, start=1)
    }


def extrair_features_rank(texto, ranks):
    palavras = extrair_palavras(texto)
    if not palavras:
        return {
            "rank_medio": 0.0,
            "rank_log_medio": 0.0,
            "prop_palavras_sem_rank": 0.0,
        }

    rank_desconhecido = len(ranks) + 1
    valores = [ranks.get(palavra, rank_desconhecido) for palavra in palavras]
    sem_rank = sum(palavra not in ranks for palavra in palavras)
    return {
        "rank_medio": float(np.mean(valores)),
        "rank_log_medio": float(np.mean([math.log1p(v) for v in valores])),
        "prop_palavras_sem_rank": sem_rank / len(palavras),
    }


def extrair_features(texto, ranks):
    palavras = extrair_palavras(texto)
    total = len(palavras)
    if not total:
        return {
            "num_palavras": 0.0,
            "palavras_por_frase": 0.0,
            "tamanho_medio_palavras": 0.0,
            "proporcao_canonicas": 0.0,
            "silabas_por_palavra": 0.0,
            "zipf_medio": 0.0,
            "prop_palavras_raras": 0.0,
            "zipf_p10": 0.0,
            "prop_palavras_sem_zipf": 0.0,
            "pontuacao_por_palavra": 0.0,
            **extrair_features_rank(texto, ranks),
        }

    frases = [parte for parte in re.split(r"(?<=[.!?])\s+", texto.strip()) if parte]
    frequencias = np.array([zipf(palavra) for palavra in palavras], dtype=float)
    conhecidas = frequencias[frequencias > 0]

    return {
        "num_palavras": total,
        "palavras_por_frase": total / max(len(frases), 1),
        "tamanho_medio_palavras": sum(map(len, palavras)) / total,
        "proporcao_canonicas": sum(
            eh_palavra_canonica(palavra) for palavra in palavras
        ) / total,
        "silabas_por_palavra": sum(
            len(silabas(palavra)) for palavra in palavras
        ) / total,
        "zipf_medio": float(conhecidas.mean()) if len(conhecidas) else 0.0,
        "prop_palavras_raras": float(
            (conhecidas < LIMIAR_RARA).mean()
        ) if len(conhecidas) else 0.0,
        "zipf_p10": float(np.percentile(conhecidas, 10)) if len(conhecidas) else 0.0,
        "prop_palavras_sem_zipf": float((frequencias <= 0).mean()),
        "pontuacao_por_palavra": len(re.findall(r"[^\w\s]", texto)) / total,
        **extrair_features_rank(texto, ranks),
    }


def carregar_dataset():
    if not BASE.exists():
        raise FileNotFoundError(f"Pasta não encontrada: {BASE}")

    registros = []
    for arquivo in BASE.rglob("*.txt"):
        registros.append({
            "nivel": arquivo.relative_to(BASE).parts[0],
            "texto": arquivo.read_text(encoding="utf-8-sig"),
        })
    if not registros:
        raise FileNotFoundError(f"Nenhum texto encontrado em {BASE}")
    return pd.DataFrame(registros)


def treinar_modelos():
    dados = carregar_dataset()
    ranks = ajustar_ranks(dados["texto"])
    X = pd.DataFrame([
        extrair_features(texto, ranks) for texto in dados["texto"]
    ])
    y = dados["nivel"]

    modelos = {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Regressão Logística": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }
    for modelo in modelos.values():
        modelo.fit(X, y)

    return modelos, ranks, list(X.columns)


def classificar(texto, modelos, ranks):
    features = pd.DataFrame([extrair_features(texto, ranks)])
    resultados = {}
    for nome, modelo in modelos.items():
        nivel = modelo.predict(features)[0]
        probabilidades = getattr(modelo, "predict_proba", None)
        confianca = None
        if probabilidades is not None:
            confianca = float(max(modelo.predict_proba(features)[0]))
        resultados[nome] = {
            "nivel": nivel,
            "rotulo": NIVEIS.get(nivel, nivel),
            "confianca": confianca,
        }
    return resultados
