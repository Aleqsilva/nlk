import pandas as pd
import spacy
import re
import csv
import numpy as np
import math
from collections import Counter
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, cohen_kappa_score
from funcogies import (
    calcular_zipf_por_nivel,
    contar_pontuacao_por_nivel,
    eh_palavra_canonica,
    extrair_palavras,
    silabas,
    zipf,
)

# ---------- Carregamento ----------
base = Path(__file__).resolve().parent / "dataset_caed"
if not base.exists():
    raise FileNotFoundError(f"Pasta não encontrada: {base}")

rows = []
for f in base.rglob("*.txt"):
    rows.append({
        "arquivo": str(f.relative_to(base)),
        "nivel": f.relative_to(base).parts[0],
        "texto": f.read_text(encoding="utf-8-sig"),
    })
df = pd.DataFrame(rows)

# ---------- Split por arquivo, estratificado por nível ----------
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(sgkf.split(df, df["nivel"], groups=df["arquivo"]))
train, test = df.iloc[train_idx], df.iloc[test_idx]

print("Arquivos treino/teste:", train.shape, test.shape)
print("Interseção de grupos:", set(train["arquivo"]) & set(test["arquivo"]))

# ---------- Quebra em trechos (depois do split) ----------
nlp = spacy.blank("pt")
nlp.add_pipe("sentencizer")

def quebrar(df, frases_por_trecho=3):
    rows = []
    for _, r in df.iterrows():
        frases = [s.text.strip() for s in nlp(r["texto"]).sents if s.text.strip()]
        for i in range(0, len(frases), frases_por_trecho):
            rows.append({
                "arquivo": r["arquivo"],
                "nivel": r["nivel"],
                "texto": " ".join(frases[i:i + frases_por_trecho]),
            })
    return pd.DataFrame(rows)

train = quebrar(train)
test = quebrar(test)
print("Trechos treino/teste:", train.shape, test.shape)
print(test["nivel"].value_counts())

# ---------- Features ----------
print("\n---------- Tamanho médio de palavras ----------")
for nivel, grupo in df.groupby("nivel"):
    palavras = [p for texto in grupo["texto"] for p in extrair_palavras(texto)]
    tamanho_medio = sum(len(p) for p in palavras) / len(palavras) if palavras else 0
    print(f"{nivel}: {tamanho_medio:.2f} caracteres por palavra")

print("\n---------- Tamanho médio de frases ----------")
for nivel, grupo in df.groupby("nivel"):
    frases = [f for texto in grupo["texto"] for f in re.findall(r"[^.!?]+[.!?]", texto)]
    tamanho_medio = sum(len(f) for f in frases) / len(frases) if frases else 0
    print(f"{nivel}: {tamanho_medio:.2f} caracteres por frase")

print("\n---------- Canonicidade por nível ----------")
for nivel, grupo in df.groupby("nivel"):
    palavras = []
    for texto in grupo["texto"]:
        palavras.extend(extrair_palavras(texto))
    canonicas = sum(eh_palavra_canonica(palavra) for palavra in palavras)
    total = len(palavras)
    media = canonicas / total if total else 0
    print(f"{nivel}: {canonicas}/{total} ({media:.2%})")

print("\n---------- Zipf por nível ----------")
for nivel, media in calcular_zipf_por_nivel(df).items():
    print(f"{nivel}: {media:.2f}")

print("\n---------- Pontuação por nível ----------")
for nivel, pontuacao in contar_pontuacao_por_nivel(df).items():
    print(f"{nivel}: {pontuacao}")


LIMIAR_RARA = 3.0
COLUNAS = [
    "num_palavras",
    "palavras_por_frase",
    "tamanho_medio_palavras",
    "proporcao_canonicas",
    "silabas_por_palavra",
    "zipf_medio",
    "prop_palavras_raras",
    "zipf_p10",
    "prop_palavras_sem_zipf",
    "pontuacao_por_palavra",
    "rank_medio",
    "rank_log_medio",
    "prop_palavras_sem_rank",
]

def ajustar_ranks(textos_treino):
    """Cria ranks lexicais usando somente os textos de treinamento.

    O rank 1 corresponde à palavra mais frequente. Empates são resolvidos
    alfabeticamente para que o resultado seja determinístico.
    """
    frequencias = Counter()

    for texto in textos_treino:
        frequencias.update(extrair_palavras(texto))

    ordenadas = sorted(
        frequencias.items(),
        key=lambda item: (-item[1], item[0]),
    )

    ranks = {
        palavra: posicao
        for posicao, (palavra, _) in enumerate(ordenadas, start=1)
    }

    return ranks


def extrair_features_rank(texto, ranks):
    """Extrai estatísticas de rank lexical para um texto.

    Palavras ausentes do vocabulário de treino recebem o rank máximo
    seguinte e são contabilizadas separadamente.
    """
    palavras = extrair_palavras(texto)

    if not palavras:
        return {
            "rank_medio": 0.0,
            "rank_log_medio": 0.0,
            "prop_palavras_sem_rank": 0.0,
        }

    rank_desconhecido = len(ranks) + 1
    valores = [ranks.get(p, rank_desconhecido) for p in palavras]
    palavras_sem_rank = sum(p not in ranks for p in palavras)

    return {
        "rank_medio": float(sum(valores) / len(valores)),
        "rank_log_medio": sum(
            math.log1p(r) for r in valores
        ) / len(valores),
        "prop_palavras_sem_rank": palavras_sem_rank / len(palavras),
    }

def extrair_features(texto):
    palavras = extrair_palavras(texto)
    n = len(palavras)

    if n == 0:
        return dict.fromkeys(COLUNAS, 0)

    frases = [
        f for f in re.split(r"(?<=[.!?])\s+", texto.strip())
        if f
    ]

    # Frequência Zipf de cada palavra
    zs = np.array([zipf(p) for p in palavras], dtype=float)

    # Consideramos sem frequência os valores iguais a zero
    conhecidas = zs[zs > 0]
    desconhecidas = zs[zs <= 0]

    # Características lexicais
    if len(conhecidas) > 0:
        zipf_medio = float(conhecidas.mean())
        zipf_p10 = float(np.percentile(conhecidas, 10))

        prop_raras = float(
            (conhecidas < LIMIAR_RARA).mean()
        )
    else:
        zipf_medio = 0.0
        zipf_p10 = 0.0
        prop_raras = 0.0

    prop_sem_zipf = len(desconhecidas) / n

    return {
        "num_palavras": n,
        "palavras_por_frase": n / max(len(frases), 1),
        "tamanho_medio_palavras": (
            sum(len(p) for p in palavras) / n
        ),
        "proporcao_canonicas": (
            sum(eh_palavra_canonica(p) for p in palavras) / n
        ),
        "silabas_por_palavra": (
            sum(len(silabas(p)) for p in palavras) / n
        ),
        "zipf_medio": zipf_medio,
        "prop_palavras_raras": prop_raras,
        "zipf_p10": zipf_p10,
        "prop_palavras_sem_zipf": prop_sem_zipf,
        "pontuacao_por_palavra": (
            len(re.findall(r"[^\w\s]", texto)) / n
        ),
    }


# O vocabulário é ajustado apenas no treino para evitar vazamento do teste.
ranks = ajustar_ranks(train["texto"])

X_train = pd.DataFrame(
    [
        {
            **extrair_features(texto),
            **extrair_features_rank(texto, ranks),
        }
        for texto in train["texto"]
    ]
)
y_train = train["nivel"]
print("Treino: ", X_train.shape, y_train.shape)
X_test = pd.DataFrame(
    [
        {
            **extrair_features(texto),
            **extrair_features_rank(texto, ranks),
        }
        for texto in test["texto"]
    ]
)
y_test = test["nivel"]
print("Teste: ", X_test.shape, y_test.shape)

# ---------- Modelos ----------
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
modelo = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=1000, class_weight="balanced"))
modelo.fit(X_train, y_train)

scores = cross_val_score(modelo, X_train, y_train, cv=sgkf,
                         groups=train["arquivo"].values, scoring="f1_macro")
print(f"F1 macro CV: {scores.mean():.3f} ± {scores.std():.3f}")

random_forest = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)
random_forest.fit(X_train, y_train)

scores_random_forest = cross_val_score(
    random_forest,
    X_train,
    y_train,
    cv=sgkf,
    groups=train["arquivo"].values,
    scoring="f1_macro",
)
print(
    "F1 macro CV Random Forest: "
    f"{scores_random_forest.mean():.3f} ± "
    f"{scores_random_forest.std():.3f}"
)

modelos = [
    ("Baseline", baseline),
    ("Reg. Logística", modelo),
    ("Random Forest", random_forest),
]

for nome, m in modelos:
    prev = m.predict(X_test)
    print(f"{nome}: F1 macro = {f1_score(y_test, prev, average='macro'):.3f}")

previsoes = random_forest.predict(X_test)
print("\nRelatório de classificação - Random Forest")
print(classification_report(y_test, previsoes, zero_division=0))
print(confusion_matrix(y_test, previsoes))

def registrar(id_exp, trecho, features, modelo_nome, y_true, y_pred, obs=""):
    ordem = {"1_Ensino_Fundamental_I": 1, "2_Ensino_Fundamental_II": 2,
             "3_Ensino_Medio": 3, "4_Ensino_Superior": 4}
    yt = y_true.map(ordem)
    yp = pd.Series(y_pred, index=y_true.index).map(ordem)
    linha = {
        "id": id_exp, "trecho": trecho, "features": features, "modelo": modelo_nome,
        "f1_macro": round(f1_score(y_true, y_pred, average="macro"), 3),
        "acuracia": round(accuracy_score(y_true, y_pred), 3),
        "kappa_quad": round(cohen_kappa_score(yt, yp, weights="quadratic"), 3),
        "mae_nivel": round((yt - yp).abs().mean(), 3),
        "obs": obs,
    }
    caminho_experimentos = Path(__file__).resolve().parent / "experimentos.csv"
    novo = not caminho_experimentos.exists()
    with caminho_experimentos.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=linha.keys())
        if novo:
            w.writeheader()
        w.writerow(linha)

# Para registrar uma execução explicitamente:
registrar(
    "E12",
    "3 frases",
    ", ".join(X_train.columns),
    "Random Forest balanced",
    y_test,
    previsoes,
    "Random Forest com 300 árvores e features de rank lexical",
)