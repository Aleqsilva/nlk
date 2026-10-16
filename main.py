import pandas as pd
import spacy
import re
import pyphen
import csv
import os
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, cohen_kappa_score
from wordfreq import zipf_frequency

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
    print(str(f.relative_to(base)), "->", rows[-1]["nivel"], len(rows[-1]["texto"]), "caracteres")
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
separador = pyphen.Pyphen(lang="pt_BR")
VOGAIS = "aeiouáéíóúâêôãõ"
CONSOANTES = "bçcdfghjklmnpqrstvwxyz"

def eh_silaba_cv(s):
    """Retorna True quando a sílaba tem o formato consoante + vogal."""
    return len(s.lower()) == 2 and s[0] in CONSOANTES and s[1] in VOGAIS

def eh_palavra_canonica(palavra):
    """Retorna True quando a palavra é formada apenas por sílabas CV."""
    palavra = palavra.lower()

    # Remove pontuação das extremidades
    palavra = re.sub(r"^\W+|\W+$", "", palavra)

    if not palavra or not palavra.isalpha() or len(palavra) % 2 != 0:
        return False

    silabas = separar_silabas(palavra)

    return all(eh_silaba_cv(s) for s in silabas)

def separar_silabas(palavra):
    """Retorna as sílabas identificadas pelo separador português."""
    palavra = palavra.lower()
    palavra = re.sub(r"^\W+|\W+$", "", palavra)
    if not palavra or not palavra.isalpha():
        return []
    return separador.inserted(palavra).split("-")

def extrair_palavras_dataset(limite=100):
    """Obtém palavras reais dos textos do dataset para inspeção e testes."""
    if not base.exists():
        raise FileNotFoundError(f"Dataset não encontrado: {base}")

    palavras = []
    for arquivo in sorted(base.rglob("*.txt")):
        texto = arquivo.read_text(encoding="utf-8-sig")
        palavras.extend(re.findall(r"\b[^\W\d_]+\b", texto.lower()))
        if len(palavras) >= limite:
            break

    return palavras[:limite]

def criar_amostra_palavras():
    """Combina palavras conhecidas com palavras reais do dataset."""
    return ["casa", "banana", "como", "fruta"] + extrair_palavras_dataset(20)

def extrair_palavras(texto):
    """Extrai palavras sem números ou pontuação."""
    return re.findall(r"\b[^\W\d_]+\b", texto.lower())

def calcular_zipf_medio(textos):
    """Calcula a frequência Zipf média de uma coleção de textos."""
    palavras = [palavra for texto in textos for palavra in extrair_palavras(texto)]
    if not palavras:
        return 0
    return sum(zipf_frequency(palavra, lang="pt") for palavra in palavras) / len(palavras)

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

print("\n---------- Tamanho médio de palavras ----------")
for nivel, grupo in df.groupby("nivel"):
    palavras = [p for texto in grupo["texto"] for p in re.findall(r"\b[^\W\d_]+\b", texto.lower())]
    tamanho_medio = sum(len(p) for p in palavras) / len(palavras) if palavras else 0
    print(f"{nivel}: {tamanho_medio:.2f} caracteres por palavra")

print("\n---------- Tamanho médio de frases ----------")
for nivel, grupo in df.groupby("nivel"):
    frases = [f for texto in grupo["texto"] for f in re.findall(r"[^.!?]+[.!?]", texto)]
    tamanho_medio = sum(len(f) for f in frases) / len(frases) if frases else 0
    print(f"{nivel}: {tamanho_medio:.2f} caracteres por frase")

print("\n---------- Separação de sílabas ----------")
for palavra in criar_amostra_palavras():
    silabas = separar_silabas(palavra)
    print(f"{palavra!r}: {'-'.join(silabas)}")

print("\n---------- Canonicidade por nível ----------")
for nivel, grupo in df.groupby("nivel"):
    palavras = []
    for texto in grupo["texto"]:
        palavras.extend(re.findall(r"\b[^\W\d_]+\b", texto.lower()))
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

def extrair_features(texto):
    palavras = re.findall(r"\b[^\W\d_]+\b", texto.lower())
    if not palavras:
        return {
            "num_palavras": 0,
            "tamanho_medio_frases": 0,
            "tamanho_medio_palavras": 0,
            "proporcao_canonicas": 0,
            "proporcao_nao_canonicas": 0,
            "tamanho_medio_silabas": 0,
            "zipf_medio": 0,
            "qtd_pontuacao": 0
        }
    
    canonicas = [eh_palavra_canonica(p) for p in palavras]

    silabas_por_palavra = [
        len(separador.inserted(p).split("-"))
        for p in palavras
    ]

    total = len(palavras)
    total_canonicas = sum(canonicas)

    return {
        "num_palavras": total,
        "tamanho_medio_palavras": (
            sum(len(p) for p in palavras) / total if total else 0
        ),
        "tamanho_medio_frases": (
            sum(len(f) for f in re.findall(r"[^.!?]+[.!?]", texto)) / total
        ),
        "proporcao_canonicas": total_canonicas / total,
        "proporcao_nao_canonicas": (
            (total - total_canonicas) / total
        ),
        "tamanho_medio_silabas": (
            sum(silabas_por_palavra) / total
        ),
        "zipf_medio": (
            sum(zipf_frequency(p, lang="pt") for p in palavras) / total
        ),
        "qtd_pontuacao": len(re.findall(r"[^\w\s]", texto))
    }

X_train = pd.DataFrame([extrair_features(t) for t in train["texto"]])
y_train = train["nivel"]
print("Treino: ", X_train.shape, y_train.shape)
X_test = pd.DataFrame([extrair_features(t) for t in test["texto"]])
y_test = test["nivel"]
print("Teste: ", X_test.shape, y_test.shape)

# ---------- Modelos ----------
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
modelo = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=1000, class_weight="balanced"))
modelo.fit(X_train, y_train)

for nome, m in [("Baseline (chute)", baseline), ("Regressão Logística", modelo)]:
    prev = m.predict(X_test)

previsoes = modelo.predict(X_test)
print(classification_report(y_test, previsoes, zero_division=0))
print(confusion_matrix(y_test, previsoes))
print(cross_val_score(modelo, X_train, y_train, cv=10, scoring="f1_macro"))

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
    novo = not os.path.exists("experimentos.csv")
    with open("experimentos.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=linha.keys())
        if novo:
            w.writeheader()
        w.writerow(linha)

# uso:
registrar("E1", "3 frases", "num_palavras, tam_medio, zipf_medio", "LogReg", y_test, previsoes, "Adicionado tamanho médio de palavras")