import pandas as pd
import spacy
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# ---------- Carregamento ----------
base = Path(__file__).resolve().parent / "Prova de seleção" / "dataset_caed"
if not base.exists():
    raise FileNotFoundError(f"Pasta não encontrada: {base}")

rows = []
for f in base.rglob("*.txt"):
    rows.append({
        "arquivo": f.name,
        "nivel": f.relative_to(base).parts[0],
        "texto": f.read_text(encoding="utf-8-sig"),
    })
df = pd.DataFrame(rows)

print(df["nivel"].value_counts())
print("Nomes de arquivo duplicados:", df["arquivo"].duplicated().sum())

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
def extrair_features(texto):
    palavras = texto.split()
    if not palavras:
        return {"num_palavras": 0, "tamanho_medio_palavra": 0}
    return {
        "num_palavras": len(palavras),
        "tamanho_medio_palavra": sum(len(p) for p in palavras) / len(palavras),
    }

X_train = pd.DataFrame([extrair_features(t) for t in train["texto"]])
y_train = train["nivel"]
X_test = pd.DataFrame([extrair_features(t) for t in test["texto"]])
y_test = test["nivel"]

# ---------- Modelos ----------
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
modelo.fit(X_train, y_train)

for nome, m in [("Baseline (chute)", baseline), ("Regressão Logística", modelo)]:
    prev = m.predict(X_test)
    print(f"{nome}: F1 macro = {f1_score(y_test, prev, average='macro'):.3f}")

previsoes = modelo.predict(X_test)
print(classification_report(y_test, previsoes))
print(confusion_matrix(y_test, previsoes))