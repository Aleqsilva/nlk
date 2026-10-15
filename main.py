import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix

def extrair_features(texto):
    palavras = texto.split()
    if not palavras:
        return {"num_palavras": 0, "tamanho_medio_palavra": 0}
    return {
        "num_palavras": len(palavras),
        "tamanho_medio_palavra": sum(len(p) for p in palavras) / len(palavras),
    }

project_root = Path(__file__).resolve().parent
base = next(project_root.glob("dataset_caed"), None)
if base is None:
    raise FileNotFoundError(f"Diretório 'dataset_caed' não encontrado em: {project_root}")

rows = []
for f in base.rglob("*.txt"):
    rows.append({
        "arquivo": f.name,
        "nivel": f.relative_to(base).parts[0],   # primeira pasta = nível
        "texto": f.read_text(encoding="utf-8-sig", errors="ignore"),
    })

    print(f.relative_to(base).parts[0])
df = pd.DataFrame(rows)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df, df["nivel"], groups=df["arquivo"]))
train, test = df.iloc[train_idx], df.iloc[test_idx]
print(f"train.shape: {train.shape}, test.shape: {test.shape}")

# (aqui entra a quebrar() em trechos, para train e test)

X_train = pd.DataFrame([extrair_features(t) for t in train["texto"]])
y_train = train["nivel"]
X_test = pd.DataFrame([extrair_features(t) for t in test["texto"]])
y_test = test["nivel"]

modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
modelo.fit(X_train, y_train)

previsoes = modelo.predict(X_test)
print(classification_report(y_test, previsoes))
print(confusion_matrix(y_test, previsoes))