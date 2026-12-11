"""
Entrenamiento del modelo predictivo — Categoría 17: Multiculturalidad (datos.gob.mx)

Uso:
    python entrenar_modelo.py --csv data/dataset.csv \
        --target NOMBRE_COLUMNA_OBJETIVO \
        --features COL1,COL2,COL3,COL4

Genera:
    models/modelo.pkl        -> pipeline completo (preprocesamiento + modelo)
    models/metadata.json     -> columnas, opciones y rangos para la app de Streamlit
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

UMBRAL_ACCURACY = 0.80  # Requisito del trabajo: accuracy_score >= 80%


def leer_csv(ruta: str) -> pd.DataFrame:
    """Lee el CSV probando codificaciones comunes en datos abiertos de México."""
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(ruta, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError("No se pudo leer el CSV con utf-8, latin-1 ni cp1252.")


def limpiar(df: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """Limpieza básica con pandas: normaliza nombres, quita duplicados y vacíos en el objetivo."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.drop_duplicates()
    for c in columnas:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip().replace({"nan": None, "": None})
    return df


def main():
    parser = argparse.ArgumentParser(description="Entrena el modelo de la categoría Multiculturalidad.")
    parser.add_argument("--csv", required=True, help="Ruta al CSV descargado de datos.gob.mx")
    parser.add_argument("--target", required=True, help="Columna objetivo (y)")
    parser.add_argument("--features", required=True, help="Columnas de entrada separadas por coma (mínimo 4)")
    parser.add_argument("--semilla", type=int, default=42)
    args = parser.parse_args()

    features = [f.strip() for f in args.features.split(",") if f.strip()]
    if len(features) < 4:
        raise SystemExit("Se requieren al menos 4 columnas de entrada (X).")

    df = leer_csv(args.csv)
    faltantes = [c for c in features + [args.target] if c not in df.columns]
    if faltantes:
        raise SystemExit(f"Columnas no encontradas en el CSV: {faltantes}")

    df = limpiar(df, features + [args.target])
    df = df.dropna(subset=[args.target])
    X = df[features]
    y = df[args.target]

    numericas = X.select_dtypes(include="number").columns.tolist()
    categoricas = [c for c in features if c not in numericas]

    preproceso = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numericas),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]), categoricas),
        ]
    )

    modelo = Pipeline([
        ("prep", preproceso),
        ("clf", RandomForestClassifier(n_estimators=300, random_state=args.semilla, class_weight="balanced")),
    ])

    # Validación cruzada estratificada de 5 pliegues: más estable que un solo corte
    # cuando el dataset es pequeño (p. ej., 67 filas).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.semilla)
    scores = cross_val_score(modelo, X, y, cv=cv, scoring="accuracy")
    acc = float(scores.mean())
    print(f"Accuracy (validación cruzada 5 pliegues): {acc:.2%} ± {scores.std():.2%}")

    # Corte de prueba único solo como referencia adicional
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.semilla, stratify=y if y.nunique() > 1 else None
    )
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    print(f"Accuracy en corte de prueba (20%): {accuracy_score(y_test, pred):.2%}")
    print(classification_report(y_test, pred, zero_division=0))
    if acc < UMBRAL_ACCURACY:
        print(f"⚠️  El accuracy está por debajo del {UMBRAL_ACCURACY:.0%}. Revisa variables o limpieza antes de entregar.")

    # Reentrenar con todos los datos para la versión final
    modelo.fit(X, y)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(modelo, "models/modelo.pkl")

    metadata = {
        "target": args.target,
        "clases": [str(c) for c in modelo.classes_],
        "accuracy_cv": round(acc, 4),
        "features": [],
    }
    for c in features:
        if c in numericas:
            metadata["features"].append({
                "nombre": c, "tipo": "numerica",
                "min": float(X[c].min()), "max": float(X[c].max()),
                "mediana": float(X[c].median()),
            })
        else:
            metadata["features"].append({
                "nombre": c, "tipo": "categorica",
                "opciones": sorted(X[c].dropna().astype(str).unique().tolist())[:200],
            })
    Path("models/metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Modelo guardado en models/modelo.pkl y metadatos en models/metadata.json")


if __name__ == "__main__":
    main()
