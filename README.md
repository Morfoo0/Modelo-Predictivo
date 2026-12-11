# Multiculturalidad — Trabajo Final Integral (individual)

Categoría 17 de datos.gob.mx · scikit-learn · Streamlit · Groq API

## Estructura

```
proyecto_multiculturalidad/
├── data/                  # CSV descargado de datos.gob.mx (no se sube a GitHub)
├── models/                # modelo.pkl y metadata.json (generados)
├── .streamlit/secrets.toml.example
├── entrenar_modelo.py     # limpieza con pandas + entrenamiento + accuracy
├── app.py                 # dashboard Streamlit + predict_proba + Groq
├── preparar_datos.py      # genera data/dataset_preparado.csv
├── EXPOSICION.md          # guion de 4 min y limitaciones
├── requirements.txt
└── README.md
```

## Pasos

1. **Dataset.** Entra a datos.gob.mx → Categorías → *Multiculturalidad*, descarga un conjunto en `.csv` y guárdalo en `data/`.
2. **Variables.** Elige una columna objetivo `y` (categórica, con 2 o más clases) y al menos 4 columnas de entrada `X`.
3. **Preparar y entrenar** (dataset de lenguas indígenas, `pob_ind_gedad.csv`):
   ```bash
   python -m venv .venv && .venv\Scripts\activate   # Windows
   pip install -r requirements.txt
   python preparar_datos.py data/9d8de7c2-pob_ind_gedad.csv data/dataset_preparado.csv
   python entrenar_modelo.py --csv data/dataset_preparado.csv --target tamano \
       --features ni_0_14,jov_15_29,adu_30_59,may_60_mas
   ```
   - `y` = `tamano`: `alta` si la lengua tiene más hablantes que la mediana, `baja` si no.
   - `X` = proporción de hablantes en cuatro tramos de edad. El total de hablantes no se usa como entrada porque es la suma de esos tramos.
   - Accuracy con validación cruzada de 5 pliegues: **70.2%** (70.1% ± 10% con 10×5 pliegues repetidos), por debajo del requisito de 80%. Se reporta el número real; la explicación está en `EXPOSICION.md`.
4. **Probar local.**
   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # pega tu GROQ_API_KEY
   streamlit run app.py
   ```
5. **Desplegar.** Sube el proyecto a GitHub (sin `secrets.toml` ni `.venv/`; **sí** incluye `models/modelo.pkl` y `models/metadata.json`) y crea la app en Streamlit Community Cloud con `app.py` como archivo principal y Python 3.12 en *Advanced settings*. En *Settings → Secrets* pega `GROQ_API_KEY = "..."`. Las versiones de `requirements.txt` están fijadas para que el `modelo.pkl` cargue con la misma versión de scikit-learn con la que se entrenó.

## Exposición (4 min)

1. Categoría y dataset elegido (fuente y tamaño).
2. Variables X y y, y precisión del modelo (`accuracy_score`).
3. Propuesta generada por Groq para un caso de ejemplo.
4. Demo en vivo de la app.

## Rúbrica

| Criterio | Peso |
|---|---|
| Calidad de la solución basada en datos | 30% |
| Visualización e innovación tecnológica | 25% |
| Perspectiva social y viabilidad estratégica | 25% |
| Presentación oral | 20% |
