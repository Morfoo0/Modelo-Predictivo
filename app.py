"""
App Streamlit — Multiculturalidad (datos.gob.mx) + scikit-learn + Groq API
Ejecutar local:  streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from groq import Groq

RAIZ = Path(__file__).parent
MODELO_PATH = RAIZ / "models" / "modelo.pkl"
META_PATH = RAIZ / "models" / "metadata.json"

st.set_page_config(page_title="Multiculturalidad • Predicción + IA", page_icon="🌎", layout="wide")


@st.cache_resource
def cargar_modelo():
    return joblib.load(MODELO_PATH)


@st.cache_data
def cargar_metadata():
    return json.loads(META_PATH.read_text(encoding="utf-8"))


def modelos_groq_activos(cliente: Groq) -> list[str]:
    """Detecta dinámicamente los modelos de chat disponibles en Groq."""
    excluir = ("whisper", "guard", "tts", "embed", "orpheus")
    ids = [m.id for m in cliente.models.list().data]
    ids = [i for i in ids if not any(x in i.lower() for x in excluir)]
    # Prioriza modelos llama por calidad; si no hay, usa el primero disponible
    ids.sort(key=lambda i: ("llama" not in i.lower(), i))
    return ids


def recomendacion_groq(api_key: str, prompt: str) -> str:
    cliente = Groq(api_key=api_key)
    modelos = modelos_groq_activos(cliente)
    if not modelos:
        return "No se encontró ningún modelo activo en Groq."
    ultimo_error = None
    # Si un modelo listado falla (p. ej., retirado o sin acceso), intenta con el siguiente.
    for modelo_id in modelos[:5]:
        try:
            respuesta = cliente.chat.completions.create(
                model=modelo_id,
                messages=[
                    {"role": "system", "content": (
                        "Eres un analista de políticas públicas en México. Respondes en español, "
                        "de forma concreta y estructurada, con impacto social y viabilidad."
                    )},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=700,
            )
            return f"*Modelo usado: `{modelo_id}`*\n\n" + respuesta.choices[0].message.content
        except Exception as e:  # noqa: BLE001
            ultimo_error = e
    raise RuntimeError(f"Ningún modelo de Groq respondió. Último error: {ultimo_error}")


# ---------- Encabezado ----------
st.title("🌎 Multiculturalidad: predicción y recomendaciones")
st.caption("Categoría 17 • Datos abiertos de datos.gob.mx • Modelo scikit-learn • Recomendaciones con Groq API")

if not MODELO_PATH.exists() or not META_PATH.exists():
    st.error("Falta models/modelo.pkl o models/metadata.json. Ejecuta primero entrenar_modelo.py.")
    st.stop()

modelo = cargar_modelo()
meta = cargar_metadata()

col_izq, col_der = st.columns([1, 1.2])

# ---------- Controles de entrada ----------
with col_izq:
    st.subheader("1. Datos de entrada")
    valores = {}
    for f in meta["features"]:
        if f["tipo"] == "numerica":
            valores[f["nombre"]] = st.slider(
                f["nombre"],
                min_value=float(f["min"]), max_value=float(f["max"]),
                value=float(f["mediana"]),
            )
        else:
            valores[f["nombre"]] = st.selectbox(f["nombre"], f["opciones"])

    predecir = st.button("Predecir", type="primary", use_container_width=True)

# ---------- Resultados ----------
with col_der:
    st.subheader("2. Resultado del modelo")
    if predecir or "ultimo" in st.session_state:
        if predecir:
            entrada = pd.DataFrame([valores])
            proba = modelo.predict_proba(entrada)[0]
            clase = modelo.predict(entrada)[0]
            st.session_state["ultimo"] = {
                "clase": str(clase),
                "proba": dict(zip(modelo.classes_.astype(str), proba)),
                "valores": valores,
            }
        res = st.session_state["ultimo"]

        m1, m2 = st.columns(2)
        m1.metric("Predicción", res["clase"])
        m2.metric("Probabilidad", f"{max(res['proba'].values()):.1%}")
        st.metric("Accuracy del modelo (validación cruzada)", f"{meta.get('accuracy_cv', 0):.1%}")

        df_proba = pd.DataFrame({"Clase": list(res["proba"].keys()),
                                 "Probabilidad": list(res["proba"].values())})
        st.bar_chart(df_proba, x="Clase", y="Probabilidad")
    else:
        st.info("Ajusta los controles y presiona **Predecir**.")

# ---------- Recomendaciones con Groq ----------
st.divider()
st.subheader("3. Recomendaciones estratégicas y de impacto social (Groq)")

def leer_api_key() -> str | None:
    """Lee la llave sin romper la app si no existe secrets.toml (Streamlit lanza excepción en ese caso)."""
    try:
        return st.secrets.get("GROQ_API_KEY") or None
    except Exception:
        return None


api_key = leer_api_key()
if not api_key:
    st.warning("Configura GROQ_API_KEY en st.secrets (o en .streamlit/secrets.toml para pruebas locales).")
elif "ultimo" not in st.session_state:
    st.info("Primero genera una predicción para obtener recomendaciones.")
else:
    if st.button("Generar propuesta con Groq", use_container_width=True):
        res = st.session_state["ultimo"]
        prompt = (
            f"Categoría: Multiculturalidad (datos.gob.mx). Variable objetivo: {meta['target']}.\n"
            f"Entradas del usuario: {json.dumps(res['valores'], ensure_ascii=False)}.\n"
            f"Predicción del modelo: {res['clase']} "
            f"(probabilidad {max(res['proba'].values()):.1%}).\n\n"
            "Con base en esto, propón: (1) un diagnóstico breve de la problemática, "
            "(2) tres acciones concretas de política pública o programa, "
            "(3) un indicador para medir el impacto social, y (4) riesgos o límites del análisis."
        )
        with st.spinner("Consultando Groq..."):
            try:
                st.markdown(recomendacion_groq(api_key, prompt))
            except Exception as e:
                st.error(f"Error al consultar Groq: {e}")
