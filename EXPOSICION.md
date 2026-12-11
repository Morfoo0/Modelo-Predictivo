# Guion de exposición (4 minutos)

Trabajo Final Integral (individual) · Categoría 17 "Multiculturalidad" · datos.gob.mx

---

## 1. Categoría y dataset (≈ 45 s)

- **Categoría:** 17, *Multiculturalidad*, del portal de datos abiertos del Gobierno de México (datos.gob.mx).
- **Dataset:** *Población hablante de lengua indígena por grupo de edad* (`pob_ind_gedad.csv`).
- **Tamaño:** **67 filas** (una por lengua o agrupación lingüística) y 22 columnas: familia lingüística, agrupación, autodenominación, total de hablantes y 18 conteos por grupo de edad (de 3–4 años a 85 y más).
- **Limpieza con pandas:** se quitaron espacios en nombres y textos, se eliminaron filas vacías y duplicadas, y se verificó que los tramos de edad sumen exactamente el total de hablantes.

> Frase sugerida: "Quise saber si la estructura de edades de quienes hablan una lengua indígena dice algo sobre su vitalidad, es decir, sobre cuántos hablantes tiene."

## 2. Variables X y y, precisión y limitaciones (≈ 1 min)

- **y (objetivo):** `tamano`, que vale **alta** si la lengua tiene más hablantes que la mediana (11,369) y **baja** si no. Quedan 33 lenguas "alta" y 34 "baja", así que las clases están balanceadas.
- **X (4 entradas):** proporción de hablantes en cada tramo de edad:
  - `ni_0_14`: niñas y niños de 0 a 14 años
  - `jov_15_29`: jóvenes de 15 a 29 años
  - `adu_30_59`: adultos de 30 a 59 años
  - `may_60_mas`: personas de 60 años y más
- **Por qué proporciones y no conteos:** el total de hablantes es la suma de los tramos. Si lo usáramos, el modelo "copiaría" la respuesta (fuga de datos).
- **Modelo:** Random Forest (scikit-learn) en un `Pipeline` con `ColumnTransformer`.
- **Precisión:** **accuracy de 70.2%** con validación cruzada estratificada de 5 pliegues (70.1% ± 10% con 10 repeticiones de 5 pliegues). Un modelo que adivina al azar tendría alrededor de 50%.
- **Mensaje clave:** *no alcanza el 80%, y no lo forcé.*
  - Probé otros algoritmos y variables derivadas. El único que superaba el 80% (con 18 tramos finos de edad) en realidad detectaba el "ruido" estadístico de las lenguas con pocos hablantes. Cuando le di el perfil de edad de lenguas grandes con ruido simulado, las clasificó como "baja" el 88% de las veces. Es decir, adivinaba el tamaño por la vía de atrás, no por la demografía, así que lo descarté.
  - Las alternativas honestas quedaron entre 70% y 75%: con 67 lenguas y solo la estructura de edades no hay información suficiente para más.

## 3. Ejemplo de propuesta generada por Groq (≈ 1 min)

La app manda a Groq las proporciones de edad, la predicción y su probabilidad. Detecta automáticamente qué modelo de Groq está activo y, si uno falla, prueba con el siguiente. Pide cuatro cosas: diagnóstico, tres acciones de política pública, un indicador de impacto social y los riesgos o límites del análisis.

**Caso de ejemplo para la demo:** lengua con población envejecida (`ni_0_14` ≈ 0.05, `may_60_mas` ≈ 0.50), donde el modelo predice **baja**.

> ⚠️ Antes de presentar, ejecuta este caso en la app con tu `GROQ_API_KEY` y pega aquí la respuesta real. No inventes la respuesta: lee un fragmento real.
>
> *(Pegar aquí la propuesta generada: diagnóstico, 3 acciones, indicador y riesgos.)*

Punto a destacar: la IA **propone**, no decide. Las acciones deben validarse con las comunidades hablantes (consulta previa, libre e informada) y con instituciones como el INALI.

## 4. Demo en vivo (≈ 1 min)

1. Abrir la app desplegada en Streamlit Community Cloud.
2. **Caso 1:** dejar los valores medianos → **Predecir**. Mostrar las tarjetas (`st.metric`): predicción, probabilidad y accuracy del modelo, y la gráfica de `predict_proba()`.
3. **Caso 2:** bajar `ni_0_14` y subir `may_60_mas` → **Predecir**. Mostrar cómo cambia la probabilidad.
4. Presionar **Generar propuesta con Groq** y leer una acción y el indicador.
5. Plan B: si falla el internet o Groq, mostrar capturas de pantalla preparadas de antemano.

---

## Limitaciones

- **Pocos datos:** solo **67 filas** (lenguas). Cada pliegue de validación tiene unas 13 lenguas, por eso el accuracy varía ±10 puntos según el corte.
- **Accuracy de 70.2%, por debajo del 80% pedido.** Se reporta el número real. Subirlo exigía usar información que revela el tamaño de la lengua de forma indirecta.
- **Alcance:** el modelo relaciona la *estructura de edades* con el *tamaño relativo* (arriba o abajo de la mediana nacional). No mide vitalidad lingüística directamente, ni causalidad, ni transmisión intergeneracional dentro de los hogares.
- **Ruido en lenguas pequeñas:** en lenguas con muy pocos hablantes (la más pequeña del dataset tiene 20), las proporciones por edad son inestables, y el modelo puede apoyarse en eso.
- **Corte de los datos:** es una sola fotografía en el tiempo (un levantamiento censal) y una sola fuente; no permite ver tendencias.
- **Entradas de la app:** los 4 deslizadores son independientes, así que se pueden capturar proporciones que no sumen 1. La predicción en esos casos es solo ilustrativa.
- **Recomendaciones de Groq:** son texto generado por IA. Pueden contener errores y deben revisarse con expertos y con las comunidades.
