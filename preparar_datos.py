"""
Prepara el CSV de datos.gob.mx (pob_ind_gedad) para el modelo.

- X (entradas): proporción de hablantes por cuatro tramos de edad.
  Se usan proporciones, no conteos, para no depender del tamaño de la lengua.
- y (objetivo): 'alta' si el número de hablantes es mayor que la mediana, 'baja' si no.
  El total de hablantes NO se usa como entrada porque es la suma de los tramos de edad.

Uso:
    python preparar_datos.py data/9d8de7c2-pob_ind_gedad.csv data/dataset_preparado.csv
"""

import sys

import pandas as pd

GRUPOS = {
    "ni_0_14": ["03_04_anios", "05_09_anios", "10_014_anios"],
    "jov_15_29": ["15_019_anios", "20_24_anios", "25_29_anios"],
    "adu_30_59": ["30_34_anios", "35_39_anios", "40_44_anios", "45_49_anios", "50_54_anios", "55_59_anios"],
    "may_60_mas": ["60_64_anios", "65_69_anios", "70_74_anios", "75_79_anios", "80_84_anios", "85_anios_y_mas"],
}


def main(entrada: str, salida: str):
    df = pd.read_csv(entrada, encoding="utf-8")
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(how="all")

    edad = [c for c in df.columns if c[:2].isdigit()]
    total_edad = df[edad].sum(axis=1)
    if (total_edad <= 0).any():
        raise SystemExit("Hay filas sin hablantes en los tramos de edad.")

    out = pd.DataFrame({"lengua": df["autodenominacion"].str.strip()})
    for nombre, cols in GRUPOS.items():
        out[nombre] = (df[cols].sum(axis=1) / total_edad).round(6)

    mediana = df["hablantes_lengua_indigena"].median()
    out["tamano"] = (df["hablantes_lengua_indigena"] > mediana).map({True: "alta", False: "baja"})
    out.to_csv(salida, index=False, encoding="utf-8")
    print(f"Filas: {len(out)} | mediana de hablantes: {mediana:,.0f}")
    print(out["tamano"].value_counts().to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
