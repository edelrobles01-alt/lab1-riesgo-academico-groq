"""Carga de datos y predicción compartidas por la app y el entrenamiento."""
import io
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
FEATURES = ["asistencia", "promedio", "horas_estudio"]
REQUIRED = FEATURES + ["riesgo"]
RANGES = {"asistencia": (0, 100), "promedio": (0, 10), "horas_estudio": (0, 30)}


def cargar_datos(path=BASE / "alumnos.csv"):
    """Acepta CSV normal y exportaciones con cada fila completa entre comillas."""
    text = Path(path).read_text(encoding="utf-8-sig")
    df = pd.read_csv(io.StringIO(text))
    if len(df.columns) == 1 and "," in str(df.columns[0]):
        columns = [c.strip().lower() for c in str(df.columns[0]).split(",")]
        values = df.iloc[:, 0].astype("string").str.split(",", expand=True)
        if len(values.columns) != len(columns):
            raise ValueError("Hay filas con distinto número de columnas")
        values.columns = columns
        df = values
    df.columns = df.columns.str.strip().str.lower()
    if df.columns.duplicated().any():
        raise ValueError("El CSV contiene nombres de columnas repetidos")
    if not set(REQUIRED).issubset(df.columns):
        raise ValueError("El CSV debe incluir: " + ", ".join(REQUIRED))
    total = len(df)
    df = df[REQUIRED].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna().copy()
    removed = total - len(df)
    for name, (low, high) in RANGES.items():
        if not df[name].between(low, high).all():
            raise ValueError(f"{name} debe estar entre {low} y {high}")
    if not df["riesgo"].isin([0, 1]).all():
        raise ValueError("riesgo solo admite 0 (bajo) o 1 (alto)")
    df["riesgo"] = df["riesgo"].astype(int)
    if len(df) < 10 or set(df["riesgo"]) != {0, 1}:
        raise ValueError("Se necesitan al menos 10 filas válidas y ambas clases")
    return df, removed


def evaluar(modelo, asistencia, promedio, horas_estudio):
    values = dict(zip(FEATURES, [asistencia, promedio, horas_estudio]))
    for name, (low, high) in RANGES.items():
        value = float(values[name])
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} debe estar entre {low} y {high}")
        values[name] = value
    frame = pd.DataFrame([values], columns=FEATURES)
    prediction = int(modelo.predict(frame)[0])
    # La columna de cada probabilidad se obtiene de classes_, no de una suposición
    probabilities = dict(zip(map(int, modelo.classes_), modelo.predict_proba(frame)[0]))
    return {**values, "riesgo": prediction, "probabilidad_alto": float(probabilities[1])}
