"""Ejecutar: python entrenar.py"""
import hashlib
import json
import platform

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from core import BASE, FEATURES, cargar_datos


def main():
    df, removed = cargar_datos()
    X, y = df[FEATURES], df["riesgo"]
    # Se conserva la partición exacta indicada en el laboratorio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    joblib.dump(model, BASE / "modelo_riesgo.pkl", compress=3)
    result = {
        "filas_validas": len(df), "filas_eliminadas": removed,
        "entrenamiento": len(X_train), "prueba": len(X_test),
        "random_state": 42, "n_estimators": 100,
        "accuracy": accuracy_score(y_test, predicted),
        "matriz_confusion": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        "orden_clases": ["Bajo (0)", "Alto (1)"],
        "reporte": classification_report(y_test, predicted, labels=[0, 1], output_dict=True, zero_division=0),
        "importancia_variables": dict(zip(FEATURES, model.feature_importances_.tolist())),
        "rangos_entrenamiento": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in FEATURES},
        "casos_prueba": [dict(indice_csv=int(i), esperado=int(y_test.loc[i]), predicho=int(p)) for i, p in zip(X_test.index, predicted)],
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "csv_sha256": hashlib.sha256((BASE / "alumnos.csv").read_bytes()).hexdigest(),
        "alcance": "Demostración educativa con 20 registros del enunciado; 4 casos de prueba no validan su uso con alumnos reales",
    }
    (BASE / "metricas.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    text = (
        f"Registros válidos: {len(df)} | Eliminados: {removed}\n"
        f"Entrenamiento: {len(X_train)} | Prueba: {len(X_test)}\n"
        f"RandomForestClassifier: 100 árboles | random_state=42\n"
        f"Exactitud de prueba: {result['accuracy']:.1%}\n"
        f"Matriz (filas=reales, columnas=predichas, orden=bajo/alto): {result['matriz_confusion']}\n"
        f"Modelo guardado: modelo_riesgo.pkl\n"
        f"{result['alcance']}\n"
    )
    (BASE / "evidencia_entrenamiento.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
