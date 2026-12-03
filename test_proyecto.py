"""Pruebas de datos, probabilidades y ciclo de evaluación en Streamlit."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from streamlit.testing.v1 import AppTest

from core import BASE, cargar_datos, evaluar


class ProyectoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(BASE / "modelo_riesgo.pkl")

    def cargar_temporal(self, content):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alumnos.csv"
            path.write_text(content, encoding="utf-8")
            return cargar_datos(path)

    def test_csv_original_y_filas_entre_comillas(self):
        text = (BASE / "alumnos.csv").read_text(encoding="utf-8")
        normal, removed = cargar_datos()
        quoted, _ = self.cargar_temporal("\n".join('"' + line + '"' for line in text.splitlines()))
        self.assertEqual(len(normal), 20)
        self.assertEqual(removed, 0)
        self.assertEqual(normal.astype(float).values.tolist(), quoted.astype(float).values.tolist())

    def test_limpieza_no_numericos_y_faltantes(self):
        text = (BASE / "alumnos.csv").read_text(encoding="utf-8")
        clean, removed = self.cargar_temporal(text + "70,no_numerico,5,1\n70,7,,1\n")
        self.assertEqual((len(clean), removed), (20, 2))

    def test_validacion_esquema_rangos_y_clases(self):
        text = (BASE / "alumnos.csv").read_text(encoding="utf-8")
        for invalid in [text.replace("asistencia", "otra"), text.replace("85.5", "101"), text.replace("12.0,0", "12.0,2")]:
            with self.subTest(invalid=invalid[:60]), self.assertRaises(ValueError):
                self.cargar_temporal(invalid)

    def test_dos_perfiles_y_limites(self):
        high = evaluar(self.model, 55, 5.8, 3.5)
        low = evaluar(self.model, 90, 9.5, 15)
        self.assertEqual(high["riesgo"], 1)
        self.assertEqual(low["riesgo"], 0)
        self.assertGreater(high["probabilidad_alto"], low["probabilidad_alto"])
        for args in [(0, 0, 0), (100, 10, 30)]:
            score = evaluar(self.model, *args)["probabilidad_alto"]
            self.assertTrue(0 <= score <= 1)
        for args in [(101, 7, 8), (80, float("nan"), 8), (80, 7, -1)]:
            with self.assertRaises(ValueError):
                evaluar(self.model, *args)

    def test_metricas_y_archivo_exportado(self):
        metrics = json.loads((BASE / "metricas.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["entrenamiento"] + metrics["prueba"], 20)
        self.assertEqual(sum(map(sum, metrics["matriz_confusion"])), 4)
        self.assertEqual(metrics["accuracy"], 0.75)

    def test_interfaz_sin_clave_conserva_resultado(self):
        with patch.dict("os.environ", {"GROQ_API_KEY": ""}):
            at = AppTest.from_file(str(BASE / "app.py")).run()
            self.assertEqual(len(at.exception), 0)
            at.sidebar.slider[0].set_value(55)
            at.sidebar.number_input[0].set_value(5.8)
            at.sidebar.slider[1].set_value(3.5)
            at.sidebar.button[0].click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertTrue(any("alto según" in item.value for item in at.error))
            at.run()
            self.assertIn("resultado", at.session_state)
            self.assertTrue(next(b for b in at.button if b.label == "Generar plan con Groq").disabled)

    def test_interfaz_groq_y_nueva_evaluacion(self):
        with patch.dict("os.environ", {"GROQ_API_KEY": "test_key"}), patch("tutoria.generar_plan", return_value=("modelo-prueba", "Tres acciones de prueba")):
            at = AppTest.from_file(str(BASE / "app.py")).run()
            at.sidebar.button[0].click().run()
            next(b for b in at.button if b.label == "Generar plan con Groq").click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertIn("plan", at.session_state)
            at.sidebar.slider[0].set_value(55)
            at.sidebar.button[0].click().run()
            self.assertNotIn("plan", at.session_state)


if __name__ == "__main__":
    unittest.main(verbosity=2)
