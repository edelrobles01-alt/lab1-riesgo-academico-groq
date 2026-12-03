"""Evaluador académico: CSV -> Random Forest -> Streamlit -> tutoría Groq."""
import json
import os

import joblib
import pandas as pd
import streamlit as st
from groq import APIConnectionError, AuthenticationError, BadRequestError, RateLimitError

from core import BASE, FEATURES, cargar_datos, evaluar
from tutoria import generar_plan

st.set_page_config(page_title="Aula | Riesgo académico", page_icon="🎓", layout="wide")


def setting(name):
    if os.getenv(name):
        return os.environ[name]
    try:
        return st.secrets.get(name, "")
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return ""


@st.cache_resource
def cargar_modelo():
    # Solo se carga el modelo generado en este proyecto
    return joblib.load(BASE / "modelo_riesgo.pkl")


try:
    modelo = cargar_modelo()
    metrics = json.loads((BASE / "metricas.json").read_text(encoding="utf-8"))
except (FileNotFoundError, ValueError, ImportError):
    st.error("Falta el modelo o sus métricas. Ejecuta python entrenar.py y vuelve a abrir la app.")
    st.stop()

st.caption("ISOF CLASS  /  LABORATORIO 1  /  MACHINE LEARNING + GROQ")
st.title("🎓 Cada dato, una oportunidad de apoyo")
st.write("Explora el riesgo académico de un caso de ejemplo y obtén un plan de estudio personalizado.")

with st.sidebar:
    st.header("1. Ingresa los indicadores")
    st.caption("Usa datos de ejemplo, sin nombres ni información personal")
    with st.form("evaluacion"):
        asistencia = st.slider("Asistencia (%)", 0.0, 100.0, 80.0, step=0.5)
        promedio = st.number_input("Promedio (0 a 10)", 0.0, 10.0, 7.5, step=0.1)
        horas = st.slider("Horas de estudio por semana", 0.0, 30.0, 8.0, step=0.5)
        submit = st.form_submit_button("Evaluar estudiante", type="primary", use_container_width=True)
    st.caption("Primero evalúa el caso; después puedes solicitar la tutoría")
    if setting("GROQ_API_KEY"):
        st.success("Tutoría de Groq configurada", icon="✓")
    else:
        st.info("Configura GROQ_API_KEY en Secrets para activar la tutoría")

if submit:
    st.session_state["resultado"] = evaluar(modelo, asistencia, promedio, horas)
    st.session_state.pop("plan", None)

evaluation, evidence, about = st.tabs(["Evaluación", "Datos y resultados", "Cómo funciona"])

with evaluation:
    result = st.session_state.get("resultado")
    if not result:
        st.info("Comienza en el panel izquierdo y presiona Evaluar estudiante")
        c1, c2, c3 = st.columns(3)
        c1.metric("Indicadores", "3")
        c2.metric("Registros de ejemplo", "20")
        c3.metric("Árboles del modelo", "100")
        st.markdown("**Ruta de trabajo:** 1. Ingresa los datos → 2. Revisa la clasificación → 3. Genera tu plan")
    else:
        st.subheader("2. Revisa el resultado")
        c1, c2, c3 = st.columns(3)
        c1.metric("Asistencia evaluada", f"{result['asistencia']:g}%")
        c2.metric("Promedio evaluado", f"{result['promedio']:g} / 10")
        c3.metric("Estudio semanal evaluado", f"{result['horas_estudio']:g} h")
        if result["riesgo"]:
            st.error("Riesgo académico alto según el modelo de ejemplo")
        else:
            st.success("Riesgo académico bajo según el modelo de ejemplo")
        score = result["probabilidad_alto"]
        st.metric("Puntuación del modelo para riesgo alto", f"{score:.1%}")
        st.progress(score)
        st.caption("Salida de predict_proba del bosque; no equivale a una probabilidad validada de deserción o éxito")
        outside = [name for name in FEATURES if not metrics["rangos_entrenamiento"][name][0] <= result[name] <= metrics["rangos_entrenamiento"][name][1]]
        if outside:
            st.warning("Hay indicadores fuera del rango observado en entrenamiento; la predicción puede ser menos fiable")
        st.subheader("3. Obtén tu plan de tutoría")
        st.caption("Al generar el plan se envían a Groq únicamente estos tres indicadores y el resultado")
        if st.button("Generar plan con Groq", type="primary", disabled=not bool(setting("GROQ_API_KEY"))):
            with st.spinner("Preparando recomendaciones de estudio…"):
                try:
                    st.session_state["plan"] = generar_plan(setting("GROQ_API_KEY"), result, setting("GROQ_MODEL"))
                except AuthenticationError:
                    st.error("Groq no aceptó la clave; revisa GROQ_API_KEY en Secrets")
                except RateLimitError:
                    st.warning("Se alcanzó el límite de Groq; espera un momento y vuelve a intentar")
                except APIConnectionError:
                    st.error("No se pudo conectar con Groq; revisa la conexión y vuelve a intentar")
                except (ValueError, BadRequestError):
                    st.error("No se pudo generar el plan; revisa que GROQ_MODEL sea un modelo de chat activo")
                except Exception:
                    st.error("Groq no pudo completar la solicitud; vuelve a intentar más tarde")
        if "plan" in st.session_state:
            name, content = st.session_state["plan"]
            st.markdown(content)
            st.caption(f"Respuesta generada por Groq con {name}")
            st.download_button("Descargar evaluación y plan", json.dumps({**result, "modelo_groq": name, "plan": content}, ensure_ascii=False, indent=2), "evaluacion_y_plan.json", "application/json")

with evidence:
    st.subheader("Lo que se entrenó y lo que se probó")
    c1, c2, c3 = st.columns(3)
    c1.metric("Entrenamiento", f"{metrics['entrenamiento']} registros")
    c2.metric("Prueba", f"{metrics['prueba']} registros")
    c3.metric("Exactitud en prueba", f"{metrics['accuracy']:.0%}")
    st.caption("Partición 80/20 y semilla 42, como indica el laboratorio")
    st.warning("El conjunto es muy pequeño y sus patrones son sencillos; los resultados sirven para aprender el flujo, no para evaluar estudiantes reales")
    st.markdown("**Matriz de confusión** — filas: clase real; columnas: clase predicha")
    st.dataframe(pd.DataFrame(metrics["matriz_confusion"], index=["Real: bajo", "Real: alto"], columns=["Predicho: bajo", "Predicho: alto"]), use_container_width=True)
    st.markdown("**Importancia global de las variables**")
    st.bar_chart(pd.Series(metrics["importancia_variables"], name="Importancia"), horizontal=True)
    st.caption("Resume el uso de las variables en el bosque; no explica la causa de una predicción individual")
    df, _ = cargar_datos()
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("Descargar datos del laboratorio", (BASE / "alumnos.csv").read_bytes(), "alumnos.csv", "text/csv")

with about:
    st.subheader("Dos herramientas, dos funciones")
    st.markdown("**Random Forest** aprende de los registros etiquetados y clasifica el caso en riesgo bajo (0) o alto (1). **Groq** recibe el resultado y redacta recomendaciones en español, sin reentrenar el modelo.")
    st.markdown("**Proceso:** alumnos.csv → limpieza con pandas → entrenamiento con scikit-learn → modelo_riesgo.pkl → evaluación en Streamlit → tutoría con Groq")
    st.markdown("**Limpieza:** se convierten las columnas a números, se eliminan filas incompletas y se validan rangos y etiquetas antes de entrenar.")
    st.markdown("**Modelo guardado:** joblib conserva el bosque ya entrenado para reutilizarlo en cada consulta.")
    st.caption("Alumno: Edel Robles · Docente: Dra. Aiblis Susej Herrera Palafox")

st.divider()
st.caption("Demostración educativa con los 20 registros del laboratorio · Requiere revisión humana antes de cualquier uso real")
