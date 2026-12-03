# Laboratorio 1: riesgo académico y tutoría con Groq

Proyecto de Edel Robles para ISOF CLASS, docente Dra. Aiblis Susej Herrera Palafox.

**Aplicación publicada:** https://lab1-riesgo-academico-edel.streamlit.app/  
**Repositorio:** https://github.com/edelrobles01-alt/lab1-riesgo-academico-groq

Incluye los 20 registros exactos de la práctica, entrenamiento Random Forest, modelo exportado, app Streamlit, integración con Groq, métricas y cuestionario respondido.

## Ejecutar en VS Code

Usa Python 3.13 y abre esta carpeta en VS Code. En PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe entrenar.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Si el lanzador `py` no está disponible, reemplaza `py -3.13` por la ruta de tu Python 3.13. También puedes abrir `INICIAR.bat` después de instalar Python 3.13.

La aplicación abre normalmente en http://localhost:8501. El entrenamiento usa rutas relativas al script, por lo que también funciona si lo ejecutas desde otra carpeta.

## Configurar Groq

1. Copia `.streamlit/secrets.example.toml` como `.streamlit/secrets.toml`.
2. Escribe tu clave real en `GROQ_API_KEY`, conservando las comillas.
3. Reinicia la app si ya estaba abierta.

La clave se puede proporcionar también mediante la variable de entorno `GROQ_API_KEY`. El archivo real de secretos está excluido de Git y del paquete de entrega, no lo publiques.

La app consulta los modelos disponibles en la cuenta y elige un modelo de chat de su lista de preferencias. Puedes fijar otro modelo activo mediante `GROQ_MODEL` en Secrets. Si no hay clave, la clasificación sigue funcionando y la tutoría se muestra desactivada. Si falla la API, la app informa el problema sin inventar una respuesta.

## Usar la aplicación

1. Ajusta asistencia, promedio y horas de estudio con datos de ejemplo.
2. Presiona **Evaluar estudiante**.
3. Revisa el riesgo y la puntuación del modelo.
4. Presiona **Generar plan con Groq** para recibir las recomendaciones reales del proveedor.
5. Descarga la evaluación y el plan si quieres conservarlos.

La predicción permanece visible al interactuar con la app, una nueva evaluación descarta la tutoría anterior para no mezclar resultados.

## Resultado reproducible

- Entrenamiento: 16 registros, prueba: 4 registros.
- RandomForestClassifier: 100 árboles, random_state=42.
- División 80/20 sin estratificación, igual que el enunciado.
- Exactitud en prueba: **75 %**, equivalente a 3 aciertos de 4.
- Matriz de confusión: `[[2, 1], [0, 1]]`, filas reales y columnas predichas en orden bajo/alto.
- Importancia global: asistencia 0.36, promedio 0.36, horas de estudio 0.28.

Los detalles se guardan en `metricas.json` y `evidencia_entrenamiento.txt`. El modelo entregado se entrenó con scikit-learn 1.9.1; usa las mismas versiones de requirements.txt al cargarlo o vuelve a entrenarlo con tu entorno.

Los datos son ejemplos pequeños y de patrones sencillos, este ejercicio no valida una herramienta para decisiones sobre estudiantes reales. Las importancias son globales y no identifican la causa de una decisión individual. La salida de predict_proba no se presenta como probabilidad validada de abandono.

## Publicar en Streamlit Community Cloud

1. Crea un repositorio en GitHub y sube los archivos de este proyecto, incluyendo `alumnos.csv`, `modelo_riesgo.pkl` y `metricas.json`.
2. No subas `.venv`, `__pycache__` ni `.streamlit/secrets.toml`.
3. En https://share.streamlit.io elige **Create app** y tu repositorio.
4. Selecciona la rama `main` y el archivo `app.py`.
5. En **Advanced settings**, elige Python **3.13** y agrega en **Secrets**:

```toml
GROQ_API_KEY = "TU_CLAVE_REAL"
```

6. Guarda la configuración y presiona **Deploy**.
7. Verifica un perfil bajo (90 %, 9.5, 15 h) y uno alto (55 %, 5.8, 3.5 h), después genera una tutoría para comprobar Groq.

## Pruebas

```powershell
.\.venv\Scripts\python.exe -m unittest test_proyecto -v
```

Las pruebas verifican la lectura de CSV normal y con filas entre comillas, limpieza de datos inválidos, validación de rangos y etiquetas, perfiles de prueba, métricas y el flujo de Streamlit. Las pruebas de interfaz simulan Groq para no consumir la API; la validación real requiere conectar una clave y generar un plan en la app.

## Archivos principales

- `alumnos.csv`: datos originales del laboratorio.
- `entrenar.py`: entrenamiento, exportación y métricas.
- `core.py`: validación de datos y predicción.
- `modelo_riesgo.pkl`: modelo entrenado con joblib.
- `app.py`: aplicación Streamlit.
- `tutoria.py`: conexión con Groq.
- `Cuestionario.md`: las cuatro respuestas y explicación de resultados.
- `Informe_Laboratorio.html`: informe legible e imprimible.
- `requirements.txt`, `.gitignore`, `.streamlit/config.toml` y ejemplo de secretos: soporte de ejecución y despliegue.

## Documentación oficial consultada

- Groq, modelos disponibles: https://console.groq.com/docs/models
- Streamlit, despliegue: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- Streamlit, secretos: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management
