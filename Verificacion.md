# Verificación de la entrega

Fecha: 3 de diciembre de 2026, zona horaria de Mazatlán

Aplicación pública: https://lab1-riesgo-academico-edel.streamlit.app/

Repositorio: https://github.com/edelrobles01-alt/lab1-riesgo-academico-groq

## Comprobaciones realizadas

- Entrenamiento ejecutado con los 20 registros originales, 16 de entrenamiento y 4 de prueba, exactitud del 75 %.
- Archivo modelo_riesgo.pkl exportado y cargado correctamente en Streamlit Cloud con Python 3.13.
- Cinco pruebas automatizadas de datos, validación, predicción y métricas aprobadas en el entorno local.
- Sintaxis de todos los archivos Python y de los dos archivos TOML comprobada.
- Perfil bajo probado desde la app pública: 90 % de asistencia, promedio 9.5 y 15 horas de estudio, clasificación baja y puntuación para alto de 0 %.
- Perfil alto probado desde la app pública: 55 % de asistencia, promedio 5.8 y 3.5 horas de estudio, clasificación alta y puntuación para alto de 100 %.
- Se generaron tutorías reales para ambos perfiles mediante Groq con el modelo openai/gpt-oss-20b.
- El resultado y el plan se conservaron al cambiar de pestaña, una evaluación nueva eliminó el plan anterior.
- Se revisó la pestaña de datos y resultados, con 16 registros de entrenamiento, 4 de prueba, exactitud del 75 % y gráfico de importancias.
- Se inspeccionó visualmente la app pública después de corregir el icono de estado para cumplir el formato de emoji que exige Streamlit.
- La clave real se configuró en Secrets de Streamlit Cloud y quedó fuera del repositorio y del archivo ZIP.
- El ZIP se validó, sin archivos corruptos y sin claves reales.

## Alcance de la verificación

Las dos pruebas automatizadas de interfaz incluidas usan AppTest y simulan Groq, en este entorno local no pudieron completarse porque Windows no permitió crear el par de sockets requerido por el bucle de eventos, la interfaz se comprobó directamente en la aplicación pública con resultados reales de Groq

La consulta local directa a Groq tampoco pudo completarse por la restricción de resolución de red del entorno de ejecución, la misma integración sí funcionó en Streamlit Cloud

Los porcentajes de los perfiles son salidas del bosque entrenado con datos de ejemplo, no probabilidades validadas de abandono o éxito en alumnos reales, el 75 % de exactitud corresponde únicamente a cuatro casos de prueba
