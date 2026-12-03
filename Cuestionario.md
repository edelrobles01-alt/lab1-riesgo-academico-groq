# Cuestionario de reflexión pedagógica

**Alumno: Edel Robles**  
**Docente: Dra. Aiblis Susej Herrera Palafox**  
**Práctica: Entrenamiento de modelo predictivo con dataset CSV y asesoría automatizada en nube**

**1. ¿Por qué el modelo de Machine Learning puede predecir el riesgo de un alumno sin necesidad de escribir sentencias if / else manuales?**

Porque aprende a partir de ejemplos que ya incluyen una respuesta, en este caso analiza la asistencia, el promedio y las horas de estudio junto con la etiqueta de riesgo de cada registro para encontrar patrones que después utiliza al evaluar un caso nuevo, Random Forest combina muchos árboles de decisión y obtiene una clasificación a partir de sus resultados, por eso no tenemos que escribir manualmente cada regla, aunque los árboles sí contienen condiciones que el algoritmo aprendió durante el entrenamiento

**2. ¿Por qué es importante ejecutar df.dropna() al leer un archivo CSV antes de iniciar el entrenamiento del modelo?**

Porque ayuda a quitar las filas que tienen datos faltantes para trabajar con ejemplos completos, si falta el promedio o la etiqueta de riesgo no tendríamos la misma información en todos los registros, en este proyecto primero convertimos las columnas a números y después eliminamos las filas incompletas, también revisamos que los valores estén dentro de los rangos permitidos, en una base real habría que revisar por qué faltan datos antes de decidir si conviene eliminarlos o completarlos, ya que borrar muchas filas puede reducir la información o cambiar la representación del grupo

**3. Una vez generado modelo_riesgo.pkl, ¿por qué la aplicación web no necesita volver a entrenar el modelo cada vez que un usuario presiona el botón?**

Porque ese archivo guarda el modelo que ya aprendió de los datos, incluyendo los árboles y sus divisiones, la aplicación lo recupera con joblib.load y lo utiliza para clasificar los indicadores que ingresa el usuario, además Streamlit conserva el modelo en memoria con st.cache_resource para evitar cargarlo de nuevo en cada interacción, solo sería necesario volver a entrenar si cambiamos los datos o queremos actualizar el modelo

**4. ¿Qué función cumple el modelo predictivo de scikit-learn y qué función cumple la API de Groq en esta aplicación híbrida?**

El modelo de scikit-learn analiza los tres indicadores y devuelve la clasificación de riesgo junto con una puntuación para cada clase, mientras que Groq recibe esos datos y el resultado para redactar recomendaciones de estudio con palabras fáciles de entender, así una herramienta realiza la clasificación y la otra ayuda a explicar los indicadores y propone tres acciones, la respuesta de Groq no demuestra qué variable causó una predicción ni sustituye la revisión de un tutor

**Resultado del entrenamiento**

Se utilizaron los 20 registros del laboratorio, 16 para entrenamiento y 4 para prueba, con 100 árboles y random_state igual a 42, el modelo acertó en 3 de los 4 casos y obtuvo una exactitud del 75 %, hubo dos casos de riesgo bajo clasificados correctamente, un caso de riesgo alto clasificado correctamente y un caso de riesgo bajo clasificado como alto

Este resultado sirve para comprobar el funcionamiento de la práctica, aunque cuatro casos de prueba son insuficientes para asegurar que funcionará igual con estudiantes reales, la puntuación de predict_proba tampoco debe presentarse como una probabilidad comprobada de abandono o de éxito académico
