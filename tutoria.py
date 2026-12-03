"""Conexión real a Groq; no genera respuestas simuladas."""
from groq import Groq

PREFERRED = ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant")


def generar_plan(api_key, resultado, modelo_configurado=""):
    client = Groq(api_key=api_key, timeout=35.0, max_retries=1)
    try:
        available = {m.id for m in client.models.list().data}
        candidates = [modelo_configurado] if modelo_configurado else list(PREFERRED)
        chosen = next((name for name in candidates if name in available), None)
        if not chosen:
            raise ValueError("No hay un modelo de chat compatible; configura GROQ_MODEL con un modelo activo")
        state = "ALTO" if resultado["riesgo"] else "BAJO"
        response = client.chat.completions.create(
            model=chosen,
            messages=[
                {"role": "system", "content": (
                    "Eres un tutor universitario cercano y respetuoso, responde en español con palabras sencillas. "
                    "Es una demostración con datos de ejemplo y un modelo entrenado con 20 filas. "
                    "No es un diagnóstico ni una probabilidad validada de abandono. "
                    "Describe los indicadores sin afirmar qué variable causó la decisión individual del bosque. "
                    "No inventes explicaciones causales, problemas personales ni datos que no recibiste. "
                    "No prometas aprobación o éxito académico. "
                    "Escribe un análisis breve y tres acciones concretas, realistas y medibles para una semana."
                )},
                {"role": "user", "content": (
                    f"Asistencia: {resultado['asistencia']}%; promedio: {resultado['promedio']}/10; "
                    f"estudio: {resultado['horas_estudio']} horas por semana; clasificación del modelo: {state}. "
                    f"Puntuación del bosque para la clase alto: {resultado['probabilidad_alto']:.1%}. "
                    "Usa dos apartados: Análisis de indicadores y Plan de acción (3 pasos). "
                    "Máximo 220 palabras, sin repetir los datos innecesariamente."
                )},
            ],
            temperature=0.4,
            max_completion_tokens=1800,
        )
        content = response.choices[0].message.content
        if not content or not content.strip():
            raise ValueError("El proveedor devolvió una respuesta vacía; vuelve a intentar")
        return chosen, content
    finally:
        client.close()
