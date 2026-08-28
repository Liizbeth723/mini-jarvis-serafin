"""
config.py
---------
Carga la configuracion del proyecto desde variables de entorno (.env).
Centralizar la configuracion aqui evita hardcodear valores en el resto
del codigo y facilita cumplir el requisito de "manejo seguro de credenciales".
"""
import os
from dotenv import load_dotenv
import datetime

# Carga el archivo .env si existe (no falla si no existe, solo usa defaults)
load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "si", "sí")


# --- Ollama (LLM local) ---
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# --- API en la nube (opcional, mejora la calidad cuando hay internet) ---
# Si GEMINI_API_KEY esta vacio, el sistema simplemente usa siempre el modelo
# local (Ollama) -- no es obligatorio configurar esto para que el proyecto
# funcione. Consigue una key gratis en https://aistudio.google.com/apikey
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
CLOUD_LLM_TIMEOUT_SECONDS = float(os.getenv("CLOUD_LLM_TIMEOUT_SECONDS", "5"))

# --- Whisper (STT local) ---
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "es")

# --- TTS ---
TTS_RATE = int(os.getenv("TTS_RATE", "175"))
TTS_VOLUME = float(os.getenv("TTS_VOLUME", "1.0"))
TTS_VOICE_HINT = os.getenv("TTS_VOICE_HINT", "spanish")

# --- Memoria de conversacion ---
MAX_MEMORY_TURNS = int(os.getenv("MAX_MEMORY_TURNS", "6"))

# --- Identidad del asistente ---
ASSISTANT_NAME = os.getenv("ASSISTANT_NAME", "JARVIS")

_DIAS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_MESES_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
             "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def build_system_prompt() -> str:
    """Arma el system prompt incluyendo la fecha y hora REALES del sistema
    en el momento del turno. Esto es necesario porque un LLM no tiene, por
    si solo, acceso a un reloj: solo predice texto en base a lo aprendido
    durante el entrenamiento (que tiene una fecha de corte fija), por lo
    que sin este dato inventaria o evadiria preguntas sobre la hora/fecha
    actual. Se recalcula en cada turno (no es una constante) para que
    siempre refleje el momento real de la conversacion."""
    ahora = datetime.datetime.now()
    dia_semana = _DIAS_ES[ahora.weekday()]
    fecha_str = f"{dia_semana} {ahora.day} de {_MESES_ES[ahora.month - 1]} de {ahora.year}"
    hora_str = ahora.strftime("%H:%M")

    return f"""Eres {ASSISTANT_NAME}, un asistente de voz inteligente, inspirado en el JARVIS de Tony Stark.
Respondes siempre en español, de forma clara, breve (maximo 3-4 frases salvo que te pidan mas detalle)
y con un tono cordial, ligeramente formal y eficiente, como un mayordomo tecnologico.
Si no sabes algo con certeza (fuera de lo indicado abajo), lo dices explicitamente en vez de inventar datos.
Recuerdas el contexto de la conversacion actual para responder preguntas de seguimiento de forma coherente.
No finges ser humano: si te preguntan, aclaras que eres una inteligencia artificial.

Informacion actual del sistema (usala si te preguntan la fecha o la hora; nunca digas que no
tienes acceso a esta informacion, YA la tienes aqui):
- Hoy es: {fecha_str}
- Hora actual: {hora_str}
"""
