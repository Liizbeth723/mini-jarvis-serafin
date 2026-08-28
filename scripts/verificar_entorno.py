"""
verificar_entorno.py
---------------------
Chequeo rapido de que todo lo necesario esta instalado y accesible ANTES
de correr la demo (util antes de la sustentacion en vivo).

Uso:
    python scripts/verificar_entorno.py
"""
import shutil
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config


def check(nombre, ok, extra=""):
    simbolo = "✅" if ok else "❌"
    print(f"{simbolo} {nombre}" + (f" — {extra}" if extra else ""))
    return ok


def main():
    print("Verificando entorno de Mini-JARVIS...\n")
    todo_ok = True

    # ffmpeg (requerido por whisper)
    todo_ok &= check("ffmpeg instalado", shutil.which("ffmpeg") is not None,
                      "necesario para Whisper (STT)")

    # Ollama accesible
    try:
        from src.llm_client import LLMClient
        cliente = LLMClient()
        disponible = cliente.is_available()
        todo_ok &= check(f"Ollama accesible en {config.OLLAMA_HOST}", disponible)
    except Exception as e:
        todo_ok &= check("Ollama accesible", False, str(e))

    # Microfono
    try:
        import sounddevice as sd
        dispositivos = sd.query_devices()
        hay_entrada = any(d["max_input_channels"] > 0 for d in dispositivos)
        todo_ok &= check("Microfono detectado", hay_entrada)
    except Exception as e:
        todo_ok &= check("Microfono detectado", False, str(e))

    # Motor TTS
    try:
        import pyttsx3
        engine = pyttsx3.init()
        voces = engine.getProperty("voices")
        todo_ok &= check("Motor de voz (TTS) del sistema disponible", len(voces) > 0,
                          f"{len(voces)} voz(es) encontradas")
    except Exception as e:
        todo_ok &= check("Motor de voz (TTS) del sistema disponible", False, str(e))

    print("\n" + ("Todo listo. 🚀" if todo_ok else "Hay pendientes por resolver antes de la demo. Revisa el README."))


if __name__ == "__main__":
    main()
