"""
app_cli.py
----------
Interfaz de linea de comandos de Mini-JARVIS. Es la version mas simple
y confiable para probar el pipeline completo STT -> LLM -> TTS end-to-end,
tal como pide la Semana 2 del cronograma ("Primera version funcional de
extremo a extremo por linea de comandos").

Uso:
    python -m ui.app_cli
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.orchestrator import JarvisOrchestrator, EstadoAsistente
from src.stt import STTError
from src.llm_client import LLMConnectionError
from src.tts import TTSError

ICONOS_ESTADO = {
    EstadoAsistente.INACTIVO: "💤",
    EstadoAsistente.ESCUCHANDO: "🎙️ ",
    EstadoAsistente.PENSANDO: "🤔",
    EstadoAsistente.HABLANDO: "🔊",
    EstadoAsistente.ERROR: "⚠️ ",
}


def mostrar_estado(estado: EstadoAsistente, detalle: str = ""):
    icono = ICONOS_ESTADO.get(estado, "")
    print(f"[{icono} {estado.value.upper()}] {detalle}")


def main():
    print("=" * 60)
    print(f"  {config.ASSISTANT_NAME} — Mini-JARVIS (modo consola)")
    print("=" * 60)

    orquestador = JarvisOrchestrator(on_state_change=mostrar_estado)

    if not orquestador.check_llm_ready():
        print(
            f"\n⚠️  No se pudo conectar con Ollama en {config.OLLAMA_HOST}.\n"
            f"   Asegurate de tener Ollama instalado y corriendo, y de haber\n"
            f"   descargado el modelo con: ollama pull {config.OLLAMA_MODEL}\n"
        )
        return

    print("\nComandos: [enter] = hablar por voz | 't' = escribir texto | 'r' = reiniciar memoria | 'q' = salir\n")

    while True:
        comando = input("\n> ").strip().lower()

        if comando == "q":
            print("Hasta luego.")
            break

        elif comando == "r":
            orquestador.reset_conversation()
            print("Memoria de conversacion reiniciada.")
            continue

        elif comando == "t":
            texto = input("Escribe tu mensaje: ").strip()
            if not texto:
                continue
            try:
                respuesta = orquestador.process_text_turn(texto)
                print(f"\n{config.ASSISTANT_NAME}: {respuesta}")
            except LLMConnectionError as e:
                print(f"\n[ERROR LLM] {e}")
            continue

        else:
            # Cualquier otra tecla (o enter) dispara un turno por voz
            try:
                resultado = orquestador.process_voice_turn(duration_seconds=5.0)
                print(f"\nTú dijiste: {resultado['user_text']}")
                print(f"{config.ASSISTANT_NAME}: {resultado['assistant_text']}")
            except STTError as e:
                print(f"\n[ERROR STT] {e}")
            except LLMConnectionError as e:
                print(f"\n[ERROR LLM] {e}")
            except TTSError as e:
                print(f"\n[ERROR TTS] {e}")


if __name__ == "__main__":
    main()
