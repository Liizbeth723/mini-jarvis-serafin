"""
orchestrator.py
----------------
Es el "Interfaz (UI) + Orquestador" del diagrama de arquitectura del
enunciado: coordina el flujo completo Usuario -> STT -> LLM -> TTS,
mantiene el estado del sistema (escuchando / pensando / hablando / error)
y la memoria de conversacion.

Tanto la app de consola (ui/app_cli.py) como la app Streamlit
(ui/app_streamlit.py) usan esta MISMA clase, para no duplicar logica de
negocio en cada interfaz.
"""
from enum import Enum
from typing import Callable, Optional

import config
from src.stt import SpeechToText, STTError
from src.tts import TextToSpeech, TTSError
from src.llm_client import HybridLLMClient, LLMConnectionError, CloudLLMError
from src.memory import ConversationMemory


class EstadoAsistente(str, Enum):
    INACTIVO = "inactivo"
    ESCUCHANDO = "escuchando"
    PENSANDO = "pensando"
    HABLANDO = "hablando"
    ERROR = "error"


class JarvisOrchestrator:
    def __init__(self, on_state_change: Optional[Callable[[EstadoAsistente], None]] = None):
        self.stt = SpeechToText()
        self.tts = TextToSpeech()
        self.llm = HybridLLMClient()
        self.memory = ConversationMemory(max_turns=config.MAX_MEMORY_TURNS)
        self.state = EstadoAsistente.INACTIVO
        self.last_source = None  # 'nube' o 'local' -- de donde vino la ultima respuesta
        self._on_state_change = on_state_change

    def _set_state(self, state: EstadoAsistente, detail: str = ""):
        self.state = state
        if self._on_state_change:
            self._on_state_change(state, detail)

    def check_llm_ready(self) -> bool:
        return self.llm.is_available()

    def process_voice_turn(self, duration_seconds: float = 5.0, speak_reply: bool = True):
        """
        Ejecuta un turno completo de conversacion por voz:
        escuchar -> transcribir -> pensar (LLM) -> hablar.

        Devuelve un dict con 'user_text' y 'assistant_text', o lanza una
        excepcion controlada (STTError / LLMConnectionError / TTSError)
        que la interfaz debe capturar para mostrar el estado ERROR sin
        que la aplicacion se caiga.
        """
        try:
            self._set_state(EstadoAsistente.ESCUCHANDO, "Grabando audio del microfono...")
            user_text = self.stt.listen_and_transcribe(duration_seconds=duration_seconds)
        except STTError as e:
            self._set_state(EstadoAsistente.ERROR, str(e))
            raise

        assistant_text = self.process_text_turn(user_text)

        if speak_reply:
            try:
                self._set_state(EstadoAsistente.HABLANDO, "Reproduciendo respuesta...")
                self.tts.speak(assistant_text)
            except TTSError as e:
                self._set_state(EstadoAsistente.ERROR, str(e))
                raise

        self._set_state(EstadoAsistente.INACTIVO, "")
        return {"user_text": user_text, "assistant_text": assistant_text}

    def process_text_turn(self, user_text: str) -> str:
        """Version solo-texto del turno (util para la interfaz Streamlit,
        para depuracion, o si el usuario prefiere escribir en vez de
        hablar). No pasa por STT ni TTS."""
        self.memory.add_user_message(user_text)

        try:
            self._set_state(EstadoAsistente.PENSANDO, "Consultando al modelo (nube si hay internet, si no local)...")
            messages = self.memory.get_messages(config.build_system_prompt())
            assistant_text, fuente = self.llm.chat(messages)
            self.last_source = fuente
        except LLMConnectionError as e:
            self._set_state(EstadoAsistente.ERROR, str(e))
            raise

        self.memory.add_assistant_message(assistant_text)
        return assistant_text

    def reset_conversation(self):
        self.memory.clear()
        self._set_state(EstadoAsistente.INACTIVO, "Conversacion reiniciada.")
