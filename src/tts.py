"""
tts.py
------
Text-to-Speech local con pyttsx3 (usa el motor de voz del sistema operativo:
SAPI5 en Windows, NSSpeechSynthesizer en macOS, espeak en Linux). No requiere
internet ni API keys.

Requisito cubierto: "Conversion de la respuesta del LLM a voz (TTS) y
reproduccion de audio."
"""
import pyttsx3

import config


class TTSError(Exception):
    """Error al sintetizar o reproducir voz."""


class TextToSpeech:
    def __init__(self, rate: int = None, volume: float = None, voice_hint: str = None):
        self.rate = rate or config.TTS_RATE
        self.volume = volume if volume is not None else config.TTS_VOLUME
        self.voice_hint = (voice_hint or config.TTS_VOICE_HINT).lower()
        self._engine = None

    def _ensure_engine(self):
        if self._engine is not None:
            return
        try:
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self.rate)
            self._engine.setProperty("volume", self.volume)
            self._select_spanish_voice_if_available()
        except Exception as e:
            raise TTSError(f"No se pudo inicializar el motor de voz del sistema. Detalle: {e}")

    def _select_spanish_voice_if_available(self):
        """Intenta elegir automaticamente una voz en espanol instalada en
        el sistema operativo. Si no encuentra ninguna, deja la voz por
        defecto (mejor eso que fallar)."""
        try:
            voices = self._engine.getProperty("voices")
            for v in voices:
                name = (v.name or "").lower()
                vid = (v.id or "").lower()
                langs = " ".join([str(l).lower() for l in getattr(v, "languages", [])])
                if self.voice_hint in name or self.voice_hint in vid or "es" in langs or "es_" in vid:
                    self._engine.setProperty("voice", v.id)
                    break
        except Exception:
            # Si algo falla eligiendo voz, simplemente seguimos con la voz default
            pass

    def speak(self, text: str) -> None:
        if not text or not text.strip():
            raise TTSError("No hay texto para convertir a voz (respuesta vacia).")
        self._ensure_engine()
        try:
            self._engine.say(text)
            self._engine.runAndWait()
        except Exception as e:
            raise TTSError(f"Fallo la reproduccion de audio. Detalle: {e}")

    def save_to_file(self, text: str, output_path: str) -> str:
        """Guarda la voz sintetizada a un archivo .wav/.mp3 en vez de
        reproducirla directamente (util para la interfaz Streamlit, que
        no puede usar el altavoz del servidor)."""
        if not text or not text.strip():
            raise TTSError("No hay texto para convertir a voz (respuesta vacia).")
        self._ensure_engine()
        try:
            self._engine.save_to_file(text, output_path)
            self._engine.runAndWait()
        except Exception as e:
            raise TTSError(f"Fallo al generar el archivo de audio. Detalle: {e}")
        return output_path
