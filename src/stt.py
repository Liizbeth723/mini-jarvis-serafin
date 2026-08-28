"""
stt.py
------
Speech-to-Text 100% local con OpenAI Whisper (modelo preentrenado que se
ejecuta en la propia maquina, sin enviar audio a ninguna nube).

Flujo:
    1. Se graba audio del microfono con `sounddevice` durante N segundos.
    2. Se guarda como .wav temporal.
    3. Se transcribe con un modelo Whisper cargado localmente.

Requisito cubierto: "Captura de voz del usuario y transcripcion a texto (STT)"
y "Manejo de errores (sin conexion, audio no reconocido, respuesta vacia, etc.)"
"""
import os
import tempfile
import wave

import numpy as np
import sounddevice as sd
import whisper

import config


class STTError(Exception):
    """Error de captura o transcripcion de audio."""


class SpeechToText:
    def __init__(self, model_size: str = None, language: str = None):
        self.model_size = model_size or config.WHISPER_MODEL_SIZE
        self.language = language or config.WHISPER_LANGUAGE
        self._model = None  # carga perezosa (lazy) porque pesa varios cientos de MB

    def _ensure_model_loaded(self):
        if self._model is None:
            try:
                self._model = whisper.load_model(self.model_size)
            except Exception as e:
                raise STTError(
                    f"No se pudo cargar el modelo Whisper '{self.model_size}'. "
                    f"Verifica que ffmpeg este instalado y que haya conexion "
                    f"la primera vez (para descargar el modelo). Detalle: {e}"
                )

    def record_audio(self, duration_seconds: float = 5.0, samplerate: int = 16000) -> str:
        """Graba `duration_seconds` de audio del microfono por defecto y
        devuelve la ruta a un archivo .wav temporal."""
        try:
            audio = sd.rec(
                int(duration_seconds * samplerate),
                samplerate=samplerate,
                channels=1,
                dtype="int16",
            )
            sd.wait()
        except Exception as e:
            raise STTError(
                f"No se pudo acceder al microfono. Verifica permisos del "
                f"sistema operativo y que haya un microfono conectado. Detalle: {e}"
            )

        if np.max(np.abs(audio)) < 50:
            # Audio practicamente en silencio: probablemente no habia mic activo
            raise STTError("No se detecto audio (silencio). Intenta hablar mas cerca del microfono.")

        tmp_path = os.path.join(tempfile.gettempdir(), "mini_jarvis_input.wav")
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # int16 -> 2 bytes
            wf.setframerate(samplerate)
            wf.writeframes(audio.tobytes())
        return tmp_path

    def transcribe(self, wav_path: str) -> str:
        """Transcribe un archivo .wav a texto usando Whisper local."""
        self._ensure_model_loaded()
        try:
            result = self._model.transcribe(wav_path, language=self.language, fp16=False)
        except Exception as e:
            raise STTError(f"Fallo la transcripcion del audio. Detalle: {e}")

        text = result.get("text", "").strip()
        if not text:
            raise STTError("No se reconocio ningun texto en el audio (audio no reconocido).")
        return text

    def listen_and_transcribe(self, duration_seconds: float = 5.0) -> str:
        """Atajo: graba y transcribe en un solo paso."""
        wav_path = self.record_audio(duration_seconds=duration_seconds)
        return self.transcribe(wav_path)
