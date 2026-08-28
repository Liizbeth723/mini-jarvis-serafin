"""
llm_client.py
-------------
Cliente para hablar con un LLM PREENTRENADO REAL que corre localmente
mediante Ollama (https://ollama.com). Esto cumple el requisito tecnico:

"El LLM debe ser un modelo preentrenado real (por API en la nube o
ejecutado localmente). No se permite simular las respuestas con reglas
fijas (if/else) ni con texto hardcodeado."

Ollama expone una API REST local (por defecto en http://localhost:11434)
sobre la cual hacemos peticiones HTTP normales con `requests`. No se
necesita ninguna API key: todo corre en la maquina del usuario.

Antes de usar este modulo hay que:
    1. Instalar Ollama (https://ollama.com/download)
    2. Descargar un modelo, por ejemplo:  ollama pull llama3.2
    3. Dejar Ollama corriendo (normalmente arranca solo como servicio)
"""
import json
import requests

import config


class LLMConnectionError(Exception):
    """Se lanza cuando no se puede contactar al servidor local de Ollama."""


class LLMClient:
    def __init__(self, host: str = None, model: str = None):
        self.host = (host or config.OLLAMA_HOST).rstrip("/")
        self.model = model or config.OLLAMA_MODEL

    def is_available(self) -> bool:
        """Verifica rapidamente si Ollama esta corriendo y accesible."""
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=3)
            return r.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def chat(self, messages, temperature: float = 0.7, top_p: float = 0.9) -> str:
        """
        Envia el historial de mensajes al modelo y devuelve el texto de
        respuesta completo (no streaming, para simplificar el manejo de
        errores en la interfaz).

        `temperature` y `top_p` son justamente los parametros de inferencia
        que la rubrica pide poder explicar y demostrar en vivo.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
            },
        }
        try:
            resp = requests.post(
                f"{self.host}/api/chat",
                data=json.dumps(payload),
                headers={"Content-Type": "application/json"},
                timeout=120,
            )
        except requests.exceptions.ConnectionError as e:
            raise LLMConnectionError(
                f"No se pudo conectar a Ollama en {self.host}. "
                f"¿Esta corriendo 'ollama serve' / la app de Ollama? Detalle: {e}"
            )
        except requests.exceptions.Timeout:
            raise LLMConnectionError(
                "Ollama tardo demasiado en responder (timeout). "
                "El modelo puede ser muy grande para tu maquina."
            )

        if resp.status_code != 200:
            raise LLMConnectionError(
                f"Ollama respondio con error {resp.status_code}: {resp.text}"
            )

        data = resp.json()
        content = data.get("message", {}).get("content", "").strip()
        if not content:
            raise LLMConnectionError("El modelo devolvio una respuesta vacia.")
        return content


class CloudLLMError(Exception):
    """Se lanza cuando la API en la nube no esta disponible o falla
    (sin internet, sin API key, error del proveedor, etc.)."""


class CloudLLMClient:
    """Cliente para la API en la nube de Google Gemini (capa gratuita,
    sin tarjeta de credito). Es un extra OPCIONAL: si no hay API key
    configurada o no hay internet, simplemente no se usa y el sistema
    cae al modelo local (Ollama) sin que el usuario note ningun error.

    Consigue una API key gratis en: https://aistudio.google.com/apikey
    """

    def __init__(self, api_key: str = None, model: str = None, timeout: float = None):
        self.api_key = api_key if api_key is not None else config.GEMINI_API_KEY
        self.model = model or config.GEMINI_MODEL
        self.timeout = timeout or config.CLOUD_LLM_TIMEOUT_SECONDS

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages, temperature: float = 0.7) -> str:
        if not self.api_key:
            raise CloudLLMError("No hay API key de Gemini configurada (GEMINI_API_KEY vacio).")

        # Convertir del formato estilo Ollama/OpenAI (role/content) al
        # formato que espera la API de Gemini (system_instruction + contents)
        system_text = None
        contents = []
        for m in messages:
            if m["role"] == "system":
                system_text = m["content"]
                continue
            rol_gemini = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": rol_gemini, "parts": [{"text": m["content"]}]})

        payload = {"contents": contents, "generationConfig": {"temperature": temperature}}
        if system_text:
            payload["system_instruction"] = {"parts": [{"text": system_text}]}

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        try:
            resp = requests.post(
                url,
                json=payload,
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                timeout=self.timeout,
            )
        except requests.exceptions.RequestException as e:
            # Sin internet, timeout, DNS caido, etc. -> disparara el fallback local
            raise CloudLLMError(f"Sin conexion a la API en la nube: {e}")

        if resp.status_code != 200:
            raise CloudLLMError(f"Error {resp.status_code} de la API en la nube: {resp.text[:200]}")

        data = resp.json()
        try:
            texto = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError, TypeError):
            raise CloudLLMError("Respuesta inesperada de la API en la nube.")
        if not texto:
            raise CloudLLMError("La API en la nube devolvio una respuesta vacia.")
        return texto


class HybridLLMClient:
    """Orquesta los dos LLM: intenta primero la nube (mejor calidad, si
    hay API key configurada Y hay internet) y, si no esta disponible o
    falla por cualquier motivo, cae automaticamente al modelo local
    (Ollama) sin interrumpir la conversacion. El usuario no tiene que
    hacer nada distinto -- el sistema decide solo en cada turno."""

    def __init__(self):
        self.local = LLMClient()
        self.cloud = CloudLLMClient()

    def is_available(self) -> bool:
        # El local es el que garantiza que el sistema pueda funcionar
        # siempre (con o sin internet), asi que es el chequeo minimo.
        return self.local.is_available()

    def chat(self, messages, temperature: float = 0.7, top_p: float = 0.9):
        """Devuelve una tupla (texto_respuesta, fuente) donde fuente es
        'nube' o 'local', para que la interfaz pueda mostrar cual de los
        dos motores respondio (util para la sustentacion en vivo)."""
        if self.cloud.is_configured():
            try:
                texto = self.cloud.chat(messages, temperature=temperature)
                return texto, "nube"
            except CloudLLMError:
                pass  # cae al local en silencio, sin interrumpir al usuario

        texto = self.local.chat(messages, temperature=temperature, top_p=top_p)
        return texto, "local"
