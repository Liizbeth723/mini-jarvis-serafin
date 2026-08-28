"""
memory.py
---------
Memoria de conversacion de corto plazo (los ultimos N turnos).

Requisito cubierto (seccion 5.1 del enunciado):
"Memoria de conversacion de al menos los ultimos turnos, para permitir
preguntas de seguimiento coherentes."

Tambien es la pieza que responde en la sustentacion a la pregunta guia:
"Que pasaria con tu asistente si la conversacion excede la ventana de
contexto del modelo?" -> Aqui se ve exactamente ese mecanismo: se recorta
la memoria a los ultimos MAX_MEMORY_TURNS turnos para no exceder la
ventana de contexto del modelo.
"""
from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class ConversationMemory:
    max_turns: int = 6
    _turns: List[Dict[str, str]] = field(default_factory=list)

    def add_user_message(self, text: str) -> None:
        self._turns.append({"role": "user", "content": text})
        self._trim()

    def add_assistant_message(self, text: str) -> None:
        self._turns.append({"role": "assistant", "content": text})
        self._trim()

    def _trim(self) -> None:
        """Conserva solo los ultimos max_turns MENSAJES (no pares) para
        evitar que la conversacion crezca sin limite y exceda la ventana
        de contexto real del LLM."""
        max_messages = self.max_turns * 2
        if len(self._turns) > max_messages:
            self._turns = self._turns[-max_messages:]

    def get_messages(self, system_prompt: str) -> List[Dict[str, str]]:
        """Arma la lista de mensajes en el formato que espera la API de
        chat de Ollama: [{"role": "system"/"user"/"assistant", "content": ...}]"""
        return [{"role": "system", "content": system_prompt}] + list(self._turns)

    def clear(self) -> None:
        self._turns.clear()

    def __len__(self) -> int:
        return len(self._turns)
