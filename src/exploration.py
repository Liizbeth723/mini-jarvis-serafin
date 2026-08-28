"""
exploration.py
---------------
"Modulo de exploracion del modelo" exigido en la seccion 5.1:

"Un script o seccion de la aplicacion que muestre, para al menos una
entrada de ejemplo, la tokenizacion y, si el modelo lo permite, una
visualizacion o inspeccion de los pesos de atencion."

Ollama (usado para el chat) no expone los pesos internos de atencion a
traves de su API REST, asi que para esta pieza usamos directamente la
libreria `transformers` de Hugging Face con un modelo pequeño tipo GPT-2
en español, cargado localmente con output_attentions=True. Esto permite
inspeccionar de verdad: tokenizacion, embeddings y matrices de atencion
del mismo tipo de arquitectura (decoder-only) que usa el LLM del chat.

Este modulo se puede usar tanto desde un script (python -m src.exploration)
como desde el notebook de Jupyter, y es el que sustenta las respuestas a
las preguntas guia de la sustentacion sobre tokenizacion y self-attention.
"""
from typing import List

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

# Modelo pequeño, decoder-only, entrenado en español -> ideal para explicar
# tokenizacion/self-attention sin necesitar una GPU potente.
DEFAULT_MODEL_NAME = "DeepESP/gpt2-spanish"


class ModelExplorer:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self):
        if self._tokenizer is None or self._model is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(
                self.model_name, output_attentions=True
            )
            self._model.eval()

    def tokenize(self, text: str) -> List[str]:
        """Devuelve la lista de tokens (subpalabras) en los que el modelo
        divide el texto de entrada. Es exactamente lo que se debe poder
        demostrar en vivo: 'Que es un token y como tokeniza tu sistema
        una frase de ejemplo?'."""
        self._ensure_loaded()
        ids = self._tokenizer.encode(text)
        tokens = self._tokenizer.convert_ids_to_tokens(ids)
        return tokens

    def get_embeddings(self, text: str) -> np.ndarray:
        """Devuelve la matriz de embeddings (uno por token) que el modelo
        usa como representacion vectorial inicial de cada token."""
        self._ensure_loaded()
        inputs = self._tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            embed_layer = self._model.get_input_embeddings()
            embeddings = embed_layer(inputs["input_ids"])[0]
        return embeddings.numpy()

    def get_attention(self, text: str):
        """
        Corre el texto por el modelo y devuelve:
            - tokens: lista de tokens
            - attentions: tupla con un tensor de atencion por cada capa,
              de forma (num_heads, seq_len, seq_len)

        Esto es lo que permite inspeccionar el mecanismo de self-attention:
        para cada token, cuanto "atiende" a cada uno de los demas tokens
        de la secuencia.
        """
        self._ensure_loaded()
        inputs = self._tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**inputs)
        tokens = self._tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        # outputs.attentions: tupla (num_capas) de tensores (1, num_heads, seq, seq)
        attentions = [layer_att[0].numpy() for layer_att in outputs.attentions]
        return tokens, attentions

    def plot_attention(self, text: str, layer: int = -1, head: int = 0, save_path: str = None):
        """Genera un heatmap matplotlib de la atencion de una capa/cabeza
        especifica para la entrada de ejemplo. Si save_path se indica,
        guarda la imagen en vez de mostrarla (util para el informe tecnico
        y para usarlo sin entorno grafico)."""
        import matplotlib.pyplot as plt

        tokens, attentions = self.get_attention(text)
        att_matrix = attentions[layer][head]  # (seq_len, seq_len)

        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(att_matrix, cmap="viridis")
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90)
        ax.set_yticklabels(tokens)
        ax.set_xlabel("Token atendido (key)")
        ax.set_ylabel("Token que atiende (query)")
        ax.set_title(f"Self-attention · capa {layer} · cabeza {head}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150)
            plt.close(fig)
            return save_path
        else:
            plt.show()
            return None


def demo():
    """Demo de linea de comandos: python -m src.exploration"""
    explorer = ModelExplorer()
    ejemplo = "Jarvis, ¿qué clima hace hoy en Quito?"

    print(f"\nTexto de ejemplo: {ejemplo!r}\n")

    print("1) Tokenizacion:")
    tokens = explorer.tokenize(ejemplo)
    print("   ", tokens)

    print("\n2) Embeddings (forma de la matriz, un vector por token):")
    emb = explorer.get_embeddings(ejemplo)
    print("   shape:", emb.shape, "-> (num_tokens, dimension_embedding)")

    print("\n3) Atencion (self-attention):")
    tokens, attentions = explorer.get_attention(ejemplo)
    print(f"    Numero de capas: {len(attentions)}")
    print(f"    Forma por capa: {attentions[0].shape} -> (num_heads, seq_len, seq_len)")

    out_path = "attention_ejemplo.png"
    explorer.plot_attention(ejemplo, layer=-1, head=0, save_path=out_path)
    print(f"\n Imagen de atencion guardada en: {out_path}")


if __name__ == "__main__":
    demo()
