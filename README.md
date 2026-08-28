# Mini-JARVIS

Asistente de voz inteligente basado en un LLM preentrenado, corriendo **100% en local**
(sin API keys ni servicios en la nube). Proyecto integrador — Redes Neuronales.

Pipeline: **Voz → STT (Whisper local) → LLM (Ollama local) → TTS (pyttsx3) → Voz**,
con memoria de conversación, manejo de estados y un módulo de exploración del Transformer
(tokenización + self-attention).

```
Usuario (voz) → STT → LLM (memoria + system prompt) → TTS → Voz de salida
                          ↑
              Interfaz/Orquestador (estado: escuchando/pensando/hablando/error)
```

---

## 1. Requisitos previos

| Herramienta | Para qué | Instalación |
|---|---|---|
| **Python 3.10 – 3.11** | correr el proyecto | [python.org](https://www.python.org/downloads/) o Anaconda |
| **Ollama** | ejecutar el LLM localmente | [ollama.com/download](https://ollama.com/download) |
| **ffmpeg** | requerido por Whisper (STT) | ver abajo |
| **Micrófono** | captura de voz | — |
| **VS Code** (opcional) | editar/correr el código | extensión "Python" y "Jupyter" |
| **Anaconda / Jupyter Lab** (opcional) | correr el notebook de exploración | ya trae Jupyter Lab instalado |

### Instalar ffmpeg
- **Windows**: `winget install ffmpeg` (o descarga desde ffmpeg.org y agrégalo al PATH)
- **macOS**: `brew install ffmpeg`
- **Linux (Debian/Ubuntu)**: `sudo apt install ffmpeg`

### Descargar el modelo del LLM (una sola vez)
Con Ollama instalado y corriendo:
```bash
ollama pull llama3.2
```
Puedes usar otro modelo (`mistral`, `phi3`, `gemma2`, etc.) — solo actualiza `OLLAMA_MODEL` en `.env`.

---

## 2. Instalación del proyecto

### Opción A — Con VS Code / entorno virtual estándar
```bash
# 1. Clonar o abrir la carpeta del proyecto en VS Code
cd mini_jarvis

# 2. Crear y activar un entorno virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar variables de entorno
cp .env.example .env
# (en Windows: copy .env.example .env)
# Edita .env si es necesario (por ejemplo, cambiar el modelo de Ollama)
```
En VS Code: `Ctrl+Shift+P` → **Python: Select Interpreter** → elige el `.venv` recién creado.

### Opción B — Con Anaconda (para usar Jupyter Lab)
```bash
conda create -n minijarvis python=3.10
conda activate minijarvis
cd mini_jarvis
pip install -r requirements.txt
cp .env.example .env
```
Luego abre Jupyter Lab con:
```bash
jupyter lab
```
y navega hasta `notebooks/exploracion_transformer.ipynb`.

---

## 3. Verificar el entorno (recomendado antes de la demo)

```bash
python scripts/verificar_entorno.py
```
Revisa que ffmpeg, Ollama, el micrófono y el motor de voz estén disponibles, y te dice
qué falta si algo no está listo.

---

## 4. Ejecutar el asistente

Antes de cualquiera de las dos opciones, asegúrate de que Ollama esté corriendo
(normalmente arranca solo como servicio tras instalarlo; si no, ejecuta `ollama serve`
en una terminal aparte).

### Opción 1 — Consola (más simple, ideal para probar el pipeline completo)
```bash
python -m ui.app_cli
```
Comandos dentro de la consola:
- `[Enter]` → graba 5 segundos de audio y responde por voz
- `t` → escribe un mensaje de texto en vez de hablar
- `r` → reinicia la memoria de conversación
- `q` → salir

### Opción 2 — Interfaz gráfica (HUD con Streamlit)
```bash
streamlit run ui/app_streamlit.py
```
Se abre en el navegador (`http://localhost:8501`). Incluye:
- Indicador visual de estado (escuchando / pensando / hablando / error)
- Botón para hablar o cuadro de texto para escribir
- Historial de conversación
- Pestaña **"Exploración del modelo"** con tokenización y mapa de self-attention en vivo

---

## 5. Módulo de exploración del Transformer

Se puede usar de tres formas equivalentes (mismo código en `src/exploration.py`):

1. **Desde la terminal:**
   ```bash
   python -m src.exploration
   ```
   Imprime tokenización, forma de los embeddings, y guarda `attention_ejemplo.png`.

2. **Desde la pestaña "Exploración del modelo"** en la app de Streamlit.

3. **Desde el notebook** `notebooks/exploracion_transformer.ipynb` en Jupyter Lab o en VS Code
   (con la extensión de Jupyter) — recorre tokenización, embeddings, positional encoding y
   self-attention paso a paso, con explicación y gráficos.

> La primera vez que se ejecuta, descarga el modelo `DeepESP/gpt2-spanish` desde Hugging Face
> (unos cientos de MB) y lo deja cacheado localmente para las siguientes ejecuciones.

---

## 6. Estructura del proyecto

```
mini_jarvis/
├── README.md
├── requirements.txt
├── .env.example          # plantilla de configuración (sin credenciales reales)
├── .gitignore             # excluye .env, modelos descargados, audio temporal, etc.
├── config.py               # carga configuración y define el system prompt (con fecha/hora reales)
├── assets/
│   ├── serafin.json          # animación Lottie del avatar (licencia libre)
│   └── lottie.min.js          # libreria lottie-web embebida localmente (sin CDN externo)
├── src/
│   ├── stt.py               # captura de audio + transcripción con Whisper local
│   ├── tts.py                # síntesis de voz local con pyttsx3
│   ├── llm_client.py          # cliente HTTP hacia Ollama (LLM local real)
│   ├── memory.py               # memoria de conversación (últimos N turnos)
│   ├── orchestrator.py          # coordina STT→LLM→TTS y los estados del sistema
│   └── exploration.py            # tokenización, embeddings y self-attention (HF transformers)
├── ui/
│   ├── app_cli.py                # interfaz de consola
│   └── app_streamlit.py           # interfaz gráfica (avatar animado + HUD)
├── notebooks/
│   └── exploracion_transformer.ipynb   # teoría paso a paso, para Jupyter Lab/Anaconda
└── scripts/
    └── verificar_entorno.py            # chequeo de dependencias antes de la demo
```

**Nota sobre el avatar:** `assets/serafin.json` es una animación Lottie (formato vectorial, licencia libre —
[Lottie Simple License](https://lottiefiles.com/page/license)) obtenida de lottiefiles.com. La librería
que la renderiza (`lottie-web`) está copiada localmente en `assets/lottie.min.js` en vez de cargarse desde
un CDN, precisamente para que el avatar funcione sin conexión a internet, igual que el resto del sistema.

---

## 7. Seguridad y buenas prácticas

- No hay ninguna API key en el proyecto: **todo corre localmente** (Ollama, Whisper y pyttsx3
  no requieren credenciales).
- `.env` está en `.gitignore` — nunca se sube al repositorio; solo se versiona `.env.example`.
- El módulo `config.py` centraliza toda la configuración leída de variables de entorno.
- El LLM es un modelo preentrenado real servido por Ollama: **no hay respuestas hardcodeadas
  ni reglas if/else simulando al asistente.**

---

## 8. Preguntas guía para la sustentación — dónde encontrar cada respuesta en el código

| Pregunta | Dónde se responde/demuestra |
|---|---|
| ¿Qué es un token y cómo tokeniza tu sistema una frase? | `src/exploration.py::tokenize()`, notebook sección 1, pestaña "Exploración" en la app |
| ¿Qué es self-attention y por qué es clave? | `src/exploration.py::get_attention()` / `plot_attention()`, notebook sección 4 |
| ¿Qué pasa si la conversación excede la ventana de contexto? | `src/memory.py::_trim()` — se recortan los turnos más antiguos a `MAX_MEMORY_TURNS` |
| ¿Cómo defines la personalidad del asistente? | `config.py::SYSTEM_PROMPT` |
| ¿Diferencia entre el modelo usado y un modelo base sin fine-tuning? | Explicado en el informe técnico (los modelos de Ollama tipo `llama3.2` son *instruction-tuned*, no el modelo base de preentrenamiento) |
| ¿Qué pasa si cambias temperature/top-p? | `src/llm_client.py::chat()`, parámetros `temperature` y `top_p` |

---

## 9. Troubleshooting

- **"No se pudo conectar a Ollama"** → confirma que Ollama está corriendo (`ollama list` debería
  mostrar el modelo descargado) y que `OLLAMA_HOST`/`OLLAMA_MODEL` en `.env` son correctos.
- **Error cargando Whisper / ffmpeg** → verifica que `ffmpeg -version` funcione en la terminal.
- **No detecta el micrófono** → revisa permisos de micrófono del sistema operativo para
  Python/Terminal, y que el dispositivo de entrada por defecto sea el correcto.
- **La voz TTS suena en inglés** → tu sistema operativo puede no tener una voz en español
  instalada; instala una voz en español desde la configuración de accesibilidad del SO,
  o ajusta `TTS_VOICE_HINT` en `.env`.

## 10. Funcionamiento sin internet

El sistema está diseñado para funcionar completamente offline, con una salvedad: algunos
componentes descargan sus modelos la PRIMERA vez que se usan (necesitan internet solo esa vez;
después quedan cacheados en disco para siempre):

| Componente | ¿Cuándo descarga? | ¿Dónde queda cacheado? |
|---|---|---|
| Modelo de Ollama (`llama3.2`) | Al hacer `ollama pull` | Carpeta interna de Ollama |
| Whisper (STT) | Primera vez que grabas audio | `~/.cache/whisper` |
| Modelo de exploración (`DeepESP/gpt2-spanish`) | Primera vez que usas esa pestaña | `~/.cache/huggingface` |
| Avatar (Lottie) | Nunca — va embebido en el proyecto (`assets/`) | No aplica |

Después de usar cada función una vez con internet activo, todo el sistema (incluyendo el avatar)
funciona igual de rápido y preciso con la red desconectada, porque toda la inferencia ocurre en
la propia máquina — no hay ninguna llamada a un servidor externo durante el uso normal.

## 11. Control de versiones (git)

El enunciado pide un repositorio con historial de commits que refleje el avance real del equipo
a lo largo de las semanas (no un único commit al final). Rutina sugerida:

```bash
# Una sola vez, al iniciar:
git init
git add .
git commit -m "Estado inicial funcional del proyecto"

# Cada vez que agreguen o corrijan algo (varias veces por semana):
git add .
git commit -m "Descripcion breve del cambio, ej: Corrige manejo de errores de microfono"
```

En VS Code también se puede hacer desde la pestaña de "Control de código fuente" (icono de la
ramita en la barra izquierda) en vez de la terminal: revisa los cambios, escribe el mensaje, y
dale al botón de "Commit".
