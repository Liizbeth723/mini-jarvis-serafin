"""
app_streamlit.py
-----------------
Interfaz grafica (HUD tipo JARVIS) construida con Streamlit.

Cumple el requisito: "Interfaz grafica ... que muestre claramente el
estado del sistema en cada momento (escuchando / pensando / hablando / error)"
y ademas incluye el modulo de exploracion (tokenizacion + atencion) como
seccion visible dentro de la misma app.

El avatar es una animacion Lottie (vector, licencia libre) renderizada con
la libreria lottie-web, EMBEBIDA COMPLETA dentro del HTML que se envia al
navegador (ver assets/lottie.min.js). Esto es intencional: así el avatar
funciona 100% sin conexion a internet, sin depender de ningun CDN externo
en tiempo de ejecucion -- cumple el requisito del proyecto de que todo
corra localmente.

Uso:
    streamlit run ui/app_streamlit.py
"""
import os
import sys
import json
import uuid
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import streamlit.components.v1 as components

import config
from src.orchestrator import JarvisOrchestrator, EstadoAsistente
from src.stt import STTError
from src.llm_client import LLMConnectionError
from src.tts import TTSError, TextToSpeech
from src.exploration import ModelExplorer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOTTIE_FILE_PATH = os.path.join(PROJECT_ROOT, "assets", "serafin.json")
LOTTIE_JS_PATH = os.path.join(PROJECT_ROOT, "assets", "lottie.min.js")

st.set_page_config(page_title=f"{config.ASSISTANT_NAME} · Mini-JARVIS", page_icon="🎙️", layout="wide")

ESTADO_COLORES = {
    EstadoAsistente.INACTIVO: "#6c757d",
    EstadoAsistente.ESCUCHANDO: "#4FA8FF",
    EstadoAsistente.PENSANDO: "#FFC857",
    EstadoAsistente.HABLANDO: "#35D0C0",
    EstadoAsistente.ERROR: "#FF5C7A",
}
ESTADO_TEXTO = {
    EstadoAsistente.INACTIVO: "Inactivo",
    EstadoAsistente.ESCUCHANDO: "🎙️ Escuchando...",
    EstadoAsistente.PENSANDO: "🤔 Pensando...",
    EstadoAsistente.HABLANDO: "🔊 Hablando...",
    EstadoAsistente.ERROR: "⚠️ Error",
}
VELOCIDAD_POR_ESTADO = {
    EstadoAsistente.INACTIVO: 0.7,
    EstadoAsistente.ESCUCHANDO: 1.3,
    EstadoAsistente.PENSANDO: 1.1,
    EstadoAsistente.HABLANDO: 1.6,
    EstadoAsistente.ERROR: 1.0,
}


@st.cache_data(show_spinner=False)
def _cargar_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def _cargar_texto(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _init_session():
    if "orchestrator" not in st.session_state:
        st.session_state.orchestrator = JarvisOrchestrator()
    if "history" not in st.session_state:
        st.session_state.history = []
    if "estado_actual" not in st.session_state:
        st.session_state.estado_actual = EstadoAsistente.INACTIVO
    if "detalle_estado" not in st.session_state:
        st.session_state.detalle_estado = ""
    if "audio_pendiente" not in st.session_state:
        st.session_state.audio_pendiente = None


def render_hero_avatar():
    """Avatar grande y centrado, con un anillo de brillo que envuelve
    TODO el personaje (no un cuadro separado) y cambia de color segun el
    estado. Todo -- estilos, contenedor, libreria lottie-web y los datos
    de la animacion -- va en un UNICO bloque HTML/JS (un solo
    components.html) para que quede realmente anidado y funcione sin
    depender de internet."""
    estado = st.session_state.estado_actual
    color = ESTADO_COLORES.get(estado, "#6c757d")
    texto = ESTADO_TEXTO.get(estado, estado.value)
    velocidad = VELOCIDAD_POR_ESTADO.get(estado, 1.0)

    animacion = _cargar_json(LOTTIE_FILE_PATH)
    lottie_js = _cargar_texto(LOTTIE_JS_PATH)

    if animacion is None or lottie_js is None:
        faltantes = []
        if animacion is None:
            faltantes.append("assets/serafin.json")
        if lottie_js is None:
            faltantes.append("assets/lottie.min.js")
        st.warning("Faltan archivos del avatar: " + ", ".join(faltantes) + " (ver README).")
        return

    # Aislar el JSON de forma segura dentro de un <script>
    animacion_js = json.dumps(animacion).replace("</", "<\\/")

    html = f"""
    <div style="display:flex;justify-content:center;align-items:center;
                width:100%; padding:6px 0 2px 0; font-family:'Segoe UI',sans-serif;">
      <div style="width:100%; max-width:460px; padding:26px 20px 22px 20px;
                  border-radius:36px; display:flex; flex-direction:column; align-items:center;
                  background:radial-gradient(120% 100% at 30% 0%, #1c2547 0%, #0f1526 70%);
                  border:1px solid {color}55; box-shadow:0 0 55px -6px {color};
                  transition: box-shadow 0.5s ease, border-color 0.5s ease;
                  box-sizing:border-box;">
        <div id="lottie-anim" style="width:320px; height:320px;"></div>
        <div style="margin-top:8px;font-weight:800;letter-spacing:2px;font-size:1.5rem;
                    color:#eef1fb;text-transform:uppercase;">{config.ASSISTANT_NAME}</div>
        <div style="margin-top:2px;font-weight:700;letter-spacing:1px;font-size:1.05rem;
                    color:{color};">{texto}</div>
      </div>
    </div>
    <script>{lottie_js}</script>
    <script>
      var _anim = lottie.loadAnimation({{
        container: document.getElementById('lottie-anim'),
        renderer: 'svg',
        loop: true,
        autoplay: true,
        animationData: {animacion_js}
      }});
      _anim.setSpeed({velocidad});
    </script>
    """
    components.html(html, height=460, scrolling=False)


def render_chat_history():
    for turno in st.session_state.history:
        with st.chat_message(turno["role"]):
            st.write(turno["content"])


def _generar_y_guardar_audio(respuesta: str):
    """Genera el audio TTS de la respuesta y lo deja listo en
    session_state para reproducirse (con autoplay) en el siguiente
    render -- se usa SIEMPRE, sin importar si el turno vino de voz o de
    texto escrito, para que el asistente responda con su propia voz
    en cualquier caso."""
    orquestador = st.session_state.orchestrator
    try:
        st.session_state.estado_actual = EstadoAsistente.HABLANDO
        st.session_state.detalle_estado = "Generando audio de respuesta..."
        tts = TextToSpeech()
        audio_path = os.path.join(tempfile.gettempdir(), f"mini_jarvis_reply_{uuid.uuid4().hex}.wav")
        tts.save_to_file(respuesta, audio_path)
        st.session_state.audio_pendiente = audio_path
        st.session_state.estado_actual = EstadoAsistente.INACTIVO
        st.session_state.detalle_estado = ""
    except TTSError as e:
        st.session_state.estado_actual = EstadoAsistente.ERROR
        st.session_state.detalle_estado = str(e)


def procesar_turno_texto(texto_usuario: str):
    """Procesa un turno completo de principio a fin: LLM + memoria +
    generacion de voz de la respuesta. Se usa tanto si el mensaje vino
    de escribir como si vino de hablar por microfono."""
    orquestador = st.session_state.orchestrator
    st.session_state.history.append({"role": "user", "content": texto_usuario})
    try:
        st.session_state.estado_actual = EstadoAsistente.PENSANDO
        st.session_state.detalle_estado = "Consultando al modelo local (Ollama)..."
        respuesta = orquestador.process_text_turn(texto_usuario)
        st.session_state.history.append({"role": "assistant", "content": respuesta})
    except LLMConnectionError as e:
        st.session_state.estado_actual = EstadoAsistente.ERROR
        st.session_state.detalle_estado = str(e)
        return None

    _generar_y_guardar_audio(respuesta)
    return respuesta


def main():
    _init_session()
    orquestador = st.session_state.orchestrator

    with st.sidebar:
        st.subheader("⚙️ Controles")
        if orquestador.check_llm_ready():
            st.success(f"Ollama conectado ({config.OLLAMA_MODEL})")
        else:
            st.error(
                f"No se pudo conectar a Ollama en {config.OLLAMA_HOST}.\n\n"
                f"Ejecuta 'ollama serve' y 'ollama pull {config.OLLAMA_MODEL}'."
            )

        duracion = st.slider("Duracion de grabacion (segundos)", 2, 10, 5)

        st.divider()
        if orquestador.llm.cloud.is_configured():
            st.info("🌐 API en la nube configurada (Gemini) — se usa cuando hay internet")
        else:
            st.caption("🌐 Nube desactivada (no hay GEMINI_API_KEY en .env) — usando solo local")

        if orquestador.last_source:
            etiqueta = "🌐 Nube (Gemini)" if orquestador.last_source == "nube" else "💻 Local (Ollama)"
            st.caption(f"Última respuesta generada por: **{etiqueta}**")

        st.divider()
        if st.button("🗑️ Reiniciar conversacion", use_container_width=True):
            orquestador.reset_conversation()
            st.session_state.history = []
            st.session_state.estado_actual = EstadoAsistente.INACTIVO
            st.session_state.detalle_estado = ""
            st.session_state.audio_pendiente = None
            st.rerun()

        if st.session_state.detalle_estado:
            st.caption(st.session_state.detalle_estado)

    render_hero_avatar()
    st.markdown(
        "<div style='text-align:center;color:#7c88a8;font-size:0.85rem;'>"
        "Asistente de voz local · Whisper (STT) · Ollama (LLM) · pyttsx3 (TTS)</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    tab_chat, tab_exploracion = st.tabs(["💬 Conversacion", "🔬 Exploracion del modelo"])

    with tab_chat:
        # Reproduce el audio pendiente (si el ultimo turno genero uno) y lo limpia
        # para que no se repita en reruns posteriores no relacionados (ej. sidebar).
        if st.session_state.audio_pendiente:
            st.audio(st.session_state.audio_pendiente, format="audio/wav", autoplay=True)
            st.session_state.audio_pendiente = None

        render_chat_history()

        col_a, col_b = st.columns([1, 3])
        with col_a:
            grabar = st.button("🎙️ Hablar", use_container_width=True)
        with col_b:
            texto_input = st.chat_input("...o escribe tu mensaje aqui")

        if grabar:
            try:
                st.session_state.estado_actual = EstadoAsistente.ESCUCHANDO
                st.session_state.detalle_estado = f"Grabando {duracion}s desde el microfono..."
                with st.spinner("Escuchando..."):
                    texto_usuario = orquestador.stt.listen_and_transcribe(duration_seconds=duracion)
                procesar_turno_texto(texto_usuario)
                st.rerun()
            except STTError as e:
                st.session_state.estado_actual = EstadoAsistente.ERROR
                st.session_state.detalle_estado = str(e)
                st.error(f"Error de audio: {e}")

        if texto_input:
            procesar_turno_texto(texto_input)
            st.rerun()

    with tab_exploracion:
        st.markdown(
            "Este panel demuestra en vivo el mecanismo interno del Transformer "
            "(tokenizacion y self-attention) usando un modelo real cargado localmente."
        )
        ejemplo = st.text_input(
            "Frase de ejemplo para analizar", value=f"{config.ASSISTANT_NAME}, ¿qué clima hace hoy en Quito?"
        )
        if st.button("Analizar frase"):
            with st.spinner("Cargando modelo de exploracion (GPT-2 en español)..."):
                explorer = ModelExplorer()
                tokens = explorer.tokenize(ejemplo)
                st.write("**Tokenizacion:**")
                st.code(tokens)

                emb = explorer.get_embeddings(ejemplo)
                st.write(f"**Embeddings:** matriz de forma `{emb.shape}` "
                         f"(un vector de {emb.shape[1]} dimensiones por token)")

                st.write("**Mapa de self-attention** (ultima capa, cabeza 0):")
                img_path = os.path.join(tempfile.gettempdir(), "mini_jarvis_attention.png")
                explorer.plot_attention(ejemplo, layer=-1, head=0, save_path=img_path)
                st.image(img_path)


if __name__ == "__main__":
    main()
