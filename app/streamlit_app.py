"""
Interfaz web del asistente RAG para pacientes oncológicos.

Esta app expone el sistema RAG del paquete cancer_rag con login de usuarios
e historial persistente. Al paciente solo se le muestra la respuesta del modo
RAG (los otros modos siguen disponibles en main.py para evaluación).
Si sentiment detecta riesgo emocional, en vez de la respuesta normal se
muestra el mensaje de apoyo destacado.

La apariencia se controla con el theming de Streamlit en config.toml. Solo
hay un pequeño bloque CSS en apply_color_tweaks() para el texto de st.info
y el color de los avatares, que no se pueden cambiar desde config.toml.

Para arrancar la app desde la raíz del proyecto:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

# Añado src/ al path para poder importar el paquete cancer_rag desde aquí.
# (la app vive en app/ y los módulos del sistema en src/cancer_rag/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings, ChatHuggingFace

from cancer_rag.config import HF_TOKEN, EMBEDDING_MODEL, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, SERVICE_UNAVAILABLE_MESSAGE
from cancer_rag.rag_core import answer_with_rag
from cancer_rag.sentiment import EMOTIONAL_SUPPORT_MESSAGE
from cancer_rag.logging_utils import log_conversation

import auth


# Configuración inicial de la página -----------------------------------------

st.set_page_config(
    page_title="Asistente Oncológico",                                               # Título que aparece en la pestaña del navegador
    page_icon=str(Path(__file__).resolve().parent / "assets" / "favicon.png"),       # Icono de la pestaña
    layout="centered",                                                               # "centered" = columna estrecha (mejor para leer); "wide" usaría todo el ancho
    initial_sidebar_state="expanded",                                                # La sidebar arranca abierta
)

# Crea las tablas de SQLite si todavía no existen.
auth.init_db()


# Pequeño ajuste visual -----------------------------------------

def apply_color_tweaks():
    """
    Ajusta con CSS los colores que no se pueden cambiar desde config.toml:
    el texto de los st.info y el fondo de los avatares del chat.

    - data-testid: etiqueta interna que Streamlit pone a cada componente.
      Se usa para seleccionarlos porque no cambia entre versiones (las
      clases CSS de Streamlit se generan con nombres aleatorios).
    - !important: obliga a que este color gane sobre el que pone
      Streamlit por defecto.
    """
    st.markdown("""
    <style>
        /* Texto de los st.info (mensaje de bienvenida): verde-azulado oscuro */
        div[data-testid="stAlertContentInfo"] p { color: #16302E !important; }

        /* Avatar del usuario (paciente): coral, el mismo color que la burbuja del paciente en el logo. */
        div[data-testid="stChatMessageAvatarUser"] {
            background-color: #F2637D !important;
            color: #FFFFFF !important;
        }

        /* Avatar del asistente: teal, el color principal de la app y del fondo del logo. */
        div[data-testid="stChatMessageAvatarAssistant"] {
            background-color: #0E7C86 !important;
            color: #FFFFFF !important;
        }
    </style>
    """, unsafe_allow_html=True)  # unsafe_allow_html=True permite meter HTML/CSS en st.markdown


# Se llama aquí (fuera de funciones) porque Streamlit reejecuta el script en cada interacción y el CSS hay que volver a inyectarlo cada vez.
apply_color_tweaks()

st.logo(str(Path(__file__).resolve().parent / "assets" / "logo.png"), size="large")

# Carga de modelos (con caché) -----------------------------------------

# @st.cache_resource hace que Streamlit guarde el resultado en memoria.
# Si no, el LLM se cargaría desde cero en cada interacción y tardaría varios segundos cada vez.
# show_spinner=False quita el mensaje genérico de Streamlit
@st.cache_resource(show_spinner=False)
def load_models():
    """Inicializa el LLM y los embeddings. Se ejecuta una sola vez gracias al caché."""
    llm = HuggingFaceEndpoint(
        repo_id=LLM_MODEL,
        provider="featherless-ai",
        temperature=LLM_TEMPERATURE,
        max_new_tokens=LLM_MAX_TOKENS,
        huggingfacehub_api_token=HF_TOKEN,
    )
    chat_model = ChatHuggingFace(llm=llm, temperature=LLM_TEMPERATURE)

    embeddings = HuggingFaceEndpointEmbeddings(
        repo_id=EMBEDDING_MODEL,
        huggingfacehub_api_token=HF_TOKEN,
    )
    return chat_model, embeddings


# Estado de la sesión -----------------------------------------

# Streamlit reejecuta el script en cada interacción, así que las variables
# normales se "pierden". Lo que tiene que sobrevivir se guarda en session_state.
if "user" not in st.session_state:
    st.session_state.user = None  # Datos del usuario logueado, o None si no hay nadie
if "messages" not in st.session_state:
    st.session_state.messages = []  # Lista de mensajes de la conversación actual


# Pantalla de login / registro -----------------------------------------

def render_auth_screen():
    """Pantalla cuando no hay usuario logueado. Dos pestañas: login y registro."""
    # Dos columnas: la primera (estrecha) para el logo, la segunda para el título.
    # [1, 5] = la segunda columna es 5 veces más ancha que la primera.
    # vertical_alignment="center" centra verticalmente el logo con el título.
    col_logo, col_title = st.columns([1, 5], vertical_alignment="center")
    with col_logo:
        st.image(str(Path(__file__).resolve().parent / "assets" / "logo.png"), width=90)
    with col_title:
        st.title("Asistente Oncológico")
    st.caption("Información médica de confianza, basada en guías clínicas oficiales.")
    st.divider()

    # st.tabs crea pestañas. 
    tab_login, tab_register = st.tabs(["Iniciar sesión", "Crear cuenta"])

    # Pestaña de login ------
    with tab_login:
        st.subheader("Accede a tu cuenta")
        # Usuario/Contraseña lo que aparece encima de la caja
        # key= identificador único del widget (necesario porque hay otros text_inputs con misma etiqueta en la pestaña de registro).
        # placeholder= texto gris que se ve cuando está vacío.
        username = st.text_input("Usuario", key="login_username", placeholder="tu_usuario")
        # type="password" oculta los caracteres con puntos.
        password = st.text_input("Contraseña", type="password", key="login_password", placeholder="••••••••")

        # st.button devuelve True solo en la reejecución en la que se pulsa.
        # use_container_width=True para que el botón ocupe todo el ancho.
        if st.button("Entrar", key="login_btn", type="primary", use_container_width=True):
            if not username or not password:
                st.warning("Introduce tu usuario y contraseña.")
            else:
                user = auth.login_user(username, password) # devuelve el diccionario del usuario o None
                if user:
                    st.session_state.user = user
                    history = auth.load_history(user["id"])

                    # Copia el historial de la base de datos a session_state para mostrarlo luego en el chat.
                    # En SQLite cada fila tiene pregunta y respuesta juntas; aquí se separan en dos mensajes para que cada uno se muestre como una burbuja distinta.
                    st.session_state.messages = []
                    for h in history:
                        # La pregunta siempre es del usuario.
                        st.session_state.messages.append({"role": "user", "content": h["question"]})
                        # La respuesta usa el rol guardado: "assistant" si fue una respuesta normal o "emotional_support" si fue de apoyo.
                        st.session_state.messages.append({"role": h["role"], "content": h["answer"]})
                    # st.rerun fuerza a Streamlit a reejecutar el script ya: así la pantalla pasa de login a chat al instante.
                    st.rerun()
                else:
                    # Mismo mensaje para "usuario no existe" y "contraseña incorrecta" para no dar pistas de qué usernames existen.
                    st.error("Usuario o contraseña incorrectos.")

    # Pestaña de registro ------
    with tab_register:
        st.subheader("Crea tu cuenta")
        new_name = st.text_input("Nombre", key="reg_name", placeholder="María")
        new_username = st.text_input("Usuario", key="reg_username", placeholder="entre 3 y 20 caracteres")
        new_email = st.text_input("Correo electrónico", key="reg_email", placeholder="maria@ejemplo.com")
        new_password = st.text_input("Contraseña", type="password", key="reg_password", placeholder="mínimo 8 caracteres")

        if st.button("Crear cuenta", key="reg_btn", type="primary", use_container_width=True):
            # all() es True solo si todos los elementos son verdaderos.
            # Una cadena vacía cuenta como falsa, así que esto detecta campos vacíos.
            if not all([new_name, new_username, new_email, new_password]):
                st.warning("Por favor, rellena todos los campos.")
            else:
                # register_user devuelve (éxito, mensaje).
                success, message = auth.register_user(
                    new_username, new_email, new_name, new_password
                )
                if success:
                    st.success(message)
                else:
                    st.error(message)


# Pantalla principal del chat -----------------------------------------

def render_chat_screen():
    """Pantalla cuando ya hay un usuario logueado."""
    user = st.session_state.user

    # Sidebar ------
    # Todo lo que vaya dentro de "with st.sidebar:" aparece en la barra lateral.
    with st.sidebar:
        # .split()[0] Divide nombre y apellido y coge solo el nombre
        st.header(f"Hola, {user['name'].split()[0]}")
        st.caption(f"Conectado como **{user['username']}**")

        st.divider() # linea horizontal
        st.subheader("Acciones")

        if st.button("Borrar historial", use_container_width=True):
            auth.clear_history(user["id"]) # borrar de la bd
            st.session_state.messages = [] #vaciar lista en memoria
            st.rerun() #reejecutar para que desaparezca de la pantalla al momento

        if st.button("Cerrar sesión", use_container_width=True):
            # Pongo user a None y vacío messages. En la próxima reejecución, como user es None, se muestra la pantalla de login otra vez.
            st.session_state.user = None
            st.session_state.messages = []
            st.rerun()

        st.divider()
        # Aviso siempre visible en la sidebar.
        st.caption(
            "Este asistente proporciona información orientativa basada en guías "
            "clínicas oficiales. No sustituye la consulta con tu médico u oncólogo "
            "de referencia."
        )

    # Cabecera ------
    st.title("Asistente Oncológico")
    st.caption(f"Hola, {user['name'].split()[0]}. Estoy aquí para resolver tus dudas.")
    st.divider()

    # Cargar modelos (puede tardar la primera vez) ------
    try:
        with st.spinner("Preparando el asistente..."):
            chat_model, embeddings = load_models()
    except Exception as e:
        print(f"[ERROR] {e!r}")  # el detalle técnico va a la terminal, no al paciente
        st.error(SERVICE_UNAVAILABLE_MESSAGE)
        # st.stop corta la ejecución aquí. Sin esto la app seguiría con chat_model=None y daría un error más adelante.
        st.stop()

    # Mostrar el historial ------
    if not st.session_state.messages:
        st.info(
            "**¿En qué puedo ayudarte hoy?** Puedes preguntarme sobre síntomas, "
            "tratamientos, efectos secundarios o cuidados relacionados con melanoma, "
            "cáncer de mama, cáncer colorrectal u oncología general.",
            icon="💬"
        )
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                with st.chat_message("user"): #crea una burbuja de chat con el avatar de usuario (el coral).
                    st.write(msg["content"])  #escribe el texto del mensaje.
            elif msg["role"] == "assistant": #Igual, pero con el avatar del asistente (el teal).
                with st.chat_message("assistant"):
                    st.write(msg["content"])
            elif msg["role"] == "emotional_support":
                # El mensaje de apoyo emocional no va en burbuja, va en una caja st.warning (ámbar), para que se distinga de las respuestas médicas normales.
                st.warning(msg["content"], icon="💛")

    # Caja para la nueva pregunta ------
    # st.chat_input se queda pegada en la parte de abajo.
    # Devuelve el texto al pulsar Enter, o None si todavía no han escrito.
    question = st.chat_input("Escribe tu pregunta aquí...")

    if question:
        # Pinto la pregunta del usuario en pantalla al momento, sin esperar a que el modelo responda.
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        # answer_with_rag ya se encarga internamente de la detección de riesgo emocional y devuelve EMOTIONAL_SUPPORT_MESSAGE si la detecta.
        with st.spinner("Buscando información en las guías clínicas..."):
            try:
                rag_answer, retrieved_docs = answer_with_rag(question, chat_model, embeddings)
            except Exception as e:
                print(f"[ERROR] {e!r}")
                st.error(SERVICE_UNAVAILABLE_MESSAGE)
                # pop() quita el último elemento de la lista: la pregunta que acabo de añadir.
                st.session_state.messages.pop()
                st.stop()

        # Comparo la respuesta con EMOTIONAL_SUPPORT_MESSAGE para saber si fue una respuesta normal o el mensaje de apoyo.
        if rag_answer == EMOTIONAL_SUPPORT_MESSAGE:
            st.session_state.messages.append({"role": "emotional_support", "content": rag_answer})
            st.warning(rag_answer, icon="💛")
            auth.save_message(user["id"], "emotional_support", question, rag_answer)
        else:
            st.session_state.messages.append({"role": "assistant", "content": rag_answer})
            with st.chat_message("assistant"):
                st.write(rag_answer)
            auth.save_message(user["id"], "assistant", question, rag_answer)

            # Guardo también en el log del sistema (lo mismo que main.py).
            # Paso cadenas vacías para los otros modos porque la app no los usa.
            try:
                log_conversation(question, rag_answer, retrieved_docs, "", "")
            except Exception:
                # Si falla el log no quiero que rompa la app.
                pass


# Punto de entrada -----------------------------------------

def main():
    """Decide qué pantalla mostrar según si hay usuario logueado o no."""
    if st.session_state.user is None:
        render_auth_screen()
    else:
        render_chat_screen()


if __name__ == "__main__":
    main()