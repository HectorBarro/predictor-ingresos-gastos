import streamlit as st
import requests

# Configuración visual de ABANCA
st.set_page_config(page_title="Asesor ABANCA", page_icon="🏦")

st.markdown("""
    <style>
    /* Tipografía general limpia y moderna */
    html, body, [class*="css"] {
        font-family: 'Open Sans', 'Segoe UI', Tahoma, sans-serif;
    }

    /* Fondo general de la aplicación */
    .stApp {
        background-color: #FFFFFF;
    }
    
    /* 1. BARRA LATERAL (Sidebar) */
    /* Usamos el azul característico del banco */
    [data-testid="stSidebar"] {
        background-color: #004F9E; 
        border-right: 1px solid #e0e0e0;
    }
    
    /* Forzamos que TODOS los textos e iconos en el sidebar sean blancos por accesibilidad */
    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }
    
    /* Excepción: El texto dentro de las cajas de input debe ser oscuro para que se lea */
    [data-testid="stSidebar"] input {
        color: #333333 !important;
        background-color: #FFFFFF !important;
        border-radius: 8px;
        border: 1px solid #cccccc;
    }

    /* 2. TÍTULO PRINCIPAL */
    .main-title {
        color: #004F9E;
        font-size: 36px;
        font-weight: bold;
        text-align: center;
        margin-bottom: 25px;
    }

    /* 3. BURBUJAS DE CHAT */
    /* Mensaje del AI (Asesor) */
    .stChatMessage[data-testid="stChatMessage"]:nth-child(odd) {
        background-color: #F4F7F9; /* Gris muy claro/azulado */
        border-radius: 10px;
        border-left: 5px solid #004F9E; /* Acento corporativo */
    }

    /* Mensaje del Usuario */
    .stChatMessage[data-testid="stChatMessage"]:nth-child(even) {
        background-color: #FFFFFF;
        border-radius: 10px;
        border: 1px solid #E5E7EB;
    }

    /* 4. CONTENEDOR DEL INPUT DE CHAT */
    /* Suavizamos los bordes para un look más de app nativa */
    .stChatInputContainer textarea {
        border-radius: 20px !important;
        border: 1px solid #004F9E !important;
    }
    
    /* Ocultar el branding por defecto de Streamlit (opcional pero recomendado en prod) */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

st.title("🏦 Asesor financiero de ABANCA")

# Sidebar para configuración del usuario
with st.sidebar:
    st.header("Configuración")
    user_id = st.text_input("ID de Usuario", value="12345")
    st.info("Este asesor utiliza predicciones de IA para ayudarte con tu salud financiera.")

# Inicializar historial de chat si no existe
if "messages" not in st.session_state:
    st.session_state.messages = []

# Mostrar mensajes previos
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Entrada del usuario
if prompt := st.chat_input("¿En qué puedo ayudarte hoy?"):
    # Añadir mensaje del usuario al chat
    st.session_state.messages.append({"role": "human", "content": prompt})
    with st.chat_message("human"):
        st.markdown(prompt)

    # Llamada a la API (FastAPI)
    with st.chat_message("ai"):
        with st.spinner("Consultando a los modelos financieros..."):
            try:
                # El host debe ser 'localhost' si pruebas desde fuera de Docker 
                # o el nombre del servicio si es interno.
                payload = {"user_id": user_id, "query": prompt}
                response = requests.post("http://localhost:8000/preguntar", json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    respuesta_final = data["respuesta_asesor"]
                    st.markdown(respuesta_final)
                    st.session_state.messages.append({"role": "ai", "content": respuesta_final})
                else:
                    st.error(f"Error en la API: {response.status_code}")
            except Exception as e:
                st.error(f"No se pudo conectar con el servidor: {e}")