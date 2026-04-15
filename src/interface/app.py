import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests

# URL base de la API (ajustar si cambia el puerto o host)
API_URL = "http://localhost:8000"

# Configuración de página
st.set_page_config(page_title="Asesor ABANCA", page_icon="images/favicon.ico", layout="wide")

# --- ESTILOS CSS ---
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    
    /* Contenedor de gráficos */
    .plot-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
    }

    /* Estilo del Header */
    .header-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 0px;
    }
    
    h1, h2, h3 { color: #004F9E !important; }

    /* ---- Chat: usuario a la derecha, asistente a la izquierda ---- */
    /* Mensajes del usuario */
    .stChatMessage[data-testid="stChatMessage"]:has(.stChatMessageAvatarUser) {
        flex-direction: row-reverse;
        text-align: right;
    }
    .stChatMessage[data-testid="stChatMessage"]:has(.stChatMessageAvatarUser) .stMarkdown {
        display: flex;
        justify-content: flex-end;
    }

    /* Mensajes del asistente */
    .stChatMessage[data-testid="stChatMessage"]:has(.stChatMessageAvatarAssistant) {
        flex-direction: row;
        text-align: left;
    }
    </style>
    """, unsafe_allow_html=True)

# CABECERA (Header con Selector de ID) 
col_logo, col_title, col_user = st.columns([1, 2, 1])

with col_logo:
    st.image("images/logo.svg", width=200)

with col_title:
    st.markdown("<h3 style='text-align: center; margin:0;'>Asesor financiero de ABANCA</h3>", unsafe_allow_html=True)

with col_user:
    # Selector interactivo de ID de usuario
    lista_usuarios = ["12345 - Juan García", "67890 - Ana López", "11223 - Carlos Ruiz"] # Camibiar por los ids reales
    usuario_seleccionado = st.selectbox("Seleccionar Usuario", options=lista_usuarios, label_visibility="collapsed")

st.divider()

# SECCIÓN DE DASHBOARD (2 Gráficos)
c1, c2 = st.columns(2)

with c1:
    st.markdown("### Tendencia de Ahorro con Predicción IA")
    # Mock Data para el gráfico de líneas COMPLETAR CON DATOS REALES
    meses = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    ahorro_real = [2, 5, 10, 12] # Datos hasta Abril
    ahorro_pred = [12, 15, 18]   # Predicción Mayo-Junio
    
    fig_lineas = go.Figure()
    # Línea Real
    fig_lineas.add_trace(go.Scatter(x=meses[:4], y=ahorro_real, name='Ahorro Actual',
                                    line=dict(color='#004F9E', width=4)))
    # Línea de Predicción (Punteada)
    fig_lineas.add_trace(go.Scatter(x=meses[3:], y=ahorro_pred, name='Predicción IA',
                                    line=dict(color='#004F9E', width=2, dash='dot')))
    
    fig_lineas.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor='white')
    st.plotly_chart(fig_lineas, use_container_width=True)

with c2:
    st.markdown("### Distribución de Gastos (Mes Activo)")
    # Mock Data para el gráfico de donut COMPLETAR CON DATOS REALES
    df_donut = pd.DataFrame({
        "Categoría": ["Vivienda", "Alimentación", "Ocio", "Transporte", "Otros"],
        "Valor": [30, 25, 15, 10, 20]
    })
    
    fig_donut = px.pie(df_donut, values='Valor', names='Categoría', hole=.5,
                        color_discrete_sequence=['#004F9E', '#ED7D31', '#70AD47', '#7030A0', '#A5A5A5'])
    
    fig_donut.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_donut, use_container_width=True)

st.divider()

# SECCIÓN DE CHAT
if "messages" not in st.session_state:
    st.session_state.messages = []

# Mostrar historial
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input de usuario
if prompt := st.chat_input("¿En qué puedo ayudarte hoy?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # Extraer el ID numérico del usuario seleccionado (ej: "12345 - Juan García" -> "12345")
        user_id = usuario_seleccionado.split(" - ")[0].strip()

        # Placeholder para mostrar "Pensando..." mientras se espera la respuesta
        placeholder = st.empty()
        placeholder.markdown("_Pensando..._")

        try:
            response = requests.post(
                f"{API_URL}/preguntar",
                json={"user_id": user_id, "query": prompt},
                timeout=None,
            )
            response.raise_for_status()
            datos = response.json()
            respuesta = datos.get("respuesta_asesor", "No se recibió respuesta del asesor.")
        except requests.exceptions.ConnectionError:
            respuesta = "No se pudo conectar con la API. Asegúrate de que el servidor esté corriendo (`uvicorn src.api.main:app`)."
        except requests.exceptions.HTTPError as e:
            respuesta = f"Error en la API ({e.response.status_code}): {e.response.text}"
        except Exception as e:
            respuesta = f"Error inesperado: {str(e)}"

        # Reemplazar "Pensando..." con la respuesta real
        placeholder.markdown(respuesta)
        st.session_state.messages.append({"role": "assistant", "content": respuesta})