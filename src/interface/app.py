import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
from pathlib import Path
from src.utils import load_config

# URL base de la API (ajustar si cambia el puerto o host)
API_URL = "http://localhost:8000"

# ── Ruta al dataset de inferencia (todos los clientes, ventana [Oct,Nov,Dic]) ──
# Se lee desde config.yaml para que cualquier cambio de ruta se propague solo
config = load_config()
ROOT = Path(__file__).resolve().parent.parent.parent
ABT_PATH = ROOT / config['paths']['processed_data'] / config['paths']['files']['featured_futuro']

# Configuración de página (debe ser el primer comando de st)
st.set_page_config(page_title="Asesor ABANCA", page_icon="images/favicon.ico", layout="wide")

@st.cache_data
def cargar_dataset() -> pd.DataFrame:
    """Carga y cachea el dataset procesado."""
    return pd.read_csv(ABT_PATH)


df_abt = cargar_dataset()

# --- ESTILOS CSS ---
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }

    .plot-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
    }

    .header-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 0px;
    }

    h1, h2, h3 { color: #004F9E !important; }

    .stChatMessage[data-testid="stChatMessage"]:has(.stChatMessageAvatarUser) {
        flex-direction: row-reverse;
        text-align: right;
    }
    .stChatMessage[data-testid="stChatMessage"]:has(.stChatMessageAvatarUser) .stMarkdown {
        display: flex;
        justify-content: flex-end;
    }

    .stChatMessage[data-testid="stChatMessage"]:has(.stChatMessageAvatarAssistant) {
        flex-direction: row;
        text-align: left;
    }
    </style>
    """, unsafe_allow_html=True)

# CABECERA
col_logo, col_title, col_user = st.columns([1, 2, 1])

with col_logo:
    st.image("images/logo.svg", width=200)

with col_title:
    st.markdown("<h3 style='text-align: center; margin:0;'>Asesor financiero de ABANCA</h3>",
                unsafe_allow_html=True)

with col_user:
    # Selector con los IDs reales del dataset procesado
    lista_ids = sorted(df_abt["CLIENTE_ID"].astype(int).unique().tolist())
    lista_usuarios = [str(uid) for uid in lista_ids]
    usuario_seleccionado = st.selectbox(
        "Seleccionar Usuario",
        options=lista_usuarios,
        label_visibility="collapsed",
    )

st.divider()

# Datos del usuario seleccionado
fila = df_abt[df_abt["CLIENTE_ID"].astype(str) == str(usuario_seleccionado)].iloc[0]

# DASHBOARD
c1, c2 = st.columns(2)

with c1:
    st.markdown("### Tendencia de Balance Neto (3 meses históricos)")

    balances = [
        float(fila["M1_BALANCE_NETO"]),
        float(fila["M2_BALANCE_NETO"]),
        float(fila["M3_BALANCE_NETO"]),
    ]
    meses_hist = ["Mes -2", "Mes -1", "Mes actual"]

    fig_lineas = go.Figure()
    fig_lineas.add_trace(go.Scatter(
        x=meses_hist,
        y=balances,
        name="Balance Neto",
        mode="lines+markers",
        line=dict(color="#004F9E", width=4),
        marker=dict(size=8),
    ))
    fig_lineas.update_layout(
        height=350,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="white",
        yaxis_title="€",
    )
    st.plotly_chart(fig_lineas, use_container_width=True)

with c2:
    st.markdown("### Distribución de Gastos (Mes actual - M3)")

    # Columnas de categorías de gasto del mes más reciente (M3)
    cat_cols = {
        "Consumo Básico":     "M3_CAT_CONSUMO_BASICO_OUT",
        "Ingresos Fijos":     "M3_CAT_INGRESOS_FIJOS_OUT",
        "Ingresos Variables": "M3_CAT_INGRESOS_VARIABLES_OUT",
        "Mov. Monetarios":    "M3_CAT_MOVIMIENTOS_MONETARIOS_OUT",
        "Negocio":            "M3_CAT_NEGOCIO_OUT",
        "No Categorizado":    "M3_CAT_NO_CATEGORIZADO_OUT",
        "Ocio":               "M3_CAT_OCIO_OUT",
        "Resto":              "M3_CAT_RESTO_OUT",
        "Suministros":        "M3_CAT_SUMINISTROS_OUT",
        "Transporte":         "M3_CAT_TRANSPORTE_OUT",
        "Vivienda/Finanzas":  "M3_CAT_VIVIENDA_FINANZAS_OUT",
    }

    valores_cat = {
        nombre: float(fila[col])
        for nombre, col in cat_cols.items()
        if col in fila.index and float(fila[col]) > 0
    }

    if valores_cat:
        df_donut = pd.DataFrame({
            "Categoría": list(valores_cat.keys()),
            "Valor": list(valores_cat.values()),
        })
        fig_donut = px.pie(
            df_donut,
            values="Valor",
            names="Categoría",
            hole=0.5,
            color_discrete_sequence=[
                "#004F9E", "#ED7D31", "#70AD47", "#7030A0",
                "#A5A5A5", "#FFC000", "#FF0000", "#00B0F0",
                "#92D050", "#FF66CC", "#C00000",
            ],
        )
        fig_donut.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_donut, use_container_width=True)
    else:
        st.info("Sin datos de gastos categorizados para este cliente en M3.")

st.divider()

# SECCIÓN DE CHAT    
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("¿En qué puedo ayudarte hoy?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        user_id = usuario_seleccionado

        placeholder = st.empty()
        placeholder.markdown("_Pensando..._")
        data = {}

        try:
            response = requests.post(
                f"{API_URL}/preguntar",
                json={"user_id": user_id, "query": prompt},
                timeout=None,
            )
            response.raise_for_status()
            datos = response.json()
            respuesta = datos.get("respuesta_asesor", "No se recibió respuesta del asesor.")
            data = datos.get("data", 'No hay datos')
        except requests.exceptions.ConnectionError:
            respuesta = ("No se pudo conectar con la API. "
                            "Asegúrate de que el servidor esté corriendo (`uvicorn src.api.main:app`).")
        except requests.exceptions.HTTPError as e:
            respuesta = f"Error en la API ({e.response.status_code}): {e.response.text}"
        except Exception as e:
            respuesta = f"Error inesperado: {str(e)}"

        placeholder.markdown(respuesta)
        if data:
            with st.expander("Ver datos de contexto del modelo"):
                st.json(data)
                
        st.session_state.messages.append({
            "role": "assistant", 
            "content": respuesta,
            "data": data
        })