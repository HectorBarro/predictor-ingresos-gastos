import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
from pathlib import Path
from src.utils import load_config, extraer_categorias, obtener_historial_cliente
from src.advisor_engine import get_lstm_predictions

# URL base de la API (ajustar si cambia el puerto o host)
API_URL = "http://localhost:8000"

# Ruta al dataset de inferencia (todos los clientes, ventana [Oct,Nov,Dic])
# Se lee desde config.yaml para que cualquier cambio de ruta se propague solo
config = load_config()
ROOT = Path(__file__).resolve().parent.parent.parent
ABT_PATH = ROOT / config['paths']['processed_data'] / config['paths']['files']['final']

# Configuración de página (debe ser el primer comando de st)
st.set_page_config(page_title="Asesor ABANCA", page_icon="images/favicon.ico", layout="wide")

@st.cache_data
def cargar_dataset() -> pd.DataFrame:
    """Carga y cachea el dataset procesado."""
    df = pd.read_csv(ABT_PATH)
    if 'ANIO' in df.columns and 'MES' in df.columns:
        df = df.sort_values(['CLIENTE_ID', 'ANIO', 'MES']).reset_index(drop=True)
    elif 'MES' in df.columns:
        df = df.sort_values(['CLIENTE_ID', 'MES']).reset_index(drop=True)
    return df


df_abt = cargar_dataset()

# Estilos CSS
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
    
    # Limpiar historial de chat si cambia el usuario seleccionado
    if st.session_state.get("current_user") != usuario_seleccionado:
        st.session_state.current_user = usuario_seleccionado
        st.session_state.messages = []

st.divider()

# Datos del usuario seleccionado
historial_cliente = obtener_historial_cliente(df_abt, usuario_seleccionado, n_meses=6)
fila = historial_cliente.iloc[-1]

# DASHBOARD
c1, c2 = st.columns(2)

with c1:
    st.markdown("### Tendencia de Balance Neto")

    balances = historial_cliente["BALANCE_NETO"].astype(float).tolist() if "BALANCE_NETO" in historial_cliente.columns else []
    if "ANIO" in historial_cliente.columns and "MES" in historial_cliente.columns:
        meses_hist = [f"A{int(a)}-M{int(m)}" for a, m in zip(historial_cliente["ANIO"], historial_cliente["MES"])]
    else:
        meses_hist = [f"Mes {i+1}" for i in range(len(historial_cliente))]

    data_pred = {}
    try:
        data_pred = get_lstm_predictions(usuario_seleccionado)
        balance_pred = data_pred["ingresos_proyectado"] - data_pred["gastos_proyectado"]
        balances_totales = balances + [balance_pred]
        meses_totales = meses_hist + ["Próximo Mes"]
    except Exception as e:
        balances_totales = balances
        meses_totales = meses_hist

    fig_lineas = go.Figure()
    
    if balances:
        # Trazo histórico (últimos 6 meses)
        fig_lineas.add_trace(go.Scatter(
            x=meses_hist,
            y=balances,
            name="Histórico",
            mode="lines",
            line=dict(color="#004F9E", width=4)
        ))
        
        # Trazo histórico (solo puntos visibles en gráfico, no en leyenda)
        fig_lineas.add_trace(go.Scatter(
            x=meses_hist,
            y=balances,
            showlegend=False,
            mode="markers",
            marker=dict(color="#004F9E", size=8),
            hoverinfo="skip"
        ))
        
        # Trazo predictivo conectando el último punto histórico con la predicción
        if len(balances_totales) > len(balances):
            fig_lineas.add_trace(go.Scatter(
                x=[meses_hist[-1], meses_totales[-1]],
                y=[balances[-1], balances_totales[-1]],
                name="Proyección",
                mode="lines",
                line=dict(color="#004F9E", width=4, dash='dash')
            ))
            
            # Puntos predictivos visibles en gráfico, no en leyenda
            fig_lineas.add_trace(go.Scatter(
                x=[meses_hist[-1], meses_totales[-1]],
                y=[balances[-1], balances_totales[-1]],
                showlegend=False,
                mode="markers",
                marker=dict(color="#004F9E", size=8),
                hoverinfo="skip"
            ))
    else:
        st.info("No se han encontrado columnas de balance neto para construir el histórico.")

    fig_lineas.update_layout(
        height=350,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="white",
        yaxis_title="€",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, itemwidth=70)
    )
    st.plotly_chart(fig_lineas, use_container_width=True)

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    with metric_col1:
        st.metric("Ingresos predichos", f"{data_pred.get('ingresos_proyectado', 0):.2f} €")
    with metric_col2:
        st.metric("Gastos predichos", f"{data_pred.get('gastos_proyectado', 0):.2f} €")
    with metric_col3:
        st.metric("Balance predicho", f"{(data_pred.get('ingresos_proyectado', 0) - data_pred.get('gastos_proyectado', 0)):.2f} €")



with c2:
    st.markdown("### Gastos por categorías del último mes disponible")

    # Extraer categorías de gastos del último mes disponible usando la función compartida
    valores_cat = extraer_categorias(fila, tipo="OUT")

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
        st.info("Sin datos de gastos categorizados para este cliente en el último mes disponible.")

st.divider()

# Chat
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
            data = datos.get("predicciones", None)
            
        except requests.exceptions.ConnectionError:
            respuesta = ("No se pudo conectar con la API. "
                            "Asegúrate de que el servidor esté corriendo (`uvicorn src.api.main:app`).")
        except requests.exceptions.HTTPError as e:
            respuesta = f"Error en la API ({e.response.status_code}): {e.response.text}"
        except Exception as e:
            respuesta = f"Error inesperado: {str(e)}"

        placeholder.markdown(respuesta)
        if data and isinstance(data, dict):
            with st.expander("📊 Ver predicciones del modelo"):
                col_ing, col_gas, col_bal = st.columns(3)
                ingresos = data.get("ingresos_proyectado", 0)
                gastos = data.get("gastos_proyectado", 0)
                balance = data.get("balance_proyectado", ingresos - gastos)
                
                col_ing.metric("Ingresos Proyectados", f"{ingresos:.2f} €")
                col_gas.metric("Gastos Proyectados", f"{gastos:.2f} €")
                col_bal.metric("Balance Neto", f"{balance:.2f} €")
                st.caption(f"Ingresos: {data.get('detalles_ingresos', '')}")
                st.caption(f"Gastos: {data.get('detalles_gastos', '')}")
                
        st.session_state.messages.append({
            "role": "assistant", 
            "content": respuesta,
            "data": data
        })