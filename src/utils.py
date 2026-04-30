import pandas as pd
import yaml
from pathlib import Path

def load_config():
    """Carga la configuración centralizada para tener las rutas"""
    raiz_proyecto = Path(__file__).resolve().parent.parent
    config_path=raiz_proyecto / "config" / "config.yaml"
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

# Diccionario de nombres legibles para las categorías
NOMBRES_CATEGORIAS = {
    "CONSUMO_BASICO": "Consumo Básico",
    "INGRESOS_FIJOS": "Ingresos Fijos",
    "INGRESOS_VARIABLES": "Ingresos Variables",
    "MOVIMIENTOS_MONETARIOS": "Mov. Monetarios",
    "NEGOCIO": "Negocio",
    "NO_CATEGORIZADO": "No Categorizado",
    "OCIO": "Ocio",
    "RESTO": "Resto",
    "SUMINISTROS": "Suministros",
    "TRANSPORTE": "Transporte",
    "VIVIENDA_FINANZAS": "Vivienda/Finanzas",
}

def get_nice_category_name(raw_name: str) -> str:
    """Devuelve un nombre bonito si existe en el diccionario, si no, hace un título básico."""
    if raw_name in NOMBRES_CATEGORIAS:
        return NOMBRES_CATEGORIAS[raw_name]
    return raw_name.replace("_", " ").title()

def extraer_categorias(fila, tipo="OUT") -> dict:
    """
    Extrae las categorías de M3 de una fila (puede ser un pandas Series o dict).
    tipo: 'OUT' para gastos, 'IN' para ingresos.
    Retorna un diccionario { "Nombre Bonito": valor } solo para valores > 0.
    """
    if hasattr(fila, "to_dict"):
        fila_dict = fila.to_dict()
    else:
        fila_dict = fila
        
    sufijo = f"_{tipo}"
    
    valores_cat = {}
    for k, v in fila_dict.items():
        if k.startswith("CAT_") and k.endswith(sufijo) and float(v) > 0:
            raw_name = k.replace("CAT_", "").replace(sufijo, "")
            nice_name = get_nice_category_name(raw_name)
            valores_cat[nice_name] = float(v)
            
    return valores_cat

def obtener_historial_cliente(df: pd.DataFrame, cliente_id: str, n_meses: int = 6) -> pd.DataFrame:
    """Devuelve los últimos n_meses registros del cliente ordenados por tiempo."""
    client_data = df[df["CLIENTE_ID"].astype(str) == str(cliente_id)].copy()
    if client_data.empty:
        raise ValueError(f"El cliente {cliente_id} no existe en el dataset.")

    if 'ANIO' in client_data.columns and 'MES' in client_data.columns:
        client_data = client_data.sort_values(['ANIO', 'MES']).reset_index(drop=True)
    elif 'MES' in client_data.columns:
        client_data = client_data.sort_values(['MES']).reset_index(drop=True)

    return client_data.tail(n_meses).reset_index(drop=True)
