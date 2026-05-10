import yaml
from pathlib import Path

def load_config():
    """Lee config.yaml desde la raíz del proyecto y lo devuelve como dict."""
    raiz_proyecto = Path(__file__).resolve().parent.parent
    config_path=raiz_proyecto / "config" / "config.yaml"
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

# Mapeo de claves internas a nombres para mostrar en UI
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
    """Devuelve el nombre legible de una categoría. Si no está en el mapeo, formatea la clave como título."""
    if raw_name in NOMBRES_CATEGORIAS:
        return NOMBRES_CATEGORIAS[raw_name]
    return raw_name.replace("_", " ").title()

def extraer_categorias(fila, tipo="OUT") -> dict:
    """
    Extrae los valores de las columnas M3_CAT_*_<tipo> de una fila del ABT.

    Acepta tanto un pandas Series como un dict plano.
    Devuelve { nombre_legible: importe } descartando las categorías a cero.
    """
    if hasattr(fila, "to_dict"):
        fila_dict = fila.to_dict()
    else:
        fila_dict = fila
        
    sufijo = f"_{tipo}"
    
    valores_cat = {}
    for k, v in fila_dict.items():
        if k.startswith("M3_CAT_") and k.endswith(sufijo) and float(v) > 0:
            raw_name = k.replace("M3_CAT_", "").replace(sufijo, "")
            nice_name = get_nice_category_name(raw_name)
            valores_cat[nice_name] = float(v)
            
    return valores_cat
