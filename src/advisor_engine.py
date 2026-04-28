import json
from pathlib import Path
import pandas as pd
import joblib
from src.llm.chains import classify_request, predict_balance, viability_purchase
from src.utils import load_config

# ---------------------------------------------------------------------------
# Carga perezosa (lazy loading) de modelos y dataset
# Los recursos se cargan la primera vez que se necesitan, no al importar
# el módulo. Así la API arranca instantáneamente y el error es explícito
# si faltan los ficheros.
# ---------------------------------------------------------------------------
_recursos: dict = {}

def _cargar_recursos() -> dict:
    """
    Carga y cachea modelos y dataset en el primer uso.
    Lanza RuntimeError con mensaje claro si algún fichero no existe,
    en lugar de silenciar el error y dejar todo a None.
    """
    if _recursos:
        return _recursos

    config = load_config()
    model_ing_path = Path(config['ml']['model_output_ingresos'])
    model_gas_path = Path(config['ml']['model_output_gastos'])
    abt_path = Path(config['paths']['processed_data']) / config['paths']['files']['featured_futuro']

    if not model_ing_path.exists():
        raise RuntimeError(
            f"Modelo de ingresos no encontrado en '{model_ing_path}'. "
            "Ejecuta primero: python -m src.models.train"
        )
    if not model_gas_path.exists():
        raise RuntimeError(
            f"Modelo de gastos no encontrado en '{model_gas_path}'. "
            "Ejecuta primero: python -m src.models.train"
        )
    if not abt_path.exists():
        raise RuntimeError(
            f"Dataset de predicción no encontrado en '{abt_path}'. "
            "Ejecuta primero: python -m src.pipeline.features"
        )

    _recursos['model_ingresos'] = joblib.load(model_ing_path)
    _recursos['model_gastos']   = joblib.load(model_gas_path)
    _recursos['df_abt']         = pd.read_csv(abt_path)
    return _recursos


def get_xgboost_data(user_id):
    """
    Llama a los modelos XGBoost entrenados para predecir los gastos e ingresos
    del usuario seleccionado basándose en las variables de su última ventana.
    """
    r = _cargar_recursos()
    model_ingresos = r['model_ingresos']
    model_gastos   = r['model_gastos']
    df_abt         = r['df_abt']

    # Validar que el usuario existe en el dataset
    row = df_abt[df_abt["CLIENTE_ID"] == int(user_id)]

    # Predicciones usando feature_names_in_ del modelo (contrato exacto del training)
    # Esto garantiza que las columnas y su orden coinciden con lo que vio el modelo
    ingresos_pred = float(model_ingresos.predict(row[model_ingresos.feature_names_in_])[0])
    gastos_pred   = float(model_gastos.predict(row[model_gastos.feature_names_in_])[0])

    # Generar resumen de categorías del mes actual (M3) para dar contexto al LLM
    row_dict = row.iloc[0].to_dict()
    
    gastos_dict = {k.replace('M3_CAT_', '').replace('_OUT', '').replace('_', ' ').title(): v 
                    for k, v in row_dict.items() if k.startswith('M3_CAT_') and k.endswith('_OUT') and v > 0}
    ingresos_dict = {k.replace('M3_CAT_', '').replace('_IN', '').replace('_', ' ').title(): v 
                    for k, v in row_dict.items() if k.startswith('M3_CAT_') and k.endswith('_IN') and v > 0}

    total_gastos = sum(gastos_dict.values())
    if total_gastos > 0:
        gastos_desc = ", ".join([f"{k} ({v/total_gastos*100:.0f}%)" for k, v in sorted(gastos_dict.items(), key=lambda item: item[1], reverse=True)[:4]])
    else:
        gastos_desc = "Sin gastos categorizados"

    total_ingresos = sum(ingresos_dict.values())
    if total_ingresos > 0:
        ingresos_desc = ", ".join([f"{k} ({v/total_ingresos*100:.0f}%)" for k, v in sorted(ingresos_dict.items(), key=lambda item: item[1], reverse=True)[:3]])
    else:
        ingresos_desc = "Sin ingresos categorizados"

    return {
        "ingresos_proyectado": round(ingresos_pred, 2),
        "resultados_ingresos": ingresos_desc,
        "gastos_proyectado": round(gastos_pred, 2),
        "resultados_gastos": gastos_desc
    }

def process_user_request(user_id, query):
    """Función principal corregida con retornos consistentes."""
    
    # 1. Inicializamos data siempre como un dict vacío
    data = {}
    
    # Clasificar la intención
    raw_classification = classify_request(query)
    
    # Tip para Groq: A veces envuelven el JSON en bloques de código ```json ... ```
    # Intentamos limpiar por si acaso
    raw_classification = raw_classification.replace("```json", "").replace("```", "").strip()
    
    try:
        classification = json.loads(raw_classification)
    except Exception as e:
        # DEVOLVEMOS TUPLA (string, dict)
        return f"Error técnico al procesar la intención: {e}", data

    categoria = classification.get("categoria", "DESCONOCIDO")
    
    if categoria == "DESCONOCIDO":
        # DEVOLVEMOS TUPLA (string, dict)
        return classification.get("explicacion", "Lo siento, no he podido entender tu consulta."), data

    # Obtenemos los datos de XGBoost
    try:
        data = get_xgboost_data(user_id)
    except Exception as e:
        return f"Error al obtener datos financieros: {e}", {}
    
    if categoria == "PREDICCION":
        respuesta = predict_balance(
            pregunta_usuario=query,
            ingresos_proyectado=data["ingresos_proyectado"],
            resultados_ingresos=data["resultados_ingresos"],
            gastos_proyectado=data["gastos_proyectado"],
            resultados_gastos=data["resultados_gastos"]
        )
        return respuesta, data  # Correcto: 2 valores
    
    if categoria == "SIMULACION":
        plazo_raw = classification.get("plazo")
        if plazo_raw is None or str(plazo_raw).lower() == 'null' or plazo_raw == "":
            plazo_final = 1
        else:
            try:
                plazo_final = int(plazo_raw)
            except:
                plazo_final = 1

        respuesta = viability_purchase(
            pregunta_usuario=query,
            monto_compra=classification.get("monto"),
            plazo_meses=plazo_final,
            cuota_mensual=round(float(classification.get("monto", 0)) / plazo_final, 2),
            ingresos_proyectado=data["ingresos_proyectado"],
            resultados_ingresos=data["resultados_ingresos"],
            gastos_proyectado=data["gastos_proyectado"],
            resultados_gastos=data["resultados_gastos"],
            saldo_proyectado=data["ingresos_proyectado"] - data["gastos_proyectado"]
        )
        return respuesta, data  # Correcto: 2 valores

    # Caso por defecto: DEVOLVEMOS TUPLA
    return classification.get("explicacion", "No he podido procesar tu consulta."), data

if __name__ == "__main__":
    # Prueba del sistema completo
    resultado = get_xgboost_data(user_id="49409093")
    # resultado = process_user_request(user_id="49409093", query="Quiero comprar una moto de 300 euros en un plazo de 10 meses")
    print("\nRESPUESTA DEL ASESOR ABANCA:")
    print(resultado)