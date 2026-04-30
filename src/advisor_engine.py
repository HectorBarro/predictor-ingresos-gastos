import json
from pathlib import Path
import pandas as pd
import joblib
from src.llm.chains import classify_request, predict_balance, viability_purchase
from src.utils import load_config, extraer_categorias

# Cache de modelos: se cargan en la primera petición, no al importar el módulo
_recursos: dict = {}

def _cargar_recursos() -> dict:
    """Carga modelos y dataset la primera vez. Falla con mensaje claro si no existen."""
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
    if row.empty:
        raise ValueError(f"El cliente {user_id} no existe en el dataset de inferencia.")

    # Usamos feature_names_in_ para mantener el mismo orden de columnas que en training
    ingresos_pred = float(model_ingresos.predict(row[model_ingresos.feature_names_in_])[0])
    gastos_pred   = float(model_gastos.predict(row[model_gastos.feature_names_in_])[0])

    # Generar resumen de categorías del mes actual (M3) para dar contexto al LLM
    gastos_dict = extraer_categorias(row.iloc[0], tipo="OUT")
    ingresos_dict = extraer_categorias(row.iloc[0], tipo="IN")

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
    """Recibe un user_id y una consulta, clasifica la intención y devuelve (respuesta, data)."""

    data = {}
    
    # Clasificar la intención
    raw_classification = classify_request(query)
    
    # Groq a veces envuelve el JSON en bloques de código ```json ... ```
    # Intentamos limpiar por si acaso
    raw_classification = raw_classification.replace("```json", "").replace("```", "").strip()
    
    try:
        classification = json.loads(raw_classification)
    except Exception as e:
        return f"Error técnico al procesar la intención: {e}", data

    categoria = classification.get("categoria", "DESCONOCIDO")
    
    if categoria == "DESCONOCIDO":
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
        return respuesta, data 
    
    if categoria == "SIMULACION":
        plazo_raw = classification.get("plazo")
        if plazo_raw is None or str(plazo_raw).lower() == 'null' or plazo_raw == "":
            plazo_final = 1
        else:
            try:
                plazo_final = int(plazo_raw)
            except (ValueError, TypeError):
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
        return respuesta, data  

    return classification.get("explicacion", "No he podido procesar tu consulta."), data

if __name__ == "__main__":
    # Prueba del sistema completo
    resultado = get_xgboost_data(user_id="49409093")
    # resultado = process_user_request(user_id="49409093", query="Quiero comprar una moto de 300 euros en un plazo de 10 meses")
    print("\nRESPUESTA DEL ASESOR ABANCA:")
    print(resultado)