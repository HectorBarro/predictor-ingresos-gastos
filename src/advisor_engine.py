import json
from src.llm.chains import classify_request, predict_balance, viability_purchase

def get_mock_xgboost_data(user_id):
    """
    Simula la llamada al modelo XGBoost de tus compañeros.
    Aquí es donde en el futuro cargarás el .pkl y harás el model.predict()
    """
    return {
        "ingresos_proyectado": 2500,
        "resultados_ingresos": "Nómina estable (90%), Intereses (10%)",
        "gastos_proyectado": 1800,
        "resultados_gastos": "Vivienda (40%), Alimentación (20%), Ocio (15%), Otros (25%)"
    }

def process_user_request(user_id, query):
    """Función principal que dirige el tráfico."""
    
    # Clasificar la intención
    raw_classification = classify_request(query)
    
    # Intentamos convertir la respuesta del LLM a un diccionario de Python
    try:
        classification = json.loads(raw_classification)
    except Exception as e:
        return f"Error técnico al procesar la intención: {e}"

    # Obtenemos la categoria de la consulta, si no se encuentra, asignamos "DESCONOCIDO"
    categoria = classification.get("categoria", "DESCONOCIDO")
    
    # Si la categoría es desconocida, devolvemos la explicación del LLM o un mensaje genérico
    if categoria == "DESCONOCIDO":
        return classification.get("explicacion", "Lo siento, no he podido entender tu consulta.")

    # Si es una de las otras categorias necesitaremos los datos del modelo XGBoost y hacemos la consulta correspondiente
    data = get_mock_xgboost_data(user_id)
    
    if categoria == "PREDICCION":
        return predict_balance(
            pregunta_usuario=query,
            ingresos_proyectado=data["ingresos_proyectado"],
            resultados_ingresos=data["resultados_ingresos"],
            gastos_proyectado=data["gastos_proyectado"],
            resultados_gastos=data["resultados_gastos"]
        )
    
    if categoria == "SIMULACION":

        plazo_raw = classification.get("plazo")
        # Si es None, o la palabra "null", o está vacío, ponemos 1 mes
        if plazo_raw is None or plazo_raw == 'null' or plazo_raw == "":
            plazo_final = 1
        else:
            plazo_final = int(plazo_raw)

        return viability_purchase(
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
    return classification.get("explicacion", "No he podido procesar tu consulta.")

if __name__ == "__main__":
    # Prueba del sistema completo
    resultado = process_user_request(user_id="12345", query="Quiero comprar una moto de 300 euros en un plazo de 10 meses")
    print("\nRESPUESTA DEL ASESOR ABANCA:")
    print(resultado)