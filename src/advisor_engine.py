import json
from pathlib import Path
import pandas as pd
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler

from src.llm.chains import classify_request, predict_balance, viability_purchase
from src.utils import load_config, extraer_categorias
from src.models.network import LSTMForecaster
import joblib

# Cache de modelos: se cargan en la primera petición
_recursos: dict = {}

def _cargar_recursos() -> dict:
    """Carga modelo LSTM, dataset y scaler. Falla con mensaje claro si no existen."""
    if _recursos:
        return _recursos

    config = load_config()
    model_path = Path(config['ml'].get('model_output_lstm', 'src/models/model_lstm.pt'))
    scaler_path = Path(config['ml'].get('scaler_output_lstm', 'src/models/scaler_lstm.joblib'))
    # Usar el ABT final como fuente de historial
    abt_path = Path(config['paths']['processed_data']) / config['paths']['files']['final']

    if not model_path.exists():
        raise RuntimeError(
            f"Modelo LSTM no encontrado en '{model_path}'. "
            "Ejecuta primero: python -m src.models.train"
        )
    if not abt_path.exists():
        raise RuntimeError(
            f"Dataset no encontrado en '{abt_path}'. "
            "Ejecuta primero: python -m src.pipeline.features"
        )

    # Cargar dataset
    df_abt = pd.read_csv(abt_path)
    if 'ANIO' in df_abt.columns and 'MES' in df_abt.columns:
        df_abt = df_abt.sort_values(['CLIENTE_ID', 'ANIO', 'MES']).reset_index(drop=True)
    elif 'MES' in df_abt.columns:
        df_abt = df_abt.sort_values(['CLIENTE_ID', 'MES']).reset_index(drop=True)
    # Determinar columnas de features
    COLS_EXCLUIR = {'CLIENTE_ID', 'MES', 'ANIO', 'TARGET_INGRESOS_PROX_MES', 'TARGET_GASTOS_PROX_MES'}
    target_cols = [
        config['ml'].get('target_ingresos', 'TARGET_INGRESOS_PROX_MES'),
        config['ml'].get('target_gastos', 'TARGET_GASTOS_PROX_MES'),
    ]
    feature_cols = [c for c in df_abt.columns if c not in COLS_EXCLUIR and c not in target_cols]

    # Cargar scaler (si existe) o avisar
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
    else:
        scaler = None

    # Cargar modelo LSTM con input_size correcto
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = LSTMForecaster(
        input_size=len(feature_cols),
        hidden_size=config['ml'].get('hidden_size', 64),
        num_layers=config['ml'].get('num_layers', 1),
        dropout=config['ml'].get('lstm_dropout', 0.2)
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    _recursos['model_lstm'] = model
    _recursos['df_abt'] = df_abt
    _recursos['device'] = device
    _recursos['config'] = config
    _recursos['scaler'] = scaler
    _recursos['feature_cols'] = feature_cols
    
    return _recursos


def get_lstm_predictions(user_id, seq_length: int = 6):
    """
    Realiza predicciones LSTM para un usuario específico.
    
    Extrae los últimos seq_length meses del usuario, normaliza,
    pasa por el modelo y retorna predicciones de ingresos y gastos.
    """
    r = _cargar_recursos()
    model = r['model_lstm']
    df_abt = r['df_abt']
    device = r['device']
    config = r['config']
    
    # Obtener secuencia del cliente
    client_data = df_abt[df_abt['CLIENTE_ID'] == int(user_id)].copy()
    if client_data.empty:
        raise ValueError(f"El cliente {user_id} no existe en el dataset.")
    
    if len(client_data) < seq_length:
        raise ValueError(
            f"El cliente {user_id} tiene {len(client_data)} registros, "
            f"pero necesitamos al menos {seq_length} para LSTM."
        )
    
    # Obtener últimos seq_length meses
    client_data = client_data.tail(seq_length)

    # Guardamos la última fila ORIGINAL (sin escalar) para extraer las categorías en euros reales
    last_row_original = client_data.iloc[-1].copy()

    # Normalizar features con el scaler entrenado
    feature_cols = r.get('feature_cols')
    scaler = r.get('scaler')
    if scaler is not None:
        client_data.loc[:, feature_cols] = scaler.transform(client_data[feature_cols].astype(float))

    # Convertir a tensor
    X_scaled = client_data[feature_cols].values
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Predicción
    with torch.no_grad():
        preds = model(X_tensor).cpu().numpy()[0]
    
    ingresos_pred = float(max(0, preds[0]))
    gastos_pred = float(max(0, preds[1]))
    
    # Extraer categorías del último mes usando la fila original sin escalar
    gastos_dict = extraer_categorias(last_row_original, tipo="OUT")
    ingresos_dict = extraer_categorias(last_row_original, tipo="IN")
    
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

    # Obtenemos los datos del modelo LSTM
    try:
        data = get_lstm_predictions(user_id)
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
    resultado = get_lstm_predictions(user_id="49409093")
    # resultado = process_user_request(user_id="49409093", query="Quiero comprar una moto de 300 euros en un plazo de 10 meses")
    print("\nRESPUESTA DEL ASESOR ABANCA:")
    print(resultado)