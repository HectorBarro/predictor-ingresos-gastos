from __future__ import annotations

from pathlib import Path

import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

from src.utils import load_config
from src.models.network import LSTMForecaster
from src.models.dataset import LSTMBankDataset


def load_lstm_model(model_path: Path, input_size: int, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Carga un modelo LSTM entrenado.
    
    Parameters
    ----------
    model_path : Path
        Ruta al modelo guardado (.pt)
    device : str
        'cuda' o 'cpu'
    
    Returns
    -------
    LSTMForecaster cargado en el dispositivo especificado
    """
    # El modelo necesita ser recreado primero
    # Asumimos que los hiperparámetros se cargan desde config
    config = load_config()
    
    # Crear instancia con el input_size real
    model = LSTMForecaster(
        input_size=input_size,
        hidden_size=config['ml'].get('hidden_size', 64),
        num_layers=config['ml'].get('num_layers', 1),
        dropout=config['ml'].get('lstm_dropout', 0.2)
    )

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    return model


def run_inference(model_path: Path, scaler_path: Path,
                  input_path: Path, output_path: Path) -> pd.DataFrame:
    """
    Aplica el modelo LSTM entrenado sobre el dataset de inferencia.
    
    Parameters
    ----------
    model_path : Path
        Ruta al modelo LSTM (.pt)
    scaler_path : Path
        Ruta al StandardScaler guardado (.pkl) [opcional]
    input_path : Path
        CSV con el dataset completo (ABT_featured.csv)
    output_path : Path
        Ruta donde guardar CSV con predicciones
    
    Returns
    -------
    pd.DataFrame
        Tabla con CLIENTE_ID, MES, predicciones de ingresos y gastos
    """
    config = load_config()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Cargar datos
    df = pd.read_csv(input_path, low_memory=False)
    print(f"[>] Datos cargados: {df.shape[0]:,} registros")
    
    # Ordenar por cliente y tiempo
    if 'ANIO' in df.columns and 'MES' in df.columns:
        df = df.sort_values(['CLIENTE_ID', 'ANIO', 'MES']).reset_index(drop=True)
    elif 'MES' in df.columns:
        df = df.sort_values(['CLIENTE_ID', 'MES']).reset_index(drop=True)
    
    # Cargar scaler (si existe) y aplicar el mismo escalado de entrenamiento
    if scaler_path and Path(scaler_path).exists():
        scaler = joblib.load(scaler_path)
        print(f"[>] Scaler cargado desde: {scaler_path}")
    else:
        scaler = None

    # Definir targets y features
    COLS_EXCLUIR = {'CLIENTE_ID', 'MES', 'ANIO', 'TARGET_INGRESOS_PROX_MES', 'TARGET_GASTOS_PROX_MES'}
    target_cols = [
        config['ml'].get('target_ingresos', 'TARGET_INGRESOS_PROX_MES'),
        config['ml'].get('target_gastos', 'TARGET_GASTOS_PROX_MES'),
    ]
    feature_cols = [c for c in df.columns if c not in COLS_EXCLUIR and c not in target_cols]
    
    # Escalar features con el scaler de entrenamiento antes de crear secuencias
    if scaler is not None:
        df[feature_cols] = df[feature_cols].astype(float)
        df.loc[:, feature_cols] = scaler.transform(df[feature_cols])

    # Crear dataset con secuencias
    seq_length = config['ml'].get('seq_length', 6)
    dataset = LSTMBankDataset(df, feature_cols, target_cols, seq_length=seq_length)

    print(f"[>] Generadas {len(dataset)} secuencias de {seq_length} meses")

    # Cargar modelo LSTM con input_size correcto
    input_size = len(feature_cols)
    print(f"[>] Cargando modelo LSTM desde: {model_path}")
    model = load_lstm_model(model_path, input_size=input_size, device=device)

    # Realizar predicciones
    all_preds = []
    all_clientes = []
    all_meses = []
    
    with torch.no_grad():
        for idx in range(len(dataset)):
            X, _ = dataset[idx]
            X = X.unsqueeze(0).to(device)  # Agregar dimensión batch
            preds = model(X).cpu().numpy()[0]  # [Ingresos, Gastos]
            
            all_preds.append(preds)
            # Extraer cliente y mes del dataset
            # Nota: Esto es aproximado y depende de cómo LSTMBankDataset construye las secuencias
            # Puedes mejorarlo almacenando metadatos en el dataset
    
    # Crear DataFrame de resultado
    preds_array = np.array(all_preds)
    
    resultado = pd.DataFrame({
        'PRED_INGRESOS_EUR': preds_array[:, 0].clip(min=0),
        'PRED_GASTOS_EUR': preds_array[:, 1].clip(min=0),
    })
    
    resultado['PRED_BALANCE_EUR'] = resultado['PRED_INGRESOS_EUR'] - resultado['PRED_GASTOS_EUR']
    resultado['ALERTA_DEFICIT'] = (resultado['PRED_BALANCE_EUR'] < 0).astype(int)
    
    # Guardar resultados
    resultado.to_csv(output_path, index=False)
    print(f"[✓] Predicciones guardadas en: {output_path}")
    
    return resultado
if __name__ == "__main__":
    print("Uso: importar run_inference desde src.models.predict o invocar run_inference(model_path, scaler_path, input_path, output_path)")
