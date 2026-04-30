from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error

from src.utils import load_config
from src.models.network import LSTMForecaster
from src.models.dataset import prepare_dataloaders
import joblib


# Columnas que nunca deben entrar como features (identificadores y targets)
COLS_EXCLUIR = {
    'CLIENTE_ID', 'MES', 'ANIO',
    'TARGET_INGRESOS_PROX_MES',
    'TARGET_GASTOS_PROX_MES',
}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Devuelve la lista de columnas predictoras, excluyendo:
      - Identificadores (CLIENTE_ID, MES, ANIO)
      - Ambos targets
    """
    return [c for c in df.columns if c not in COLS_EXCLUIR]


def train_lstm_model(
    train_loader,
    val_loader,
    input_size: int,
    model_path: Path,
    config: dict,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    epochs: int = 50,
    lr: float = 0.001,
) -> dict:
    """
    Entrena un modelo LSTM para predicción simultánea de Ingresos y Gastos.
    
    Parameters
    ----------
    train_loader : DataLoader
        DataLoader de entrenamiento
    val_loader : DataLoader
        DataLoader de validación
    input_size : int
        Número de features de entrada
    model_path : Path
        Ruta donde guardar el modelo entrenado (.pt)
    config : dict
        Configuración con hiperparámetros LSTM
    device : str
        'cuda' o 'cpu'
    epochs : int
        Número de épocas de entrenamiento
    lr : float
        Learning rate del optimizer
    
    Returns
    -------
    dict con métricas de entrenamiento y validación
    """
    
    # Obtener hiperparámetros del config
    hidden_size = config['ml'].get('hidden_size', 64)
    num_layers = config['ml'].get('num_layers', 1)
    dropout = config['ml'].get('lstm_dropout', 0.2)
    
    # Crear modelo
    model = LSTMForecaster(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout
    ).to(device)
    
    # Optimizer y loss
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Storage de historiales
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    patience_threshold = 10
    
    print(f"[LSTM] Modelo creado: input_size={input_size}, hidden_size={hidden_size}")
    print(f"[LSTM] Device: {device} | Epochs: {epochs} | LR: {lr}")
    
    # Bucle de entrenamiento
    for epoch in range(1, epochs + 1):
        # ENTRENAMIENTO
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = loss_fn(preds, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # VALIDACIÓN
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                
                preds = model(X_batch)
                loss = loss_fn(preds, y_batch)
                val_loss += loss.item() * X_batch.size(0)
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        
        # Scheduler
        scheduler.step(val_loss)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Guardar el mejor modelo
            torch.save(model.state_dict(), model_path)
            print(f"  Epoch {epoch:3d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} ✓ (guardado)")
        else:
            patience_counter += 1
            print(f"  Epoch {epoch:3d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        if patience_counter >= patience_threshold:
            print(f"[!] Early stopping en epoch {epoch} (paciencia={patience_counter})")
            break
    
    # Cargar el mejor modelo guardado
    model.load_state_dict(torch.load(model_path))
    
    return {
        'modelo': model,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss,
        'device': device,
    }


def evaluate_lstm_on_dataset(
    model,
    data_loader,
    scaler,
    feature_cols: list[str],
    device: str
) -> tuple:
    """
    Evalúa el modelo LSTM sobre un dataset completo y retorna predicciones + targets.
    
    Parameters
    ----------
    model : LSTMForecaster
    data_loader : DataLoader
    scaler : StandardScaler
        Para desnormalizar las predicciones
    feature_cols : list[str]
        Columnas de features (para desnormalizaci
ón)
    device : str
    
    Returns
    -------
    tuple: (preds_denorm, targets_denorm) ambos como numpy arrays
    """
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            preds = model(X_batch).cpu().numpy()
            targets = y_batch.numpy()
            
            all_preds.append(preds)
            all_targets.append(targets)
    
    preds = np.vstack(all_preds)
    targets = np.vstack(all_targets)
    
    return preds, targets


def run_training_pipeline() -> None:
    """
    Pipeline de entrenamiento LSTM:
      1. Carga ABT_featured.csv
      2. Prepara DataLoaders con secuencias temporales
      3. Entrena modelo LSTM unificado (predice Ingresos + Gastos simultáneamente)
      4. Evalúa sobre validación y exporta métricas
      5. Guarda modelo en src/models/
      6. Exporta métricas a metricas_entrenamiento.json
    """
    config = load_config()
    processed_path = Path(config['paths']['processed_data'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Cargar dataset completo (usar ABT_final para entrenamiento)
    final_file = processed_path / config['paths']['files']['final']
    print(f"[>] Cargando dataset desde: {final_file}")
    df = pd.read_csv(final_file, low_memory=False)
    print(f"    Shape: {df.shape[0]:,} registros x {df.shape[1]} columnas")
    
    # Asegurar ordenamiento por cliente y tiempo
    if 'ANIO' in df.columns and 'MES' in df.columns:
        df = df.sort_values(['CLIENTE_ID', 'ANIO', 'MES']).reset_index(drop=True)
    elif 'MES' in df.columns:
        df = df.sort_values(['CLIENTE_ID', 'MES']).reset_index(drop=True)
    
    target_cols = [
        config['ml'].get('target_ingresos', 'TARGET_INGRESOS_PROX_MES'),
        config['ml'].get('target_gastos', 'TARGET_GASTOS_PROX_MES'),
    ]
    
    # Preparar DataLoaders
    print("\n[>] Preparando DataLoaders con secuencias temporales...")
    seq_length = config['ml'].get('seq_length', 6)
    test_size = config['ml'].get('test_size', 0.2)
    batch_size = config['ml'].get('batch_size', 32)
    
    train_loader, val_loader, scaler, feature_cols = prepare_dataloaders(
        df=df,
        target_cols=target_cols,
        exclude_cols=list(COLS_EXCLUIR),
        seq_length=seq_length,
        test_size=test_size,
        batch_size=batch_size,
        random_state=config['ml'].get('random_state', 42)
    )
    
    print(f"    Secuencia temporal: {seq_length} meses")
    print(f"    Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")
    print(f"    Batch size: {batch_size}")
    input_size = len(feature_cols)
    print(f"    Input size (features): {input_size}")
    
    # Entrenar LSTM
    print(f"\n[LSTM] Iniciando entrenamiento en {device.upper()}...")
    model_path = Path(config['ml'].get('model_output_lstm', 'src/models/model_lstm.pt'))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    
    epochs = config['ml'].get('epochs', 50)
    lr = config['ml'].get('learning_rate', 0.001)
    
    train_result = train_lstm_model(
        train_loader=train_loader,
        val_loader=val_loader,
        input_size=input_size,
        model_path=model_path,
        config=config,
        device=device,
        epochs=epochs,
        lr=lr
    )
    
    # Evaluar
    print(f"\n[>] Evaluando modelo en validación...")
    preds_val, targets_val = evaluate_lstm_on_dataset(
        model=train_result['modelo'],
        data_loader=val_loader,
        scaler=scaler,
        feature_cols=feature_cols,
        device=device
    )
    
    # Calcular métricas
    # preds_val y targets_val son de shape (N, 2) → [Ingresos, Gastos]
    mae_ingresos = mean_absolute_error(targets_val[:, 0], preds_val[:, 0])
    mae_gastos = mean_absolute_error(targets_val[:, 1], preds_val[:, 1])
    
    mean_target_ing = targets_val[:, 0].mean()
    mean_target_gas = targets_val[:, 1].mean()
    
    error_rel_ing = (mae_ingresos / mean_target_ing) * 100 if mean_target_ing > 0 else 0
    error_rel_gas = (mae_gastos / mean_target_gas) * 100 if mean_target_gas > 0 else 0
    
    print(f"\n[MÉTRICAS VALIDACIÓN]")
    print(f"  INGRESOS:")
    print(f"    MAE: {mae_ingresos:.2f} EUR")
    print(f"    Media real: {mean_target_ing:.2f} EUR")
    print(f"    Error relativo: {error_rel_ing:.1f}%")
    print(f"  GASTOS:")
    print(f"    MAE: {mae_gastos:.2f} EUR")
    print(f"    Media real: {mean_target_gas:.2f} EUR")
    print(f"    Error relativo: {error_rel_gas:.1f}%")
    
    # Guardar métricas
    metricas = {
        'timestamp': datetime.now().isoformat(),
        'arquitectura': 'LSTM',
        'device': device,
        'seq_length': seq_length,
        'hidden_size': config['ml'].get('hidden_size', 64),
        'num_layers': config['ml'].get('num_layers', 1),
        'epochs_entrenados': len(train_result['train_losses']),
        'ingresos': {
            'mae': float(mae_ingresos),
            'media_real': float(mean_target_ing),
            'error_relativo_pct': float(error_rel_ing),
        },
        'gastos': {
            'mae': float(mae_gastos),
            'media_real': float(mean_target_gas),
            'error_relativo_pct': float(error_rel_gas),
        },
        'train_losses': train_result['train_losses'],
        'val_losses': train_result['val_losses'],
    }
    
    metricas_path = Path(config['ml'].get('metrics_output_lstm', 'src/models/metricas_entrenamiento.json'))
    with open(metricas_path, 'w') as f:
        json.dump(metricas, f, indent=2)
    
    # Persistir el scaler usado en entrenamiento para inferencia reproducible
    scaler_path = Path(config['ml'].get('scaler_output_lstm', 'src/models/scaler_lstm.joblib'))
    joblib.dump(scaler, scaler_path)

    print(f"\n[✓] Modelo guardado en: {model_path}")
    print(f"[✓] Scaler guardado en: {scaler_path}")
    print(f"[✓] Métricas guardadas en: {metricas_path}")


if __name__ == "__main__":
    run_training_pipeline()
