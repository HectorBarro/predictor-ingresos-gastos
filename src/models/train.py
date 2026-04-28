from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score
from xgboost import XGBRegressor

from src.utils import load_config


# ---------------------------------------------------------------------------
# Columnas que NUNCA deben entrar como features (identificadores y targets)
# ---------------------------------------------------------------------------
COLS_EXCLUIR = {
    'CLIENTE_ID', 'MES',
    'TARGET_INGRESOS_PROX_MES',
    'TARGET_GASTOS_PROX_MES',
}


def get_feature_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    """
    Devuelve la lista de columnas predictoras, excluyendo:
      - Identificadores (CLIENTE_ID, MES)
      - Ambos targets
    """
    excluir = set(COLS_EXCLUIR) | {target_col}
    return [c for c in df.columns if c not in excluir]


def train_single_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_path: Path,
    config: dict,
    random_state: int = 42    
) -> dict:
    """
    Entrena un XGBRegressor con los hiperparametros validados en el notebook
    y lo evalua con MAE y error relativo sobre el conjunto de test.

    Tambien ejecuta una cross-validation de 5 pliegues sobre train para
    obtener una estimacion robusta del error antes de ver el test.

    Parameters
    ----------
    X_train, y_train : datos de entrenamiento
    X_test, y_test   : datos de evaluacion final (nunca vistos durante el fit)
    model_path       : ruta donde se guarda el modelo entrenado (.joblib)
    random_state     : semilla de reproducibilidad

    Returns
    -------
    dict con MAE, error_relativo, media_real y el modelo entrenado
    """
    model = XGBRegressor(
        n_estimators=config['ml']['n_estimators'],
        max_depth=config['ml']['max_depth'],
        learning_rate=config['ml']['learning_rate'],
        subsample=0.85,
        colsample_bytree=0.80,
        min_child_weight=5,
        reg_alpha=0.1,       # L1 regularization: reduce features irrelevantes
        reg_lambda=1.5,      # L2 regularization: penaliza pesos grandes
        random_state=random_state,
        n_jobs=-1,
        tree_method='hist',  # Mas rapido en datasets medianos
    )

    # Cross-validation en train (5 folds) para estimacion robusta
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(
        model, X_train, y_train,
        cv=cv,
        scoring='neg_mean_absolute_error',
        n_jobs=-1
    )
    mae_cv = -cv_scores.mean()
    std_cv = cv_scores.std()

    # Entrenamiento final con todos los datos de train
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    # Evaluacion sobre test
    preds = model.predict(X_test)
    mae_test = mean_absolute_error(y_test, preds)
    media_real = y_test.mean()
    error_relativo = (mae_test / media_real) * 100

    # Guardar modelo
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    return {
        'modelo': model,
        'mae_cv': mae_cv,
        'std_cv': std_cv,
        'mae_test': mae_test,
        'error_relativo': error_relativo,
        'media_real': media_real,
        'predicciones_test': preds,
        'y_test': y_test,
    }


def show_feature_importance(model: XGBRegressor, feature_names: list[str], top_n: int = 15) -> pd.DataFrame:
    """
    Genera y muestra un DataFrame con la importancia de cada feature
    segun el modelo XGBoost entrenado. Util para interpretar que variables
    tienen mas peso en la prediccion.
    """
    importancias = pd.DataFrame({
        'Feature': feature_names,
        'Importancia': model.feature_importances_
    }).sort_values('Importancia', ascending=False)

    print(f"  Top {top_n} variables:")
    print(importancias.head(top_n).to_string(index=False))
    return importancias


def run_training_pipeline() -> None:
    """
    Pipeline completa de entrenamiento:
      1. Carga ABT_featured.csv generado por features.py
      2. Selecciona features y targets
      3. Divide en train (80%) y test (20%)
      4. Entrena modelo de ingresos con XGBoost + CV
      5. Entrena modelo de gastos  con XGBoost + CV
      6. Evalua ambos modelos y muestra resultados
      7. Muestra importancia de variables de cada modelo
      8. Guarda ambos modelos en src/models/
      9. Guarda predicciones del conjunto de test en data/processed/
    """
    config = load_config()
    processed_path = Path(config['paths']['processed_data'])
    random_state = config.get('ml', {}).get('random_state', 42)

    # --- 1. Cargar los tablones de entrenamiento y test ---
    train_file = processed_path / config['paths']['files']['featured_train']
    test_file  = processed_path / config['paths']['files']['featured_test']
    print(f"[>] Cargando ABT_featured_train desde: {train_file}")
    df_train = pd.read_csv(train_file, low_memory=False)
    print(f"[>] Cargando ABT_featured_test  desde: {test_file}")
    df_test  = pd.read_csv(test_file,  low_memory=False)
    print(f"    Train: {df_train.shape[0]:,} clientes | Test: {df_test.shape[0]:,} clientes")
    print(f"    {df_train.shape[1]} columnas por tablon.")

    target_ing = config.get('ml', {}).get('target_ingresos', 'TARGET_INGRESOS_PROX_MES')
    target_gas = config.get('ml', {}).get('target_gastos',   'TARGET_GASTOS_PROX_MES')

    # --- 2. Preparar features para cada modelo ---
    features_ing = get_feature_columns(df_train, target_ing)
    features_gas = get_feature_columns(df_train, target_gas)

    X_ing_tr = df_train[features_ing]
    y_ing_tr = df_train[target_ing]
    X_ing_te = df_test[features_ing]
    y_ing_te = df_test[target_ing]

    X_gas_tr = df_train[features_gas]
    y_gas_tr = df_train[target_gas]
    X_gas_te = df_test[features_gas]
    y_gas_te = df_test[target_gas]

    print(f"    Features modelo ingresos: {len(features_ing)} columnas.")
    print(f"    Features modelo gastos:   {len(features_gas)} columnas.")

    # --- 4. Modelo de INGRESOS ---
    print("\n[INGRESOS] Entrenando modelo de ingresos...")
    model_ing_path = Path(config['ml']['model_output_ingresos'])
    res_ing = train_single_model(
        X_ing_tr, y_ing_tr, X_ing_te, y_ing_te,
        model_path=model_ing_path,
        random_state=random_state,
        config=config
    )
    print(f"  CV MAE (5-fold):    +/- {res_ing['mae_cv']:.2f} EUR  (std: {res_ing['std_cv']:.2f})")
    print(f"  Test MAE:           +/- {res_ing['mae_test']:.2f} EUR")
    print(f"  Media real test:        {res_ing['media_real']:.2f} EUR")
    print(f"  Error relativo:         {res_ing['error_relativo']:.1f} %")
    show_feature_importance(res_ing['modelo'], features_ing)

    # --- 5. Modelo de GASTOS ---
    print("\n[GASTOS] Entrenando modelo de gastos...")
    model_gas_path = Path(config['ml']['model_output_gastos'])
    res_gas = train_single_model(
        X_gas_tr, y_gas_tr, X_gas_te, y_gas_te,
        model_path=model_gas_path,
        random_state=random_state,
        config=config
    )
    print(f"  CV MAE (5-fold):    +/- {res_gas['mae_cv']:.2f} EUR  (std: {res_gas['std_cv']:.2f})")
    print(f"  Test MAE:           +/- {res_gas['mae_test']:.2f} EUR")
    print(f"  Media real test:        {res_gas['media_real']:.2f} EUR")
    print(f"  Error relativo:         {res_gas['error_relativo']:.1f} %")
    show_feature_importance(res_gas['modelo'], features_gas)

    # --- 6. Guardar modelos ---
    print(f"\n[OK] Modelo ingresos guardado en:    {model_ing_path}")
    print(f"[OK] Modelo gastos  guardado en:    {model_gas_path}")

    # --- 7. Guardar métricas en JSON ---
    metricas = {
        "timestamp": datetime.now().isoformat(timespec='seconds'),
        "n_train": len(df_train),
        "n_test": len(df_test),
        "modelos": {
            "ingresos": {
                "mae_cv":          round(res_ing['mae_cv'],        2),
                "std_cv":          round(res_ing['std_cv'],        2),
                "mae_test":        round(res_ing['mae_test'],      2),
                "error_relativo_pct": round(res_ing['error_relativo'], 2),
                "media_real":      round(res_ing['media_real'],   2),
                "n_features":      len(features_ing),
            },
            "gastos": {
                "mae_cv":          round(res_gas['mae_cv'],        2),
                "std_cv":          round(res_gas['std_cv'],        2),
                "mae_test":        round(res_gas['mae_test'],      2),
                "error_relativo_pct": round(res_gas['error_relativo'], 2),
                "media_real":      round(res_gas['media_real'],   2),
                "n_features":      len(features_gas),
            },
        },
    }
    metrics_path = model_ing_path.parent / "metricas_entrenamiento.json"
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)
    print(f"[OK] Métricas guardadas en:          {metrics_path}")


if __name__ == "__main__":
    run_training_pipeline()
