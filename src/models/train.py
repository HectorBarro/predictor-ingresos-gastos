from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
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
    target_name: str,
    model_path: Path,
    random_state: int = 42,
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
    target_name      : nombre del target (para los prints)
    model_path       : ruta donde se guarda el modelo entrenado (.joblib)
    random_state     : semilla de reproducibilidad

    Returns
    -------
    dict con MAE, error_relativo, media_real y el modelo entrenado
    """
    model = XGBRegressor(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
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
    test_size = config.get('ml', {}).get('test_size', 0.2)

    # --- 1. Cargar tablón de entrenamiento ---
    input_file = processed_path / config['paths']['files']['featured']
    print(f"[>] Cargando ABT de entrenamiento desde: {input_file}")
    df = pd.read_csv(input_file, low_memory=False)
    print(f"    {df.shape[0]:,} filas x {df.shape[1]} columnas.")

    target_ing = config.get('ml', {}).get('target_ingresos', 'TARGET_INGRESOS_PROX_MES')
    target_gas = config.get('ml', {}).get('target_gastos', 'TARGET_GASTOS_PROX_MES')

    # --- 2. Preparar features para cada modelo ---
    features_ing = get_feature_columns(df, target_ing)
    features_gas = get_feature_columns(df, target_gas)

    X_ing = df[features_ing]
    y_ing = df[target_ing]

    X_gas = df[features_gas]
    y_gas = df[target_gas]

    print(f"    Features modelo ingresos: {len(features_ing)} columnas.")
    print(f"    Features modelo gastos:   {len(features_gas)} columnas.")

    # --- 3. Split train / test (mismo corte para los dos modelos) ---
    X_ing_tr, X_ing_te, y_ing_tr, y_ing_te = train_test_split(
        X_ing, y_ing, test_size=test_size, random_state=random_state
    )
    X_gas_tr, X_gas_te, y_gas_tr, y_gas_te = train_test_split(
        X_gas, y_gas, test_size=test_size, random_state=random_state
    )
    print(f"    Train: {len(X_ing_tr):,} | Test: {len(X_ing_te):,}")

    # --- 4. Modelo de INGRESOS ---
    print("\n[INGRESOS] Entrenando modelo de ingresos...")
    model_ing_path = Path(config['ml']['model_output'].replace('model.joblib', 'model_ingresos.joblib'))
    res_ing = train_single_model(
        X_ing_tr, y_ing_tr, X_ing_te, y_ing_te,
        target_name='INGRESOS', model_path=model_ing_path,
        random_state=random_state
    )
    print(f"  CV MAE (5-fold):    +/- {res_ing['mae_cv']:.2f} EUR  (std: {res_ing['std_cv']:.2f})")
    print(f"  Test MAE:           +/- {res_ing['mae_test']:.2f} EUR")
    print(f"  Media real test:        {res_ing['media_real']:.2f} EUR")
    print(f"  Error relativo:         {res_ing['error_relativo']:.1f} %")
    show_feature_importance(res_ing['modelo'], features_ing)

    # --- 5. Modelo de GASTOS ---
    print("\n[GASTOS] Entrenando modelo de gastos...")
    model_gas_path = Path(config['ml']['model_output'].replace('model.joblib', 'model_gastos.joblib'))
    res_gas = train_single_model(
        X_gas_tr, y_gas_tr, X_gas_te, y_gas_te,
        target_name='GASTOS', model_path=model_gas_path,
        random_state=random_state
    )
    print(f"  CV MAE (5-fold):    +/- {res_gas['mae_cv']:.2f} EUR  (std: {res_gas['std_cv']:.2f})")
    print(f"  Test MAE:           +/- {res_gas['mae_test']:.2f} EUR")
    print(f"  Media real test:        {res_gas['media_real']:.2f} EUR")
    print(f"  Error relativo:         {res_gas['error_relativo']:.1f} %")
    show_feature_importance(res_gas['modelo'], features_gas)

    # --- 6. Guardar predicciones del test para analisis posterior ---
    df_eval = df.loc[X_ing_te.index, ['CLIENTE_ID', 'MES']].copy()
    df_eval['y_real_ingresos']    = res_ing['y_test'].values
    df_eval['y_pred_ingresos']    = res_ing['predicciones_test']
    df_eval['y_real_gastos']      = res_gas['y_test'].values
    df_eval['y_pred_gastos']      = res_gas['predicciones_test']
    df_eval['error_ing']          = abs(df_eval['y_real_ingresos'] - df_eval['y_pred_ingresos'])
    df_eval['error_gas']          = abs(df_eval['y_real_gastos']   - df_eval['y_pred_gastos'])

    eval_path = processed_path / 'evaluacion_test.csv'
    df_eval.to_csv(eval_path, index=False)
    print(f"\n[OK] Evaluacion de test guardada en: {eval_path}")
    print(f"[OK] Modelo ingresos guardado en:    {model_ing_path}")
    print(f"[OK] Modelo gastos  guardado en:    {model_gas_path}")


if __name__ == "__main__":
    run_training_pipeline()
