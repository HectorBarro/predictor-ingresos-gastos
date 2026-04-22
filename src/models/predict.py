from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.utils import load_config
from src.models.train import COLS_EXCLUIR


def run_inference(model_ing_path: Path, model_gas_path: Path,
                  input_path: Path, output_path: Path) -> pd.DataFrame:
    """
    Aplica los dos modelos entrenados (ingresos y gastos) al conjunto
    de datos del mes 12 (ABT_futuro.csv) para generar las predicciones
    del mes siguiente (enero) que se pasarán al LLM como contexto.

    Parameters
    ----------
    model_ing_path : Path
        Ruta al modelo de ingresos serializado (.joblib).
    model_gas_path : Path
        Ruta al modelo de gastos serializado (.joblib).
    input_path : Path
        CSV con el tablón del mes 12 (ABT_futuro.csv).
    output_path : Path
        Ruta donde se guardará el CSV con las predicciones finales.

    Returns
    -------
    pd.DataFrame
        Tabla con CLIENTE_ID, MES, y las predicciones de ingresos y gastos.
    """
    model_ing = joblib.load(model_ing_path)
    model_gas = joblib.load(model_gas_path)

    df = pd.read_csv(input_path, low_memory=False)
    print(f"[>] Datos cargados: {df.shape[0]:,} clientes (mes futuro).")

    # Eliminar columnas de target si existen (no deben estar en futuro,
    # pero por si acaso se cargaron juntas)
    cols_sin_target = [c for c in df.columns if c not in
                       {'TARGET_INGRESOS_PROX_MES', 'TARGET_GASTOS_PROX_MES'}]
    df_clean = df[cols_sin_target]

    # Seleccionar features para cada modelo exactamente como se entrenaron
    features_ing = model_ing.feature_names_in_
    features_gas = model_gas.feature_names_in_
    
    # Rellenar con 0 posibles columnas faltantes por si acaso (por la eliminación de ruido)
    for col in set(features_ing).union(set(features_gas)):
        if col not in df_clean.columns:
            df_clean[col] = 0

    # Predicciones
    pred_ing = model_ing.predict(df_clean[features_ing])
    pred_gas = model_gas.predict(df_clean[features_gas])

    # Construcción del resultado: solo columnas identificadoras + predicciones
    # Las variables de contexto ahora vienen del mes M3 (el más reciente de la ventana)
    col_ing_actual = 'M3_TOTAL_INGRESOS_MES'
    col_gas_actual = 'M3_TOTAL_GASTOS_MES'

    resultado = pd.DataFrame({
        'CLIENTE_ID':            df['CLIENTE_ID'],
        'MES_PREDICCION':        1,                            # Predice enero
        'PRED_INGRESOS_EUR':     pred_ing.clip(min=0),         # Sin negativos
        'PRED_GASTOS_EUR':       pred_gas.clip(min=0),
        'PRED_BALANCE_EUR':      pred_ing - pred_gas,
        # Variables de contexto útiles para el LLM (mes M3 = el más reciente de la ventana)
        'INGRESOS_MES_ACTUAL':   df.get(col_ing_actual, pd.Series([None]*len(df))).values,
        'GASTOS_MES_ACTUAL':     df.get(col_gas_actual, pd.Series([None]*len(df))).values,
        'BALANCE_MES_ACTUAL':    (df.get(col_ing_actual, pd.Series([0]*len(df))) -
                                   df.get(col_gas_actual, pd.Series([0]*len(df)))).values,
        # Tendencias calculadas durante la ventana (muy útiles para el LLM)
        'TENDENCIA_ING':         df.get('TENDENCIA_ING', pd.Series([None]*len(df))).values,
        'TENDENCIA_GAS':         df.get('TENDENCIA_GAS', pd.Series([None]*len(df))).values,
        'MEDIA_ING_3M':          df.get('MEDIA_ING_3M',  pd.Series([None]*len(df))).values,
        'MEDIA_GAS_3M':          df.get('MEDIA_GAS_3M',  pd.Series([None]*len(df))).values,
    })

    # --- Añadir contexto de Riqueza/Saldos para proyecciones de compras ---
    cols_patrimonio = [
        'VISTA_DMK_CT', 'PASIVO_DMK_CT', 'PLAZO_DMK_CT',
        'FONDOS_DMK_CT', 'PLANES_DMK_CT', 'VALORES_DMK_CT'
    ]
    for col in cols_patrimonio:
        if col in df.columns:
            resultado[col] = df[col]

    # --- Añadir desglose de categorías M3 (mes más reciente) para justificación del LLM ---
    # Usamos las columnas M3_CAT_* ya que representan el comportamiento más reciente
    cols_cat = [c for c in df.columns if c.startswith('M3_CAT_') and (c.endswith('_IN') or c.endswith('_OUT'))]
    for col in cols_cat:
        resultado[col] = df[col]

    # Enriquecer con señal de ahorro/déficit
    resultado['ALERTA_DEFICIT'] = (resultado['PRED_BALANCE_EUR'] < 0).astype(int)
    resultado['VARIACION_ING_PCT'] = (
        (resultado['PRED_INGRESOS_EUR'] - resultado['INGRESOS_MES_ACTUAL'])
        / (resultado['INGRESOS_MES_ACTUAL'] + 1) * 100
    ).round(1)
    resultado['VARIACION_GAS_PCT'] = (
        (resultado['PRED_GASTOS_EUR'] - resultado['GASTOS_MES_ACTUAL'])
        / (resultado['GASTOS_MES_ACTUAL'] + 1) * 100
    ).round(1)

    # Redondear predicciones a euros enteros
    resultado['PRED_INGRESOS_EUR'] = resultado['PRED_INGRESOS_EUR'].round(0).astype(int)
    resultado['PRED_GASTOS_EUR']   = resultado['PRED_GASTOS_EUR'].round(0).astype(int)
    resultado['PRED_BALANCE_EUR']  = resultado['PRED_BALANCE_EUR'].round(0).astype(int)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    resultado.to_csv(output_path, index=False)
    print(f"[OK] Predicciones guardadas en: {output_path}")

    # Resumen estadístico
    print("\n--- Resumen de predicciones ---")
    print(f"  Clientes con deficit previsto:    {resultado['ALERTA_DEFICIT'].sum():,} "
          f"({resultado['ALERTA_DEFICIT'].mean()*100:.1f}%)")
    print(f"  Mediana ingresos predichos:       {resultado['PRED_INGRESOS_EUR'].median():.0f} EUR")
    print(f"  Mediana gastos predichos:         {resultado['PRED_GASTOS_EUR'].median():.0f} EUR")
    print(f"  Mediana balance predicho:         {resultado['PRED_BALANCE_EUR'].median():.0f} EUR")

    return resultado


def run_inference_pipeline() -> None:
    """
    Pipeline de inferencia orquestada desde config.yaml.
    Carga los modelos entrenados y genera predicciones sobre ABT_futuro.csv.
    """
    config = load_config()
    processed_path = Path(config['paths']['processed_data'])
    model_base = Path(config['ml']['model_output'])

    model_ing_path = Path(str(model_base).replace('model.joblib', 'model_ingresos.joblib'))
    model_gas_path = Path(str(model_base).replace('model.joblib', 'model_gastos.joblib'))
    input_path     = processed_path / 'ABT_futuro.csv'
    output_path    = processed_path / 'predicciones_enero.csv'

    if not model_ing_path.exists() or not model_gas_path.exists():
        raise FileNotFoundError(
            "No se encontraron los modelos entrenados. "
            "Ejecuta primero: python -m src.models.train"
        )

    run_inference(model_ing_path, model_gas_path, input_path, output_path)


if __name__ == "__main__":
    run_inference_pipeline()
