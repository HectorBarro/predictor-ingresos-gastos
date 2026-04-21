import pandas as pd
import os
from pathlib import Path
from src.utils import load_config


# ---------------------------------------------------------------------------
# Paso 1: Agregación mensual por cliente
# ---------------------------------------------------------------------------
def aggregate_monthly(df):
    """
    Transforma el DataFrame de transacciones individuales (nivel fila)
    en un tablón analítico mensual (nivel CLIENTE_ID × MES).

    Genera tres bloques de columnas:
      A) CAT_*_IN  → dinero que entra (ingresos) por macrocategoría y mes
      B) CAT_*_OUT → dinero que sale  (gastos)   por macrocategoría y mes (en positivo)
      C) Totales   → TOTAL_INGRESOS_MES, TOTAL_GASTOS_MES, TOTAL_MOVIMIENTOS

    La lógica sigue exactamente lo validado en el notebook 02 (celdas 47-48):
      - Se crean columnas auxiliares ingreso_num / gasto_num a partir de
        importe_cantidad_clean (signo positivo = ingreso, negativo = gasto).
      - Se hacen dos pivot_table independientes (_IN y _OUT) por CAT_AGRUPADA.
      - Se añaden los totales con groupby + agg.
      - Los tres dataframes se unen con pd.merge.

    Parameters
    ----------
    df : pd.DataFrame
        ABT a nivel de transacción individual con columnas:
        CLIENTE_ID, MES, importe_cantidad_clean, CAT_AGRUPADA.

    Returns
    -------
    pd.DataFrame
        Tablón mensual con una fila por CLIENTE_ID × MES.
    """
    df = df.copy()

    # Separar flujos: ingresos (>0) y gastos (<0 → los ponemos en positivo)
    df['ingreso_num'] = df['importe_cantidad_clean'].apply(lambda x: x if x > 0 else 0)
    df['gasto_num']   = df['importe_cantidad_clean'].apply(lambda x: abs(x) if x < 0 else 0)

    # --- Pivot de ingresos por categoría ---
    df_in = df.pivot_table(
        index=['CLIENTE_ID', 'MES'],
        columns='CAT_AGRUPADA',
        values='ingreso_num',
        aggfunc='sum',
        fill_value=0
    )
    df_in.columns = [str(c) + '_IN' for c in df_in.columns]
    df_in = df_in.reset_index()

    # --- Pivot de gastos por categoría ---
    df_out = df.pivot_table(
        index=['CLIENTE_ID', 'MES'],
        columns='CAT_AGRUPADA',
        values='gasto_num',
        aggfunc='sum',
        fill_value=0
    )
    df_out.columns = [str(c) + '_OUT' for c in df_out.columns]
    df_out = df_out.reset_index()

    # --- Totales mensuales ---
    totales = df.groupby(['CLIENTE_ID', 'MES']).agg(
        TOTAL_INGRESOS_MES=('ingreso_num', 'sum'),
        TOTAL_GASTOS_MES=('gasto_num', 'sum'),
        TOTAL_MOVIMIENTOS=('importe_cantidad_clean', 'count')
    ).reset_index()

    # --- Unión de los tres bloques ---
    df_monthly = pd.merge(df_in, df_out, on=['CLIENTE_ID', 'MES'])
    df_monthly = pd.merge(df_monthly, totales, on=['CLIENTE_ID', 'MES'])

    return df_monthly


# ---------------------------------------------------------------------------
# Paso 2: Variables de tiempo y comportamiento mensual
# ---------------------------------------------------------------------------
def create_time_features(df):
    """
    Añade variables temporales y de comportamiento financiero mensual.

    Nuevas columnas generadas:
      TRIMESTRE          → trimestre del año (meses 9-11 → Q3, mes 12 → Q4)
      ES_DIC             → indicador binario: 1 si es diciembre (gasto atípico)
      BALANCE_NETO       → TOTAL_INGRESOS_MES − TOTAL_GASTOS_MES
      RATIO_ING_GAS      → TOTAL_INGRESOS_MES / (TOTAL_GASTOS_MES + 1)
                           Mide la estabilidad financiera del cliente; > 1 ahorra,
                           < 1 gasta más de lo que ingresa.
      TASA_USO_CREDITO   → proporción del dinero que pasa por crédito vs total.
                           Detecta clientes que dependen de crédito para gastos.

    Parameters
    ----------
    df : pd.DataFrame
        Tablón mensual con columnas CLIENTE_ID, MES, TOTAL_INGRESOS_MES,
        TOTAL_GASTOS_MES y columnas CAT_*_IN/OUT.

    Returns
    -------
    pd.DataFrame
        Mismo tablón con nuevas columnas de tiempo y comportamiento.
    """
    df = df.copy()

    # Temporalidad
    df['TRIMESTRE'] = df['MES'].apply(lambda m: 3 if m <= 9 else 4)
    df['ES_DIC']    = (df['MES'] == 12).astype(int)

    # Ratios financieros mensuales
    df['BALANCE_NETO']     = df['TOTAL_INGRESOS_MES'] - df['TOTAL_GASTOS_MES']
    df['RATIO_ING_GAS']    = df['TOTAL_INGRESOS_MES'] / (df['TOTAL_GASTOS_MES'] + 1)

    # Proporción de movimientos de crédito vs total de gasto
    col_credito_out = 'CAT_MOVIMIENTOS_MONETARIOS_OUT'
    if col_credito_out in df.columns:
        df['TASA_USO_CREDITO'] = df[col_credito_out] / (df['TOTAL_GASTOS_MES'] + 1)
    else:
        df['TASA_USO_CREDITO'] = 0.0

    return df


# ---------------------------------------------------------------------------
# Paso 3: Features de lag temporal (ventanado T-1, T-2, T-3)
# ---------------------------------------------------------------------------
def create_lag_features(df):
    """
    Implementa el windowing temporal: crea variables desplazadas (lags)
    para que el modelo XGBoost pueda "ver" el historial reciente del cliente
    antes de predecir el mes siguiente.

    Para cada métrica mensual clave se generan hasta 3 lags:
      TOTAL_INGRESOS_MES  → ING_LAG1, ING_LAG2, ING_LAG3
      TOTAL_GASTOS_MES    → GAS_LAG1, GAS_LAG2, GAS_LAG3
      BALANCE_NETO        → BAL_LAG1, BAL_LAG2
      RATIO_ING_GAS       → RATIO_LAG1

    Nota: con solo 4 meses de datos (sept-dic), el lag 3 puede ser NaN
    para algunos clientes. Estos NaN se imputan con 0 (cliente nuevo o sin historial).

    Finalmente se crean los targets:
      TARGET_INGRESOS_PROX_MES → TOTAL_INGRESOS_MES del mes siguiente (shift -1)
      TARGET_GASTOS_PROX_MES   → TOTAL_GASTOS_MES   del mes siguiente (shift -1)

    Parameters
    ----------
    df : pd.DataFrame
        Tablón mensual con features de tiempo ya añadidas.

    Returns
    -------
    df_entrenamiento : pd.DataFrame
        Filas con TARGET conocido (meses 9, 10, 11). Listo para entrenar XGBoost.
    df_futuro : pd.DataFrame
        Filas sin TARGET (mes 12). Listo para hacer predicciones reales al LLM.
    """
    df = df.copy()

    # Ordenar cronológicamente para que shift() funcione correctamente
    df = df.sort_values(by=['CLIENTE_ID', 'MES']).reset_index(drop=True)

    # --- Lags de ingresos ---
    df['ING_LAG1'] = df.groupby('CLIENTE_ID')['TOTAL_INGRESOS_MES'].shift(1)
    df['ING_LAG2'] = df.groupby('CLIENTE_ID')['TOTAL_INGRESOS_MES'].shift(2)
    df['ING_LAG3'] = df.groupby('CLIENTE_ID')['TOTAL_INGRESOS_MES'].shift(3)

    # --- Lags de gastos ---
    df['GAS_LAG1'] = df.groupby('CLIENTE_ID')['TOTAL_GASTOS_MES'].shift(1)
    df['GAS_LAG2'] = df.groupby('CLIENTE_ID')['TOTAL_GASTOS_MES'].shift(2)
    df['GAS_LAG3'] = df.groupby('CLIENTE_ID')['TOTAL_GASTOS_MES'].shift(3)

    # --- Lags de balance y ratio ---
    df['BAL_LAG1']   = df.groupby('CLIENTE_ID')['BALANCE_NETO'].shift(1)
    df['BAL_LAG2']   = df.groupby('CLIENTE_ID')['BALANCE_NETO'].shift(2)
    df['RATIO_LAG1'] = df.groupby('CLIENTE_ID')['RATIO_ING_GAS'].shift(1)

    # Imputar NaN de lags con 0 (mes inicial del cliente → sin historial previo)
    lag_cols = [
        'ING_LAG1', 'ING_LAG2', 'ING_LAG3',
        'GAS_LAG1', 'GAS_LAG2', 'GAS_LAG3',
        'BAL_LAG1', 'BAL_LAG2', 'RATIO_LAG1'
    ]
    df[lag_cols] = df[lag_cols].fillna(0)

    # --- Variables TARGET (lo que el modelo debe aprender a predecir) ---
    df['TARGET_INGRESOS_PROX_MES'] = df.groupby('CLIENTE_ID')['TOTAL_INGRESOS_MES'].shift(-1)
    df['TARGET_GASTOS_PROX_MES']   = df.groupby('CLIENTE_ID')['TOTAL_GASTOS_MES'].shift(-1)

    # --- Separar conjuntos ---
    # df_entrenamiento: meses 9, 10, 11 → tienen un mes siguiente conocido
    df_entrenamiento = df[df['TARGET_INGRESOS_PROX_MES'].notna()].copy()

    # df_futuro: mes 12 → no hay mes siguiente; se usa para predecir enero y pasar al LLM
    df_futuro = df[df['TARGET_INGRESOS_PROX_MES'].isna()].copy()

    return df_entrenamiento, df_futuro


# ---------------------------------------------------------------------------
# Pipeline principal de features
# ---------------------------------------------------------------------------
def run_features_pipeline():
    """
    Pipeline completa de ingeniería de características:
      1. Carga el ABT limpio generado por cleaning.py
      2. Merge con perfil de cliente (variables bancarias DMK)
      3. Agrega por CLIENTE_ID × MES (aggregate_monthly)
      4. Añade features temporales y ratios (create_time_features)
      5. Añade lags y crea los targets (create_lag_features)
      6. Persiste:
           ABT_featured.csv      → conjunto de entrenamiento completo
           ABT_futuro.csv        → mes 12 para predicción real (sin target)

    Nota: el separador del fichero VIP es coma (',') ya que es un CSV procesado.
    """
    config = load_config()
    processed_path = Path(config['paths']['processed_data'])

    # --- 1. Cargar ABT limpio ---
    input_file = processed_path / config['paths']['files']['cleaned']
    print(f"[>] Cargando ABT limpio desde: {input_file}")
    df_abt = pd.read_csv(input_file, low_memory=False)
    print(f"    {len(df_abt):,} filas x {df_abt.shape[1]} columnas.")

    # Verificar que tenemos las columnas mínimas necesarias
    cols_requeridas = {'CLIENTE_ID', 'MES', 'importe_cantidad_clean', 'CAT_AGRUPADA'}
    if not cols_requeridas.issubset(df_abt.columns):
        raise ValueError(
            f"Faltan columnas en ABT_cleaned. Requeridas: {cols_requeridas}. "
            f"Presentes: {set(df_abt.columns)}"
        )

    # --- 2. Cargar perfil de cliente (clientes_vip) ---
    vip_file = processed_path / config['paths']['files']['clients_vip']
    print(f"[>] Cargando perfil de clientes desde: {vip_file}")
    df_clients = pd.read_csv(vip_file, low_memory=False)

    # Convertir booleanos a int para que XGBoost los digiera sin problemas
    bool_cols = df_clients.select_dtypes(include='bool').columns.tolist()
    if bool_cols:
        df_clients[bool_cols] = df_clients[bool_cols].astype(int)

    # --- 3. Agregar movimientos por CLIENTE_ID x MES ---
    print("[>] Agregando movimientos por cliente y mes...")
    df_monthly = aggregate_monthly(df_abt)
    print(f"    Tablon mensual: {df_monthly.shape[0]:,} filas x {df_monthly.shape[1]} columnas.")

    # --- 4. Merge con variables de cliente ---
    print("[>] Enriqueciendo con perfil de cliente...")
    df_enriquecido = pd.merge(df_monthly, df_clients, on=['CLIENTE_ID', 'MES'], how='left')
    print(f"    Tras merge: {df_enriquecido.shape[0]:,} filas x {df_enriquecido.shape[1]} columnas.")

    # --- 5. Features temporales y ratios financieros ---
    print("[>] Generando features temporales y ratios...")
    df_con_tiempo = create_time_features(df_enriquecido)

    # --- 6. Lag features y targets ---
    print("[>] Generando lag features y targets...")
    df_entrenamiento, df_futuro = create_lag_features(df_con_tiempo)

    # --- 6.5 Limpieza de features con correlacion < 0.02 (ruido) ---
    cols_ruido = [
        'CAT_CONSUMO_BASICO_IN', 'CAT_OCIO_IN', 'CAT_SUMINISTROS_IN', 'CAT_TRANSPORTE_IN', # Nadie ingresa por esto
        'RATIO_ING_GAS', 'RATIO_LAG1',                                                     # Ratios redundantes
        'CAT_SE007', 'TOTAL_SEGUROS', 'RESTO_PASIVO_DMK_CT'                                # Client vars sin impacto
    ]
    cols_drop = [c for c in cols_ruido if c in df_entrenamiento.columns]
    
    if cols_drop:
        print(f"[>] Eliminando {len(cols_drop)} features de baja correlacion (ruido)...")
        df_entrenamiento = df_entrenamiento.drop(columns=cols_drop)
        df_futuro = df_futuro.drop(columns=cols_drop)

    print(f"    df_entrenamiento: {df_entrenamiento.shape[0]:,} filas (meses 9-11).")
    print(f"    df_futuro:        {df_futuro.shape[0]:,} filas (mes 12 -> sin target).")

    # --- 7. Persistencia ---
    output_train = processed_path / config['paths']['files']['featured']
    df_entrenamiento.to_csv(output_train, index=False)
    print(f"[OK] ABT_featured.csv guardado en: {output_train}")

    output_future = processed_path / 'ABT_futuro.csv'
    df_futuro.to_csv(output_future, index=False)
    print(f"[OK] ABT_futuro.csv  guardado en: {output_future}")

    # Resumen de columnas del tablon final
    print(f"\nColumnas del tablon de entrenamiento ({df_entrenamiento.shape[1]} total):")
    print([c for c in df_entrenamiento.columns])


if __name__ == "__main__":
    run_features_pipeline()