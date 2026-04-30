import pandas as pd
import numpy as np
from pathlib import Path
from src.utils import load_config


# ---------------------------------------------------------------------------
# Columnas de perfil de cliente (datos bancarios DMK).
# Se cargan desde clientes_vip_para_merge.csv y se unen al tablón mensual.
# ---------------------------------------------------------------------------
COLS_PERFIL_CLIENTE = [
    'AMBITO_CLIENTE', 'MESES_ANTIGUEDAD_CLIENTE',
    'VISTA_DMK_CT', 'PLAZO_DMK_CT', 'FONDOS_DMK_CT', 'PLANES_DMK_CT',
    'VALORES_DMK_CT', 'SEGUROS_AHORRO_DMK_CT', 'CLIENTE_DMK_CT',
    'ACTIVO_DMK_CT', 'FB_DMK_CT', 'TARJERTAS_DMK_CT', 'PASIVO_DMK_CT',
    'RESTO_PASIVO_DMK_CT', 'TJCREDITO', 'TJDEBITO', 'IN_DIGITAL',
    'TRIAD_LIMITE_PP', 'TRIAD_LIMITE_TJ',
    'CAT_SE002', 'CAT_SE004', 'CAT_SE005', 'CAT_SE007', 'TOTAL_SEGUROS',
]


# ---------------------------------------------------------------------------
# A) Agregación mensual por cliente
# ---------------------------------------------------------------------------
def aggregate_monthly(df):
    """
    Transforma el DataFrame de transacciones individuales (nivel fila)
    en un tablón analítico mensual (nivel CLIENTE_ID × MES).

    Genera tres bloques de columnas:
      A) CAT_*_IN  → dinero que entra (ingresos) por macrocategoría y mes
      B) CAT_*_OUT → dinero que sale  (gastos)   por macrocategoría y mes (en positivo)
      C) Totales   → TOTAL_INGRESOS_MES, TOTAL_GASTOS_MES, TOTAL_MOVIMIENTOS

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

    # Separar ingresos (positivos) y gastos (negativos, pasados a positivo)
    df['ingreso_num'] = df['importe_cantidad_clean'].apply(lambda x: x if x > 0 else 0)
    df['gasto_num']   = df['importe_cantidad_clean'].apply(lambda x: abs(x) if x < 0 else 0)

    # Pivot de ingresos por categoría
    df_in = df.pivot_table(
        index=['CLIENTE_ID', 'MES'],
        columns='CAT_AGRUPADA',
        values='ingreso_num',
        aggfunc='sum',
        fill_value=0
    )
    df_in.columns = [str(c) + '_IN' for c in df_in.columns]
    df_in = df_in.reset_index()

    # Pivot de gastos por categoría
    df_out = df.pivot_table(
        index=['CLIENTE_ID', 'MES'],
        columns='CAT_AGRUPADA',
        values='gasto_num',
        aggfunc='sum',
        fill_value=0
    )
    df_out.columns = [str(c) + '_OUT' for c in df_out.columns]
    df_out = df_out.reset_index()

    # Totales mensuales
    totales = df.groupby(['CLIENTE_ID', 'MES']).agg(
        TOTAL_INGRESOS_MES=('ingreso_num', 'sum'),
        TOTAL_GASTOS_MES=('gasto_num', 'sum'),
        TOTAL_MOVIMIENTOS=('importe_cantidad_clean', 'count')
    ).reset_index()

    # Unión de los tres bloques
    df_monthly = pd.merge(df_in, df_out, on=['CLIENTE_ID', 'MES'])
    df_monthly = pd.merge(df_monthly, totales, on=['CLIENTE_ID', 'MES'])

    return df_monthly


# ---------------------------------------------------------------------------
# B) Variables temporales y ratios financieros mensuales
# ---------------------------------------------------------------------------
def create_time_features(df):
    """
    Añade variables de comportamiento financiero mensual y el identificador
    de año relativo del dataset.

    Nuevas columnas generadas:
    ANIO               → año relativo del dataset (2 = segundo año).
                           Permite concatenar datasets de distintos años
                           sin perder la referencia temporal.
      BALANCE_NETO       → TOTAL_INGRESOS_MES − TOTAL_GASTOS_MES
      RATIO_ING_GAS      → TOTAL_INGRESOS_MES / (TOTAL_GASTOS_MES + 1)
      TASA_USO_CREDITO   → proporción del dinero que pasa por crédito vs total.

    Parameters
    ----------
    df : pd.DataFrame
        Tablón mensual con columnas CLIENTE_ID, MES, TOTAL_INGRESOS_MES,
        TOTAL_GASTOS_MES y columnas CAT_*_IN/OUT.

    Returns
    -------
    pd.DataFrame
        Mismo tablón con nuevas columnas.
    """
    df = df.copy()

    # Con el ABT limpio, MES llega como índice secuencial 1..24.
    # Lo convertimos a año/mes calendario del dataset para que el modelo
    # pueda aprender estacionalidad y para mantener coherencia con ABT_final.
    mes_secuencial = df['MES'].astype(int)
    df['ANIO'] = ((mes_secuencial - 1) // 12) + 1
    df['MES_IDX'] = mes_secuencial
    df['MES'] = ((mes_secuencial - 1) % 12) + 1

    # Ratios financieros mensuales
    df['BALANCE_NETO']  = df['TOTAL_INGRESOS_MES'] - df['TOTAL_GASTOS_MES']
    df['RATIO_ING_GAS'] = df['TOTAL_INGRESOS_MES'] / (df['TOTAL_GASTOS_MES'] + 1)

    # Estacionalidad mensual codificada en seno/coseno
    mes_radians = 2 * np.pi * (df['MES'].astype(float) - 1.0) / 12.0
    df['MES_SIN'] = np.sin(mes_radians)
    df['MES_COS'] = np.cos(mes_radians)

    # Proporción de movimientos de crédito vs total de gasto
    col_credito_out = 'CAT_MOVIMIENTOS_MONETARIOS_OUT'
    if col_credito_out in df.columns:
        df['TASA_USO_CREDITO'] = df[col_credito_out] / (df['TOTAL_GASTOS_MES'] + 1)
    else:
        df['TASA_USO_CREDITO'] = 0.0

    # Señales de tendencia y suavizado por cliente
    df = df.sort_values(['CLIENTE_ID', 'ANIO', 'MES']).reset_index(drop=True)
    grupo = df.groupby('CLIENTE_ID', group_keys=False)

    for col in ['TOTAL_INGRESOS_MES', 'TOTAL_GASTOS_MES', 'BALANCE_NETO']:
        df[f'{col}_DELTA_1M'] = grupo[col].diff().fillna(0.0)
        df[f'{col}_MA_3'] = grupo[col].transform(lambda s: s.rolling(window=3, min_periods=1).mean())
        df[f'{col}_MA_6'] = grupo[col].transform(lambda s: s.rolling(window=6, min_periods=1).mean())

    return df


# ---------------------------------------------------------------------------
# C) Añadir TARGET: ingresos y gastos del mes siguiente (NaN en mes 12)
# ---------------------------------------------------------------------------
def add_next_month_target(df):
    """
    Para cada fila (CLIENTE_ID, MES), añade como target los valores del mes
    inmediatamente siguiente del mismo cliente (shift -1 dentro del grupo).

    El mes 12 (último mes) tendrá NaN en ambas columnas de target, lo cual
    indica que no hay mes siguiente conocido en los datos históricos.
    El código de entrenamiento del LSTM se encargará de gestionar estos NaN
    (ignorarlos o usarlos como set de inferencia de enero).

    Parameters
    ----------
    df : pd.DataFrame
        Tablón mensual ordenado por CLIENTE_ID, MES.

    Returns
    -------
    pd.DataFrame
        Mismo tablón con dos columnas nuevas al final:
        TARGET_INGRESOS_PROX_MES, TARGET_GASTOS_PROX_MES.
    """
    df = df.sort_values(['CLIENTE_ID', 'MES']).copy()

    df['TARGET_INGRESOS_PROX_MES'] = (
        df.groupby('CLIENTE_ID')['TOTAL_INGRESOS_MES'].shift(-1)
    )
    df['TARGET_GASTOS_PROX_MES'] = (
        df.groupby('CLIENTE_ID')['TOTAL_GASTOS_MES'].shift(-1)
    )

    return df


# ---------------------------------------------------------------------------
# D) Pipeline principal de features
# ---------------------------------------------------------------------------
def run_features_pipeline():
    """
    Pipeline de ingeniería de características para LSTM.

    Produce un único fichero con todos los clientes y todos los meses:
      ABT_featured_train.csv

    Pasos:
      1. Carga ABT_cleaned.csv
      2. Carga perfil de cliente (clientes_vip_para_merge.csv)
      3. Agrega movimientos por CLIENTE_ID × MES  → 1 fila por cliente-mes
      4. Añade features temporales y ratios financieros
      5. Merge con perfil de cliente (nivel CLIENTE_ID × MES)
      6. Filtra solo clientes con los 4 meses completos (9, 10, 11, 12)
      7. Añade TARGET_INGRESOS_PROX_MES y TARGET_GASTOS_PROX_MES via shift(-1)
         (NaN en mes 12, que no tiene mes siguiente en los datos)
      8. Ordena por CLIENTE_ID, MES y guarda el CSV final

    Formato de salida (LSTM-ready):
      CLIENTE_ID | AÑO | MES | [features...] | TARGET_INGRESOS_PROX_MES | TARGET_GASTOS_PROX_MES
         C001    |  2  |  9  |    ...        |         1200.0           |         850.0
         C001    |  2  | 10  |    ...        |         1350.0           |         920.0
         C001    |  2  | 11  |    ...        |         1100.0           |         780.0
         C001    |  2  | 12  |    ...        |          NaN             |          NaN

    El split train/test y la construcción de tensores se hacen en el
    script de entrenamiento del modelo LSTM.
    """
    config = load_config()
    processed_path = Path(config['paths']['processed_data'])

    # ── Cargar ABT limpio ────────────────────────────────────────────────────
    input_file = processed_path / config['paths']['files']['cleaned']
    print(f"[>] Cargando ABT limpio desde: {input_file}")
    df_abt = pd.read_csv(input_file, low_memory=False)
    print(f"    {len(df_abt):,} filas x {df_abt.shape[1]} columnas.")

    # Verificar columnas mínimas necesarias
    cols_requeridas = {'CLIENTE_ID', 'MES', 'importe_cantidad_clean', 'CAT_AGRUPADA'}
    if not cols_requeridas.issubset(df_abt.columns):
        raise ValueError(
            f"Faltan columnas en ABT_cleaned. Requeridas: {cols_requeridas}. "
            f"Presentes: {set(df_abt.columns)}"
        )

    # ── Cargar perfil de cliente ─────────────────────────────────────────────
    vip_file = processed_path / config['paths']['files']['clients_vip']
    print(f"[>] Cargando perfil de clientes desde: {vip_file}")
    df_clients = pd.read_csv(vip_file, low_memory=False)

    # Convertir booleanos a int
    bool_cols = df_clients.select_dtypes(include='bool').columns.tolist()
    if bool_cols:
        df_clients[bool_cols] = df_clients[bool_cols].astype(int)

    # ── Agregar movimientos por CLIENTE_ID × MES ─────────────────────────────
    print("[>] Agregando movimientos por cliente y mes...")
    df_monthly = aggregate_monthly(df_abt)
    print(f"    Tablón mensual: {df_monthly.shape[0]:,} filas x {df_monthly.shape[1]} columnas.")

    # ── Features temporales y ratios ─────────────────────────────────────────
    print("[>] Generando features temporales y ratios financieros...")
    df_monthly = create_time_features(df_monthly)

    # ── Merge con perfil de cliente (nivel CLIENTE_ID × MES) ─────────────────
    print("[>] Enriqueciendo con perfil de cliente...")
    df_monthly = pd.merge(df_monthly, df_clients, on=['CLIENTE_ID', 'MES'], how='left')
    print(f"    Tras merge: {df_monthly.shape[0]:,} filas x {df_monthly.shape[1]} columnas.")

    # ── Filtrar solo clientes con los 24 meses completos ─────────────────────
    conteo = df_monthly.groupby('CLIENTE_ID')['MES'].nunique()
    ids_completos = conteo[conteo == 24].index
    df_monthly = df_monthly[df_monthly['CLIENTE_ID'].isin(ids_completos)].copy()
    n_clientes = len(ids_completos)
    print(f"    Clientes con 24 meses completos: {n_clientes:,} "
          f"-> {df_monthly.shape[0]:,} filas.")

    # ── Añadir targets (ingresos y gastos del mes siguiente) ─────────────────
    print("[>] Calculando targets (mes siguiente por cliente)...")
    df_monthly = add_next_month_target(df_monthly)
    n_con_target = df_monthly['TARGET_INGRESOS_PROX_MES'].notna().sum()
    print(f"    Filas con target: {n_con_target:,}  |  "
          f"Filas sin target (mes 12): {df_monthly['TARGET_INGRESOS_PROX_MES'].isna().sum():,}")

    # ── Ordenar y guardar el dataset único ───────────────────────────────────
    df_monthly = df_monthly.sort_values(['CLIENTE_ID', 'MES']).reset_index(drop=True)

    # Reordenar columnas: CLIENTE_ID | AÑO | MES | features... | targets...
    target_cs = [c for c in df_monthly.columns if c.startswith('TARGET_')]
    resto_cs  = [c for c in df_monthly.columns
                 if c not in ('CLIENTE_ID', 'ANIO', 'MES') and c not in target_cs]
    df_monthly = df_monthly[['CLIENTE_ID', 'ANIO', 'MES'] + resto_cs + target_cs]

    out_file = processed_path / config['paths']['files']['featured']
    df_monthly.to_csv(out_file, index=False)
    print(f"[OK] Dataset guardado en: {out_file}")
    print(f"     {df_monthly.shape[0]:,} filas  |  {df_monthly.shape[1]} columnas  "
          f"|  {n_clientes:,} clientes  |  4 meses por cliente")

    # ── Resumen de columnas ───────────────────────────────────────────────────
    print(f"\nColumnas ({df_monthly.shape[1]} total):")
    print(list(df_monthly.columns))


if __name__ == "__main__":
    run_features_pipeline()