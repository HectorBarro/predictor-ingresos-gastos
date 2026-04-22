import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.utils import load_config


# ---------------------------------------------------------------------------
# Columnas de perfil de cliente: provienen de datos bancarios DMK y no
# varían mes a mes de forma comportamental. Se toman del mes más reciente
# (M3) en lugar de replicarse × 3.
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
# Paso 3: Ventana deslizante 3 meses → predice mes 4
# ---------------------------------------------------------------------------
def create_rolling_window_dataset(df_monthly):
    """
    Transforma el tablón mensual (4 meses por cliente) en un dataset de
    ventana deslizante donde cada fila agrupa 3 meses consecutivos de
    historial real y el target es el mes inmediatamente siguiente.

    Con datos de sept-dic (meses 9-12):
      Entrenamiento : ventana [sep(9), oct(10), nov(11)] → target = dic(12)
      Futuro/inferencia: ventana [oct(10), nov(11), dic(12)] → predice ene(1)

    Cada columna comportamental se triplica con prefijo de posición:
      M1_* → mes más antiguo de la ventana (T-3)
      M2_* → mes intermedio de la ventana   (T-2)
      M3_* → mes más reciente de la ventana  (T-1)

    Las columnas de perfil de cliente (DMK, flags bancarios, etc.) se toman
    una sola vez del mes más reciente (M3) ya que no son comportamentales.

    Además se calculan 8 features derivadas de tendencia y dispersión:
      TENDENCIA_ING, TENDENCIA_GAS, TENDENCIA_BAL
      MEDIA_ING_3M,  MEDIA_GAS_3M
      MAX_ING_3M,    MAX_GAS_3M
      STD_ING_3M,    STD_GAS_3M

    Parameters
    ----------
    df_monthly : pd.DataFrame
        Tablón mensual enriquecido (salida de create_time_features).
        Debe contener 4 meses por cliente (9, 10, 11, 12).

    Returns
    -------
    df_entrenamiento : pd.DataFrame
        Una fila por cliente. Ventana [M1=sep, M2=oct, M3=nov] con
        TARGET = valores reales de dic. Listo para entrenar XGBoost.
    df_futuro : pd.DataFrame
        Una fila por cliente. Ventana [M1=oct, M2=nov, M3=dic] sin TARGET.
        Listo para generar predicciones de enero que se pasan al LLM.
    """
    COLS_EXCLUIR_FILA = {'CLIENTE_ID', 'MES',
                         'TARGET_INGRESOS_PROX_MES', 'TARGET_GASTOS_PROX_MES'}

    # Columnas de perfil → solo 1 copia (del mes M3, el más reciente)
    cols_perfil = [c for c in df_monthly.columns if c in COLS_PERFIL_CLIENTE]

    # Columnas comportamentales → se replican ×3 con prefijo M1_, M2_, M3_
    cols_comportamiento = [
        c for c in df_monthly.columns
        if c not in COLS_EXCLUIR_FILA and c not in cols_perfil
    ]

    df = df_monthly.sort_values(['CLIENTE_ID', 'MES']).copy()

    rows_train  = []
    rows_futuro = []

    for cliente_id, grupo in df.groupby('CLIENTE_ID'):
        meses = sorted(grupo['MES'].tolist())

        # Necesitamos exactamente 4 meses para tener ventana de 3 + target
        if len(meses) < 4:
            continue

        m = {mes: grupo[grupo['MES'] == mes].iloc[0] for mes in meses}
        m1, m2, m3, m4 = m[meses[0]], m[meses[1]], m[meses[2]], m[meses[3]]

        def _construir_fila(ma, mb, mc, target_row=None):
            """Construye una fila de ventana con prefijos M1_, M2_, M3_."""
            fila = {'CLIENTE_ID': cliente_id}

            # --- Comportamiento de los 3 meses ---
            for col in cols_comportamiento:
                fila[f'M1_{col}'] = ma[col] if col in ma.index else 0
                fila[f'M2_{col}'] = mb[col] if col in mb.index else 0
                fila[f'M3_{col}'] = mc[col] if col in mc.index else 0

            # --- Perfil de cliente (del mes más reciente = MC) ---
            for col in cols_perfil:
                fila[col] = mc[col] if col in mc.index else 0

            # --- Features derivadas de tendencia y dispersión ---
            ing = [ma['TOTAL_INGRESOS_MES'], mb['TOTAL_INGRESOS_MES'], mc['TOTAL_INGRESOS_MES']]
            gas = [ma['TOTAL_GASTOS_MES'],   mb['TOTAL_GASTOS_MES'],   mc['TOTAL_GASTOS_MES']]
            bal_a = ma['TOTAL_INGRESOS_MES'] - ma['TOTAL_GASTOS_MES']
            bal_c = mc['TOTAL_INGRESOS_MES'] - mc['TOTAL_GASTOS_MES']

            fila['TENDENCIA_ING'] = ing[2] - ing[0]          # ¿Subiendo o bajando ingresos?
            fila['TENDENCIA_GAS'] = gas[2] - gas[0]          # ¿Subiendo o bajando gastos?
            fila['TENDENCIA_BAL'] = bal_c - bal_a             # ¿Mejorando o empeorando el balance?
            fila['MEDIA_ING_3M']  = np.mean(ing)             # Nivel medio de ingresos
            fila['MEDIA_GAS_3M']  = np.mean(gas)             # Nivel medio de gastos
            fila['MAX_ING_3M']    = np.max(ing)              # Pico de ingresos en la ventana
            fila['MAX_GAS_3M']    = np.max(gas)              # Pico de gastos en la ventana
            fila['STD_ING_3M']    = np.std(ing)              # Volatilidad de ingresos
            fila['STD_GAS_3M']    = np.std(gas)              # Volatilidad de gastos

            # --- Target (solo en entrenamiento) ---
            if target_row is not None:
                fila['TARGET_INGRESOS_PROX_MES'] = target_row['TOTAL_INGRESOS_MES']
                fila['TARGET_GASTOS_PROX_MES']   = target_row['TOTAL_GASTOS_MES']

            return fila

        # Ventana de entrenamiento: [sep, oct, nov] → target dic
        rows_train.append(_construir_fila(m1, m2, m3, target_row=m4))

        # Ventana de inferencia: [oct, nov, dic] → predice ene (sin target)
        rows_futuro.append(_construir_fila(m2, m3, m4, target_row=None))

    df_entrenamiento = pd.DataFrame(rows_train)
    df_futuro        = pd.DataFrame(rows_futuro)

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
      5. Ventana deslizante 3→4: construye 1 fila por cliente con M1_/M2_/M3_
      6. Elimina features de bajo impacto (ruido)
      7. Split 80/20 y persiste:
           ABT_featured_train.csv → entrenamiento (80% de clientes)
           ABT_featured_test.csv  → evaluación   (20% de clientes)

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

    # --- 6. Ventana deslizante 3 meses → predice mes 4 ---
    print("[>] Construyendo dataset de ventana deslizante (3 meses -> predice mes 4)...")
    df_entrenamiento, df_futuro = create_rolling_window_dataset(df_con_tiempo)

    # --- 6.5 Eliminar columnas de perfil de cliente sin impacto predictivo ---
    # (identificadas previamente con correlacion < 0.02 con los targets)
    # Ahora los prefijos M1_/M2_/M3_ aplican solo a columnas comportamentales,
    # por lo que el ruido de perfil se elimina directamente por nombre.
    cols_ruido_perfil = ['CAT_SE007', 'TOTAL_SEGUROS', 'RESTO_PASIVO_DMK_CT']
    # Columnas comportamentales de baja correlacion → eliminar las 3 versiones (M1, M2, M3)
    cols_ruido_comportamiento = [
        'CAT_CONSUMO_BASICO_IN', 'CAT_OCIO_IN',
        'CAT_SUMINISTROS_IN', 'CAT_TRANSPORTE_IN',
        'RATIO_ING_GAS',
    ]
    cols_ruido_expandidas = [
        f'{prefijo}_{col}'
        for prefijo in ('M1', 'M2', 'M3')
        for col in cols_ruido_comportamiento
    ]
    cols_drop = [
        c for c in (cols_ruido_perfil + cols_ruido_expandidas)
        if c in df_entrenamiento.columns
    ]
    if cols_drop:
        print(f"[>] Eliminando {len(cols_drop)} features de baja correlacion (ruido)...")
        df_entrenamiento = df_entrenamiento.drop(columns=cols_drop)
        df_futuro        = df_futuro.drop(
            columns=[c for c in cols_drop if c in df_futuro.columns]
        )

    print(f"    Total clientes con ventana completa: {df_entrenamiento.shape[0]:,} "
          f"(ventana sep-oct-nov -> target dic).")

    # --- 7. Split train / test (80/20 por cliente) ---
    test_size    = config.get('ml', {}).get('test_size', 0.2)
    random_state = config.get('ml', {}).get('random_state', 42)
    df_train, df_test = train_test_split(
        df_entrenamiento,
        test_size=test_size,
        random_state=random_state,
    )
    print(f"    Split -> train: {len(df_train):,} clientes | test: {len(df_test):,} clientes")

    # --- 8. Persistencia: tres ficheros ---
    out_train  = processed_path / config['paths']['files']['featured_train']
    out_test   = processed_path / config['paths']['files']['featured_test']
    out_futuro = processed_path / config['paths']['files']['featured_futuro']

    df_train.to_csv(out_train, index=False)
    print(f"[OK] ABT_featured_train.csv  guardado en: {out_train}")

    df_test.to_csv(out_test, index=False)
    print(f"[OK] ABT_featured_test.csv   guardado en: {out_test}")

    # Dataset de inferencia real: TODOS los clientes con ventana [Oct, Nov, Dic]
    # → el que usa advisor_engine e interface para predecir Enero
    df_futuro.to_csv(out_futuro, index=False)
    print(f"[OK] ABT_featured_futuro.csv guardado en: {out_futuro}  ({len(df_futuro):,} clientes)")

    # Resumen de columnas
    print(f"\nColumnas del tablon ({df_train.shape[1]} total):")
    print([c for c in df_train.columns])


if __name__ == "__main__":
    run_features_pipeline()