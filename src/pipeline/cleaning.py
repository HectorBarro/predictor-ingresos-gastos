import pandas as pd
from pathlib import Path
from src.utils import load_config


# ---------------------------------------------------------------------------
# Función auxiliar: mapear día relativo (1-115) al mes real (9-12)
# ---------------------------------------------------------------------------
def asignar_mes(dia):
    """
    Convierte el número de día relativo (1-115) al mes del calendario (9-12).
      días  1-30  → septiembre (9)
      días 31-60  → octubre    (10)
      días 61-90  → noviembre  (11)
      días 91+    → diciembre  (12)
    """
    if dia <= 30:
        return 9
    elif dia <= 60:
        return 10
    elif dia <= 90:
        return 11
    else:
        return 12


# ---------------------------------------------------------------------------
# Función auxiliar: asignar categoría agrupada
# ---------------------------------------------------------------------------
def agrupar_final(desc):
    """
    Clasifica cada transacción en una de las 10 macrocategorías de negocio.
    """
    desc = str(desc).lower()

    if any(x in desc for x in [
        'nmina', 'nomina', 'retribuci', 'salarios', 'pension',
        'desempleo', 'ordinarios', 'seguridad social'
    ]):
        return 'CAT_INGRESOS_FIJOS'

    if any(x in desc for x in [
        'otros ingresos', 'venta por tpv', 'ingreso alquiler', 'ingreso en efectivo'
    ]):
        return 'CAT_INGRESOS_VARIABLES'

    if any(x in desc for x in [
        'alquiler', 'hipoteca', 'prstamos', 'prestamos', 'financiaci',
        'capital', 'seguro', 'bancarios', 'comisiones', 'mobiliario',
        'reparaciones', 'vivienda', 'cuota', 'asesores', 'intereses'
    ]):
        return 'CAT_VIVIENDA_FINANZAS'

    if any(x in desc for x in [
        'adsl', 'telfono', 'telefono', 'telfonos', 'comunicaciones',
        'electricidad', 'gas natural', 'luz', 'agua', 'tv'
    ]):
        return 'CAT_SUMINISTROS'

    if any(x in desc for x in [
        'supermercado', 'comestibles', 'alimentacin', 'farmacia',
        'hospital', 'consultas', 'bazares', 'puericultura',
        'juguetes', 'animales'
    ]):
        return 'CAT_CONSUMO_BASICO'

    if any(x in desc for x in [
        'peaje', 'parking', 'taxi', 'transporte', 'combustible',
        'tren', 'avin'
    ]):
        return 'CAT_TRANSPORTE'

    if any(x in desc for x in [
        'traspaso', 'transferencia', 'efectivo', 'liquidacin tarjeta',
        'tarjeta', 'prepago'
    ]):
        return 'CAT_MOVIMIENTOS_MONETARIOS'

    if any(x in desc for x in [
        'restaurante', 'ropa', 'musica', 'video', 'belleza', 'loteria',
        'regalos', 'celebraciones', 'electronica', 'electrodomsticos',
        'informtica', 'personal', 'ocio', 'viaje', 'apuesta', 'hotel',
        'deportes', 'cine', 'teatro', 'conciertos', 'libros',
        'revistas', 'suscripciones', 'cultura'
    ]):
        return 'CAT_OCIO'

    if any(x in desc for x in [
        'mercader', 'aprovisionamiento', 'tributos', 'tasas',
        'impuestos', 'facturas y recibos'
    ]):
        return 'CAT_NEGOCIO'

    if any(x in desc for x in ['no_categorizado', 'no_disponible', 'otros']):
        return 'CAT_NO_CATEGORIZADO'

    return 'CAT_RESTO'


# ---------------------------------------------------------------------------
# Pipeline de limpieza de clientes (desde el fichero bruto)
# ---------------------------------------------------------------------------
def clean_clients(df_raw, valid_ids=None):
    """
    Procesa el fichero bruto DATOS_CLIENTE_USC.txt y genera el perfil de
    cliente limpio equivalente a clientes_vip_para_merge.csv del notebook 01.

    Pasos:
      1. Filtrar solo meses 9, 10, 11, 12 (columna FECHA ya es el número de mes)
      2. Filtrar clientes con los 4 meses completos
      3. Imputar nulos de IN_DIGITAL por moda del cliente
      4. Imputar nulos de columnas NUM_SEG_* con 0
      5. Crear columnas CAT_SE* (flags booleanos desde NIVEL3)
      6. Crear TOTAL_SEGUROS (suma de todas las columnas NUM_SEG_*)
      7. Seleccionar solo las columnas que se usarán en el ABT
      8. Renombrar FECHA -> MES

    Parameters
    ----------
    df_raw : pd.DataFrame
        DataFrame bruto del fichero DATOS_CLIENTE_USC.txt.
    valid_ids : list or None
        Si se proporciona, filtra solo estos CLIENTE_ID.

    Returns
    -------
    pd.DataFrame
        Perfil de cliente limpio a nivel CLIENTE_ID x MES.
    """
    df = df_raw.copy()

    # 1. Filtrar solo meses 9-12 (FECHA es directamente el numero de mes)
    df = df[df['FECHA'].isin([9, 10, 11, 12])].copy()

    # 2. Filtrar clientes con los 4 meses completos
    conteo_meses = df.groupby('CLIENTE_ID')['FECHA'].nunique()
    ids_completos = conteo_meses[conteo_meses == 4].index
    df = df[df['CLIENTE_ID'].isin(ids_completos)].copy()

    # Si se pasa una lista adicional de IDs validos, intersectamos
    if valid_ids is not None:
        df = df[df['CLIENTE_ID'].isin(valid_ids)].copy()

    # 3. Imputar IN_DIGITAL por moda del cliente (1 nulo en toda la muestra)
    df['IN_DIGITAL'] = df.groupby('CLIENTE_ID')['IN_DIGITAL'].transform(
        lambda x: x.fillna(x.mode()[0] if not x.mode().empty else 0)
    )

    # 4. Imputar NUM_SEG_* nulos con 0 (NaN significa que no tiene ese seguro)
    cols_seguros = [c for c in df.columns if c.startswith('NUM_SEG_')]
    df[cols_seguros] = df[cols_seguros].fillna(0).astype(int)

    # 5. Crear flags CAT_SE* desde NIVEL3
    # NIVEL3 contiene valores como 'SE002', 'SE004', 'SE005', 'SE007'
    df['CAT_SE002'] = (df['NIVEL3'] == 'SE002').astype(int)
    df['CAT_SE004'] = (df['NIVEL3'] == 'SE004').astype(int)
    df['CAT_SE005'] = (df['NIVEL3'] == 'SE005').astype(int)
    df['CAT_SE007'] = (df['NIVEL3'] == 'SE007').astype(int)

    # 6. TOTAL_SEGUROS: numero total de seguros de cualquier tipo
    df['TOTAL_SEGUROS'] = df[cols_seguros].sum(axis=1)

    # 7. Seleccionar columnas relevantes para el ABT (igual que clientes_vip)
    cols_seleccionadas = [
        'CLIENTE_ID', 'FECHA',
        'AMBITO_CLIENTE', 'MESES_ANTIGUEDAD_CLIENTE',
        'VISTA_DMK_CT', 'PLAZO_DMK_CT', 'FONDOS_DMK_CT', 'PLANES_DMK_CT',
        'VALORES_DMK_CT', 'SEGUROS_AHORRO_DMK_CT', 'CLIENTE_DMK_CT',
        'ACTIVO_DMK_CT', 'FB_DMK_CT', 'TARJERTAS_DMK_CT', 'PASIVO_DMK_CT',
        'RESTO_PASIVO_DMK_CT', 'TJCREDITO', 'TJDEBITO', 'IN_DIGITAL',
        'TRIAD_LIMITE_PP', 'TRIAD_LIMITE_TJ',
        'CAT_SE002', 'CAT_SE004', 'CAT_SE005', 'CAT_SE007', 'TOTAL_SEGUROS'
    ]
    df = df[cols_seleccionadas].copy()

    # 8. Renombrar FECHA -> MES para consistencia con el resto del pipeline
    df = df.rename(columns={'FECHA': 'MES'})

    return df


# ---------------------------------------------------------------------------
# Pipeline de limpieza de movimientos
# ---------------------------------------------------------------------------
def clean_movements(df_raw, valid_ids=None, q_low=0.001, q_high=0.999):
    """
    Limpieza completa del archivo MOVIMIENTOS_CUENTA_TARJETA_USC.txt.
    """
    df = df_raw.copy()

    # 1. Filtrar clientes con historial completo de 4 meses
    if valid_ids is not None:
        df = df[df['CLIENTE_ID'].isin(valid_ids)]

    # 2. Eliminar filas 100% duplicadas
    df = df.drop_duplicates()

    # 3. Drop de fechaValor (redundante con fechaContable)
    if 'fechaValor' in df.columns:
        df = df.drop(columns=['fechaValor'])

    # 4. Normalizar texto en columnas categoricas
    cols_texto = [
        'infoCateg_descripcionCategoria', 'infoCateg_marcaComercial',
        'infoCateg_sector', 'infoCateg_provincia', 'codigoPais',
        'infoCateg_tipoPago', 'ORIGEN_MOVIMIENTO'
    ]
    for col in cols_texto:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.strip()

    # 5. Convertir importe_cantidad a numerico; drop de filas con NaN
    df['importe_cantidad'] = pd.to_numeric(df['importe_cantidad'], errors='coerce')
    df = df.dropna(subset=['importe_cantidad'])

    # 6. Eliminar transacciones con importe == 0
    df = df[df['importe_cantidad'] != 0]

    # 7. Reemplazar "?" por NaN
    df = df.replace('?', pd.NA)
    for col in cols_texto:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.strip()
            df.loc[df[col] == 'nan', col] = pd.NA

    # 8. Imputar CERCA_AEROPUERTO por moda de provincia; fallback 0
    if 'CERCA_AEROPUERTO' in df.columns and 'infoCateg_provincia' in df.columns:
        df['CERCA_AEROPUERTO'] = df.groupby('infoCateg_provincia')['CERCA_AEROPUERTO'].transform(
            lambda x: x.fillna(x.mode()[0] if not x.mode().empty else 0)
        ).fillna(0)

    # 9. Drop codigoPais (84% nulos)
    if 'codigoPais' in df.columns:
        df = df.drop(columns=['codigoPais'])

    # 10. Rescatar infoCateg_descripcionCategoria nula con infoCateg_sector
    if 'infoCateg_sector' in df.columns:
        df['infoCateg_descripcionCategoria'] = df['infoCateg_descripcionCategoria'].fillna(
            df['infoCateg_sector']
        )
    df['infoCateg_descripcionCategoria'] = df['infoCateg_descripcionCategoria'].fillna('no_categorizado')

    # 11. Imputar resto de categoricas con 'no_disponible'
    cols_cat_impute = [
        'infoCateg_sector', 'infoCateg_marcaComercial',
        'infoCateg_provincia', 'infoCateg_tipoPago'
    ]
    for col in cols_cat_impute:
        if col in df.columns:
            df[col] = df[col].fillna('no_disponible')

    # 12. Capping de outliers
    limite_bajo = df['importe_cantidad'].quantile(q_low)
    limite_alto = df['importe_cantidad'].quantile(q_high)
    df['importe_cantidad_clean'] = df['importe_cantidad'].clip(
        lower=limite_bajo, upper=limite_alto
    )

    # 13. Eliminar transacciones no EUR
    if 'importe_divisa' in df.columns:
        df = df[df['importe_divisa'].str.upper() == 'EUR']

    # 14. Drop de importe_divisa (constante tras el filtro)
    if 'importe_divisa' in df.columns:
        df = df.drop(columns=['importe_divisa'])

    # 15. Drop de infoCateg_sector
    if 'infoCateg_sector' in df.columns:
        df = df.drop(columns=['infoCateg_sector'])

    # 16. Mapear fechaContable (dia relativo 1-115) al mes (9-12)
    df['MES'] = df['fechaContable'].apply(asignar_mes)

    # 17. Drop de fechaContable
    df = df.drop(columns=['fechaContable'])

    # 18. Codificar ORIGEN_MOVIMIENTO: credito -> 1, cuenta -> 0
    df['ORIGEN_MOVIMIENTO'] = df['ORIGEN_MOVIMIENTO'].apply(
        lambda x: 1 if str(x).lower() == 'credito' else 0
    )

    # 19. Asignar macrocategoria de negocio
    df['CAT_AGRUPADA'] = df['infoCateg_descripcionCategoria'].apply(agrupar_final)

    # Ordenar columnas finales
    cols_orden = [
        'CLIENTE_ID', 'MES', 'importe_cantidad', 'importe_cantidad_clean',
        'CAT_AGRUPADA', 'infoCateg_descripcionCategoria', 'infoCateg_marcaComercial',
        'infoCateg_provincia', 'infoCateg_tipoPago',
        'CERCA_AEROPUERTO', 'ORIGEN_MOVIMIENTO'
    ]
    cols_presentes = [c for c in cols_orden if c in df.columns]
    df = df[cols_presentes]

    return df


# ---------------------------------------------------------------------------
# Creación del ABT
# ---------------------------------------------------------------------------
def create_abt(df_clients, df_movements):
    """
    Une movimientos limpios con el perfil de cliente (nivel CLIENTE_ID x MES).
    """
    df_abt = pd.merge(
        df_movements,
        df_clients,
        on=['CLIENTE_ID', 'MES'],
        how='left'
    )
    return df_abt


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------
def run_cleaning_pipeline():
    """
    Pipeline de limpieza completa, auto-contenida desde los ficheros raw:
      1. Carga y limpia DATOS_CLIENTE_USC.txt
         -> Detecta IDs de clientes con 4 meses completos
         -> Genera clientes_vip_para_merge.csv
      2. Carga MOVIMIENTOS_CUENTA_TARJETA_USC.txt
         -> Filtra por clientes validos detectados en paso 1
         -> Limpia movimientos
      3. Guarda clientes_validos_ids.csv (para referencia/auditoria)
      4. Crea el ABT = merge(movimientos_limpios, perfil_cliente)
      5. Guarda ABT_cleaned.csv
    """
    config = load_config()
    raw_path = Path(config['paths']['raw_data'])
    processed_path = Path(config['paths']['processed_data'])
    processed_path.mkdir(parents=True, exist_ok=True)

    sep = config.get('data_format', {}).get('separator', '\t')
    q_low = config.get('cleaning', {}).get('outlier_quantile_low', 0.001)
    q_high = config.get('cleaning', {}).get('outlier_quantile_high', 0.999)

    # --- 1. Cargar y limpiar clientes ---
    print("[>] Cargando y limpiando datos de clientes...")
    clients_file = raw_path / config['paths']['files']['clients']
    df_clients_raw = pd.read_csv(clients_file, sep=sep, low_memory=False)
    print(f"    {len(df_clients_raw):,} filas brutas de clientes cargadas.")

    df_clients = clean_clients(df_clients_raw)
    valid_ids = df_clients['CLIENTE_ID'].unique().tolist()
    print(f"    {len(valid_ids):,} clientes validos con 4 meses completos.")

    # Guardar perfil de clientes para uso en features.py
    vip_path = processed_path / config['paths']['files']['clients_vip']
    df_clients.to_csv(vip_path, index=False)
    print(f"    Perfil de clientes guardado en: {vip_path}")

    # Guardar IDs validos para auditoria
    valid_ids_path = processed_path / config['paths']['files']['valid_ids']
    pd.Series(valid_ids, name='CLIENTE_ID').to_csv(valid_ids_path, index=False)
    print(f"    IDs validos guardados en: {valid_ids_path}")

    # --- 2. Cargar y limpiar movimientos ---
    print("[>] Cargando movimientos brutos...")
    movements_file = raw_path / config['paths']['files']['movements']
    df_movs_raw = pd.read_csv(movements_file, sep=sep, low_memory=False)
    print(f"    {len(df_movs_raw):,} filas cargadas.")

    print("[>] Limpiando movimientos...")
    df_movs_clean = clean_movements(df_movs_raw, valid_ids=valid_ids, q_low=q_low, q_high=q_high)
    print(f"    {len(df_movs_clean):,} transacciones limpias.")

    # --- 3. Crear ABT ---
    print("[>] Creando ABT (merge transacciones + perfil cliente)...")
    df_abt = create_abt(df_clients, df_movs_clean)
    print(f"    ABT generado: {df_abt.shape[0]:,} filas x {df_abt.shape[1]} columnas.")

    output_file = processed_path / config['paths']['files']['cleaned']
    df_abt.to_csv(output_file, index=False)
    print(f"[OK] ABT_cleaned.csv guardado en: {output_file}")


if __name__ == "__main__":
    run_cleaning_pipeline()