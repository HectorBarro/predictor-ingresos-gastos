"""
merge_synthetic.py
------------------
Combina los datos sinteticos con los datos reales para construir
una secuencia temporal completa de 2 anyos por cliente.

Estructura de entrada:
  ABT_synthetic_hifi.csv  -> ANIO=1 meses 1-12  +  ANIO=2 meses 1-8
                             (20 filas por cliente, datos generados)

  ABT_featured.csv        -> ANIO=2 meses 9-12
                             (4 filas por cliente, datos reales)

Resultado (ABT_featured.csv sobreescrito):
  ANIO=1  meses 1-12  ->  sinteticos
  ANIO=2  meses 1-8   ->  sinteticos
  ANIO=2  meses 9-12  ->  REALES (prioridad total)
  --------------------------------------------------
  24 filas por cliente x 2,976 clientes = 71,424 filas totales

Los TARGET_* se recalculan sobre la secuencia completa de 24 meses.
El mes 12 del ANIO=2 (ultimo paso temporal) tendra NaN en los targets.
"""

import pandas as pd
from pathlib import Path
from src.utils import load_config

# Nombre normalizado para la columna de anio (evita problemas de encoding en Windows)
ANIO_NORMALIZED = 'ANIO'


def _normalizar_col_anio(df):
    """
    Renombra la columna de anio a 'ANIO' independientemente de como
    Windows haya codificado el caracter especial en el nombre.
    La detecta buscando la columna cuyo nombre tiene <= 4 caracteres
    y no es 'MES', 'CLIENTE_ID' ni empieza por 'CAT_' o 'TARGET_'.
    Si hay ambiguedad, usa los valores: la columna de anio solo
    contiene 1 o 2 en el fichero original, y 1 o 2 en el sintetico.
    Devuelve el DataFrame con la columna renombrada a 'ANIO'.
    """
    # Candidatos: columnas cortas que no son MES ni CLIENTE_ID
    candidatos = [
        c for c in df.columns
        if len(c) <= 4
        and c not in ('MES', 'CLIENTE_ID', 'ANIO')
        and not c.startswith('CAT_')
        and not c.startswith('TARGET_')
    ]
    if not candidatos:
        raise ValueError("No se encontro columna de anio en el DataFrame.")
    if len(candidatos) == 1:
        col = candidatos[0]
    else:
        # Desempate por valores: la columna de anio solo tiene valores 1 y 2
        for c in candidatos:
            vals = set(df[c].dropna().unique())
            if vals.issubset({1, 2}):
                col = c
                break
        else:
            col = candidatos[0]  # fallback
    return df.rename(columns={col: ANIO_NORMALIZED})


def run_merge_pipeline():
    config = load_config()
    processed_path = Path(config['paths']['processed_data'])
    raw_path = Path(config['paths']['raw_data'])

    orig_file = processed_path / config['paths']['files']['featured']
    syn_file  = raw_path / config['paths']['files']['synthetic_hifi']

    # ── Cargar y normalizar columna de anio ───────────────────────────────────
    print(f"[>] Cargando datos reales: {orig_file}")
    df_orig = pd.read_csv(orig_file, low_memory=False)
    df_orig = _normalizar_col_anio(df_orig)
    print(f"    {len(df_orig):,} filas | ANIO=2 | meses: {sorted(df_orig['MES'].unique())}")

    print(f"[>] Cargando datos sinteticos: {syn_file}")
    df_syn = pd.read_csv(syn_file, low_memory=False)
    df_syn = _normalizar_col_anio(df_syn)

    resumen_syn = df_syn.groupby(['ANIO', 'MES']).size()
    anyos_syn   = sorted(df_syn['ANIO'].unique())
    print(f"    {len(df_syn):,} filas | anyos: {anyos_syn}")
    for anio in anyos_syn:
        meses_anio = sorted(df_syn[df_syn['ANIO'] == anio]['MES'].unique())
        print(f"      ANIO={int(anio)}: meses {meses_anio}")

    # ── Validar columnas ─────────────────────────────────────────────────────
    target_cols = ['TARGET_INGRESOS_PROX_MES', 'TARGET_GASTOS_PROX_MES']
    feat_orig = [c for c in df_orig.columns if c not in target_cols]
    feat_syn  = [c for c in df_syn.columns  if c not in target_cols]

    solo_orig = set(feat_orig) - set(feat_syn)
    solo_syn  = set(feat_syn)  - set(feat_orig)
    if solo_orig:
        print(f"    [WARN] Columnas solo en original:   {solo_orig}")
    if solo_syn:
        print(f"    [WARN] Columnas solo en sintetico: {solo_syn}")

    # Alinear ambos DataFrames al esquema del original (sin targets)
    cols_comunes = [c for c in feat_orig if c in feat_syn]
    df_orig_feat = df_orig[cols_comunes].copy()
    df_syn_feat  = df_syn[cols_comunes].copy()

    # ── Combinar ──────────────────────────────────────────────────────────────
    # Sintetico: ANIO=1 meses 1-12  +  ANIO=2 meses 1-8
    # Real:      ANIO=2 meses 9-12
    print(f"\n[>] Combinando datasets...")
    df_full = pd.concat([df_syn_feat, df_orig_feat], ignore_index=True)
    df_full = df_full.sort_values(['CLIENTE_ID', 'ANIO', 'MES']).reset_index(drop=True)

    # ── Verificar integridad ─────────────────────────────────────────────────
    conteo = df_full.groupby('CLIENTE_ID').size()
    completos   = (conteo == 24).sum()
    incompletos = (conteo != 24).sum()
    print(f"    Clientes con 24 meses completos (2 anyos): {completos:,}")
    if incompletos > 0:
        print(f"    [WARN] Clientes con secuencia incompleta: {incompletos}")
        print(conteo[conteo != 24].value_counts().to_string())

    # ── Recalcular targets sobre la secuencia de 24 meses ────────────────────
    print("[>] Recalculando targets (shift -1 por cliente)...")
    df_full['TARGET_INGRESOS_PROX_MES'] = (
        df_full.groupby('CLIENTE_ID')['TOTAL_INGRESOS_MES'].shift(-1)
    )
    df_full['TARGET_GASTOS_PROX_MES'] = (
        df_full.groupby('CLIENTE_ID')['TOTAL_GASTOS_MES'].shift(-1)
    )
    n_con_target = df_full['TARGET_INGRESOS_PROX_MES'].notna().sum()
    n_sin_target = df_full['TARGET_INGRESOS_PROX_MES'].isna().sum()
    print(f"    Filas con target: {n_con_target:,} | Sin target (ANIO=2 mes 12): {n_sin_target:,}")

    # ── Reordenar columnas: CLIENTE_ID | ANIO | MES | features... | targets...
    target_cs = ['TARGET_INGRESOS_PROX_MES', 'TARGET_GASTOS_PROX_MES']
    resto_cs  = [c for c in df_full.columns
                 if c not in ('CLIENTE_ID', 'ANIO', 'MES') and c not in target_cs]
    df_full = df_full[['CLIENTE_ID', 'ANIO', 'MES'] + resto_cs + target_cs]

    # ── Guardar ───────────────────────────────────────────────────────────────
    out_file = processed_path / config['paths']['files']['final']
    df_full.to_csv(out_file, index=False)

    print(f"\n[OK] Dataset guardado en: {out_file}")
    print(f"     {df_full.shape[0]:,} filas | {df_full.shape[1]} columnas | "
          f"{df_full['CLIENTE_ID'].nunique():,} clientes | 24 meses por cliente")

if __name__ == "__main__":
    run_merge_pipeline()
